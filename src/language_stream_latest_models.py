import os

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, AutoModel

from src.interfaces import FeatureExtractor

# Qwen3-VL and SigLIP2 do not exist in transformers 4.49.0 (the version pinned in
# pixi.toml). Importing them at module scope makes every importer of this file
# die with a bare ImportError, so fail with something actionable instead.
try:
    from transformers import Qwen3VLForConditionalGeneration
    LATEST_MODELS_AVAILABLE = True
    _MISSING_REASON = ""
except ImportError:  # pragma: no cover - depends on the installed transformers
    Qwen3VLForConditionalGeneration = None
    LATEST_MODELS_AVAILABLE = False
    _MISSING_REASON = (
        f"transformers {transformers.__version__} has no Qwen3VLForConditionalGeneration "
        f"(and no dinov3/siglip2 configs either).\n"
        f"This whole *_latest_models pipeline needs transformers >= 4.57; pixi.toml pins "
        f"4.49.0.*.\n"
        f"Either upgrade deliberately (shared env -- get sign-off first):\n"
        f"    pixi add \"transformers>=4.57\"\n"
        f"or use the base pipeline instead, which works on the current env:\n"
        f"    src/vision_stream.py + src/language_stream.py\n"
        f"    run_serialization.py --config config/config_dinov2_clip.toml"
    )

class LanguageStreamExtractor(FeatureExtractor):
    def __init__(self, vlm_id: str = "Qwen/Qwen3-VL-8B-Instruct", 
                 siglip_id: str = "google/siglip2-base-patch16-224"):
        super().__init__()

        if not LATEST_MODELS_AVAILABLE:
            raise ImportError(_MISSING_REASON)

        # Fetch the assigned GPU rank (defaults to 0 for standard single-GPU inference)
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        
        # Dynamically assign the correct GPU
        self.device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        
        print(f"Loading Local VLM in 8-bit: {vlm_id}...")
        
        # 4 bit quantization
        # bnb_config = BitsAndBytesConfig(
        #     load_in_4bits = True,
        #     bnb_4bit_compute_dtype = torch.float16,
        #     bnb_4bit_quant_type="nf4"
        # )
        
        # 8 bit quantization 
        # bnb_config = BitsAndBytesConfig(
        #     load_in_8bit=True, # Upgraded from 4-bit
        # )
        
        self.vlm_model =  Qwen3VLForConditionalGeneration.from_pretrained(
            vlm_id,
            device_map={"": local_rank},
            attn_implementation="sdpa",
            # quantization_config=bnb_config
        )
        self.vlm_model.eval()
        self.vlm_processor = AutoProcessor.from_pretrained(vlm_id)
        self.vlm_processor.tokenizer.padding_side = "left"
        
        print(f"Loading Text Encoder: {siglip_id}...")
        self.siglip_processor = AutoProcessor.from_pretrained(siglip_id)
        self.siglip_text_encoder = AutoModel.from_pretrained(siglip_id,
                                                            device_map={"": local_rank}, 
                                                            attn_implementation="sdpa").eval()
            
    def extract_features(self, images: list, prompt = "Describe the material of the foreground object.") -> torch.Tensor:
        """
        Generates textual descriptions from the image using the local VLM,
        then encodes the text via the SigLIP2 Text Encoder.

        Args:
            images: A single PIL Image or a list of PIL Images [B].
            prompt: Either one string broadcast to every image, or a list of B
                strings -- one per image, which is how each sample gets grounded
                on its own object (see src/grounding.py: grounded_material_prompt).
        """
        if not isinstance(images, list):
            images = [images]

        # One prompt per image: broadcast a plain string, otherwise use as given
        if isinstance(prompt, str):
            prompts = [prompt] * len(images)
        else:
            prompts = list(prompt)
            if len(prompts) != len(images):
                raise ValueError(
                    f"Received {len(prompts)} prompts for {len(images)} images."
                )

        # Build batched prompts (Native resolution preserved)
        text_prompts = []
        for img_prompt in prompts:
            msg = [
                {"role": "user",
                 "content": [
                     {"type": "image"},
                     {"type": "text", "text": img_prompt}
                     ]
                 }
                ]
            text_prompts.append(self.vlm_processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        
        # Process inputs for Qwen
        inputs = self.vlm_processor(
            text=text_prompts, 
            images=images, 
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            # autoregressive generation
            generated_ids = self.vlm_model.generate(**inputs, max_new_tokens=64)
            
            # Trim the input prompt out of the generated output tokens
            generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            description_texts = self.vlm_processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)
            
            # print(f"[VLM Output Reasoner]: {description_text}")
            
            # SigLIP/SigLIP2's text tower was trained with fixed-length padding
            # (max_length=64); padding=True would change the embedding distribution.
            siglip_inputs = self.siglip_processor(
                text=description_texts,
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            # What get_text_features() returns DEPENDS ON THE TRANSFORMERS VERSION:
            # a bare pooled tensor in 4.x, but a BaseModelOutputWithPooling in
            # 5.x (verified on 5.16.1). Assuming either one is a silent-corruption
            # bug, not a crash: the output object has exactly two fields, so
            # downstream `feats[i]` returned last_hidden_state for i=0 and
            # pooler_output for i=1 -- both written to the cache as if they were
            # per-sample embeddings -- and only raised IndexError at i=2.
            text_out = self.siglip_text_encoder.get_text_features(**siglip_inputs)
            language_embedding = (
                text_out if isinstance(text_out, torch.Tensor) else text_out.pooler_output
            )

        return language_embedding # Shape: [Batch, SigLIP_Embedding_Dim]