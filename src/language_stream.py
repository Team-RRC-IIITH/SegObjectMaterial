import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, CLIPTextModel, AutoTokenizer, BitsAndBytesConfig
from src.interfaces import FeatureExtractor
import os

class LanguageStreamExtractor(FeatureExtractor):
    def __init__(self, vlm_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", 
                 clip_id: str = "openai/clip-vit-large-patch14"):
        super().__init__()
        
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
        
        self.vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vlm_id,
            torch_dtype=torch.bfloat16,  # Use bfloat16 or 8-bit config
            attn_implementation="sdpa",
            device_map="auto"
        )
        self.vlm_processor = AutoProcessor.from_pretrained(vlm_id)
        self.vlm_processor.tokenizer.padding_side = "left"
        
        print(f"Loading Text Encoder: {clip_id}...")
        self.clip_tokenizer = AutoTokenizer.from_pretrained(clip_id)
        self.clip_text_encoder = CLIPTextModel.from_pretrained(clip_id).to(self.device)
        self.clip_text_encoder.eval()
        
        for param in self.clip_text_encoder.parameters():
            param.requires_grad = False
            
    def extract_features(self, images: list, prompt = "Describe the material of the foreground object.") -> torch.Tensor:
        """
        Generates textual descriptions from the image using the local VLM,
        then encodes the text via the CLIP Text Encoder.

        Args:
            images: A single PIL Image or a list of PIL Images [B].
            prompt: Either one string broadcast to every image, or a list of B
                strings -- one per image. Per-image prompts are what allow each
                sample to be grounded on its own object (see src/grounding.py:
                grounded_material_prompt); a single shared prompt asking about
                "the foreground object" is ambiguous in a cluttered frame.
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
        
        # wrap the PIL image in a list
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
            
            # forward pas through frozen CLIP text model
            clip_inputs = self.clip_tokenizer(
                description_texts, 
                padding=True, 
                truncation=True, 
                max_length=77, 
                return_tensors="pt"
            ).to(self.device)
            text_outputs = self.clip_text_encoder(**clip_inputs)
            
            # use pooled output representation [pooler_output]
            language_embedding = text_outputs.pooler_output  # Shape: [1, CLIP_Embedding_Dim]
            
        return language_embedding