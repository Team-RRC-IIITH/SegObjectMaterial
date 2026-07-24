import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, CLIPTextModel, AutoTokenizer, BitsAndBytesConfig
from src.interfaces import FeatureExtractor

class LanguageStreamExtractor(FeatureExtractor):
    def __init__(self, vlm_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", 
                 clip_id: str = "openai/clip-vit-large-patch14"):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Loading Local VLM in 8-bit: {vlm_id}...")
        
        # 4 bit quantization
        # bnb_config = BitsAndBytesConfig(
        #     load_in_4bits = True,
        #     bnb_4bit_compute_dtype = torch.float16,
        #     bnb_4bit_quant_type="nf4"
        # )
        
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True, # Upgraded from 4-bit
        )
        
        self.vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vlm_id, quantization_config=bnb_config, device_map="auto"
        )
        self.vlm_processor = AutoProcessor.from_pretrained(vlm_id)
        
        print(f"Loading Text Encoder: {clip_id}...")
        self.clip_tokenizer = AutoTokenizer.from_pretrained(clip_id)
        self.clip_text_encoder = CLIPTextModel.from_pretrained(clip_id).to(self.device)
        self.clip_text_encoder.eval()
        
        for param in self.clip_text_encoder.parameters():
            param.requires_grad = False
            
    def extract_features(self, image: Image.Image, prompt: str = "Describe the material of the foreground object.") -> torch.Tensor:
        """
        Generates textual descriptions from the image using the local VLM,
        then encodes the text via the CLIP Text Encoder.
        """
        # Formulate structural multimodal prompt for Qwen2.5-VL
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        # This automatically injects <|vision_start|><|image_pad|><|vision_end|> into the string
        text_prompt = self.vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        # wrap the PIL image in a list
        inputs = self.vlm_processor(
            text=[text_prompt], 
            images=[image], 
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            # autoregressive generation
            generated_ids = self.vlm_model.generate(**inputs, max_new_tokens=64)
            
            # Trim the input prompt out of the generated output tokens
            generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            description_text = self.vlm_processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]
            
            # print(f"[VLM Output Reasoner]: {description_text}")
            
            # forward pas through frozen CLIP text model
            clip_inputs = self.clip_tokenizer(
                [description_text], 
                padding=True, 
                truncation=True, 
                max_length=77, 
                return_tensors="pt"
            ).to(self.device)
            text_outputs = self.clip_text_encoder(**clip_inputs)
            
            # use pooled output representation [pooler_output]
            language_embedding = text_outputs.pooler_output  # Shape: [1, CLIP_Embedding_Dim]
            
        return language_embedding