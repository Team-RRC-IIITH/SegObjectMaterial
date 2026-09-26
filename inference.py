import torch
import torch.nn.functional as F
import tomli as tomllib
from PIL import Image
from src.vision_stream import VisionStreamExtractor
from src.language_stream import LanguageStreamExtractor
from src.fusion_classifier import load_fusion_head, build_fusion_head
import os
import argparse
import json

class MaterialInferencePipeline:
    def __init__(self, config_path: str = "config/config.toml") -> None:
        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)
            
        self.vision_extractor = VisionStreamExtractor()
        self.language_extractor = LanguageStreamExtractor()
        
        checkpoint = self.config["inference"]["checkpoint_path"]
        if os.path.exists(checkpoint):
            self.model, head_kind = load_fusion_head(
                checkpoint,
                vision_dim=self.config["model"]["vision_dim"],
                language_dim=self.config["model"]["language_dim"],
                num_classes=self.config["model"]["num_classes"],
                device="cuda",
            )
            print(f"Loaded trained weights from: {checkpoint} ({head_kind} head)")
        else:
            self.model = build_fusion_head(
                "mlp",
                vision_dim=self.config["model"]["vision_dim"],
                language_dim=self.config["model"]["language_dim"],
                num_classes=self.config["model"]["num_classes"],
            ).cuda().eval()
            print("[Warning] No model checkpoint discovered. Running inference with randomized weights.")
        
    def predict_material(self, image_path: str, mask_path: str) -> int:
        """
        Executes end-to-end forward inference on a single unseen data pair.
        """
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        
        # perform non-trainable feature encoding calculations
        with torch.no_grad():
            # Extract from vision module (internally applies max pooling)
            vis_emb = self.vision_extractor.extract_features(image, mask=mask)
            # Extract from textual reasoner module
            lang_emb = self.language_extractor.extract_features(image)
            
            # Generate logits using classification layer weights
            logits = self.model(vis_emb, lang_emb)
            
            #  Calculate probabilities using softmax
            probabilities = F.softmax(logits, dim=-1)
            
            # Get the index of the highest probability
            predicted_idx = torch.argmax(probabilities, dim=-1).item()
            
            # Converting probabilities to a standard Python list for easy reading
            return predicted_idx, probabilities.squeeze().tolist()
    
def inference_step(vision_extractor, clip_tokenizer, clip_text_encoder, classifier, raw_image, mask, class_descriptions):
    """
    Evaluates an input image against all text descriptions at inference time.
    """
    f_vis = vision_extractor.extract_features(raw_image, mask) # Shape: [1, 768]
    
    # Extract language embeddings for ALL class candidates
    all_logits = []
    
    with torch.no_grad():
        for desc in class_descriptions:
            inputs = clip_tokenizer([desc], padding=True, return_tensors="pt").to("cuda")
            # Using standard CLIP ViT-B/32 yielding a 512-dimensional output vector
            f_txt_k = clip_text_encoder(**inputs).pooler_output # Shape: [1, 512]
            
            # matching score via MLP comaptibility checker
            score = classifier(f_vis, f_txt_k) # Shape: [1, 1]
            all_logits.append(score)
            
        # concatenate scores to generate prediction probability matrix
        logits = torch.cat(all_logits, dim=-1) # Shape: [1, Num_Classes]
        probabilities = F.softmax(logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1)
        
    return predicted_class.item(), probabilities
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dual-Stream Material Classification Inference Engine"
    )
    
    # Config setup
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/config.toml", 
        help="Path to the TOML configuration file containing model configurations"
    )
    
    # Target files for prediction
    parser.add_argument(
        "--image", 
        type=str, 
        required=True, 
        help="Path to the specific raw target RGB image file (.jpg)"
    )
    parser.add_argument(
        "--mask", 
        type=str, 
        required=True, 
        help="Path to the corresponding single-channel binary mask file (.png)"
    )
    
    # Dynamic Labels Argument
    parser.add_argument(
        "--classes", 
        type=str, 
        required=True, 
        help="Path to the JSON file containing the dataset class mapping"
    )
    
    args = parser.parse_args()
    
    # Load classes dynamically from the "names" array in your JSON structure
    with open(args.classes, "r") as f:
        class_mapping = json.load(f)
        CLASS_LABELS = class_mapping["names"]
    
    # Initialize engine
    infer_engine = MaterialInferencePipeline(config_path=args.config)
    
    # Execute matching score logic
    predicted_idx, probabilities = infer_engine.predict_material(
        image_path=args.image, 
        mask_path=args.mask
    )
    
    print("\n=== Inference Result ===")
    print(f"Predicted Material Class: {CLASS_LABELS[predicted_idx]} (Index: {predicted_idx})")
    print(f"Confidence Score: {probabilities[predicted_idx] * 100:.2f}%")