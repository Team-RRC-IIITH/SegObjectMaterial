import torch
from PIL import Image
from src.vision_stream import VisionStreamExtractor
from src.language_stream import LanguageStreamExtractor
from src.fusion_classifier import MaterialClassificationHead

def run_pipeline():
    dummy_image = Image.new("RGB", (300, 300), color="gray")
    dummy_mask = torch.ones((1, 224, 224)) # Mock semantic mask mapping
    
    # Dimensions corresponding to ViT-L/14 variants (DINOv2=1024, CLIP=768)
    VISION_DIM = 1024
    LANGUAGE_DIM = 768
    NUM_CLASSES = 10 # Example: plastic, metal, wood, fabric, etc.
    
    vision_stream = VisionStreamExtractor(model_name="dinov2_vitl14")
    language_stream = LanguageStreamExtractor(vlm_id="Qwen/Qwen2.5-VL-7B-Instruct",
                                              clip_id="openai/clip-vit-large-patch14")
    
    classifier = MaterialClassificationHead(
        vision_dim=VISION_DIM,
        language_dim=LANGUAGE_DIM,
        num_classes=NUM_CLASSES
    )
    
    print("\n--- Executing Dual Stream Pipeline Inference ---")
    
    vis_features = vision_stream.extract_features(dummy_image, dummy_mask)
    lang_features = language_stream.extract_features(dummy_image)
    
    # Perform cross-modal classification forward pass
    logits = classifier(vis_features, lang_features)
    
    print(f"Output Head Shape: {logits.shape} (Expected: [1, {NUM_CLASSES}])")
    print("Pipeline Execution Successful.")

if __name__ == "__main__":
    run_pipeline()