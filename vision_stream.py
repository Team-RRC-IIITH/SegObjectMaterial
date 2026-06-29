from multiprocessing import process
from typing import Self
import torch
import torch.nn as nn
from PIL import Image
from interfaces import FeatureExtractor
from torchvision import transforms

class VisionStreamExtractor(FeatureExtractor):
    def __init__(self, model_name: str = "dinov2_vitl14") -> None:
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_availble() else "cpu")
        
        print(f"Loading Vision Foundation Model: {model_name}...")
        # Load frozen DINOv2 backbone from torch hub
        self.backbone = torch.hub.load('facebookresearch/dinov2', model_name)
        self.backbone.to(self.device)
        self.backbone.eval()  # Freeze layers
        
        # Keep backbone parameters non-trainable
        for param in self.backbone.parameters():
            param.requires_grad = False
            
    def _apply_mask(self, image: Image.Image, mask: torch.Tensor) -> Image.Image:
        """
        Applies a semantic mask to the input image, blacking out the background.
        """
        # In a full Grounded-SAM setup, execute grounding queries here.
        # For this modular block, we assume the mask is pre-computed or passed.
        return image # Placeholder for mask overlay logic
    
    def extract_features(self, image: Image.Image, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Masks the image, extracts DINOv2 patch features, and performs max pooling.
        """
        processed_image = self._apply_mask(image, mask)
        
        # Simple placeholder transformation pipeline matching DINOv2 requirements
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        tensor_img = transform(processed_image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Extract features from DINOv2
            # DINOv2 returns patch tokens or global cls token depending on method called
            outputs = self.backbone.forward_features(tensor_img)
            patch_tokens = outputs["x_norm_patchtokens"] # Shape: [Batch, Num_Patches, Embedding_Dim]
            
            # Global Max Pooling over the spatial/patch dimension as requested by the paper
            vision_embedding = torch.max(patch_tokens, dim=1)[0] # Shape: [1, Embedding_Dim]
            
        return vision_embedding