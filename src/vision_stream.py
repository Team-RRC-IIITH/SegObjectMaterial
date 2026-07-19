from multiprocessing import process
from typing import Self
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from interfaces import FeatureExtractor
from torchvision import transforms

class VisionStreamExtractor(FeatureExtractor):
    def __init__(self) -> None:
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_availble() else "cpu")
        
        # Load frozen DINOv2 backbone from torch hub
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        self.backbone.to(self.device)
        self.backbone.eval()  # Freeze layers
        
        # Keep backbone parameters non-trainable
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        self.transform = transforms.Compose([
            transforms.Resize((448, 448)), # 448x448 input creates a 32x32 patch grid with 14x14 patches
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
            
    # def _apply_mask(self, image: Image.Image, mask: torch.Tensor) -> Image.Image:
    #     """
    #     Applies a semantic mask to the input image, blacking out the background.
    #     """
    #     # In a full Grounded-SAM setup, execute grounding queries here.
    #     # For this modular block, we assume the mask is pre-computed or passed.
    #     return image # Placeholder for mask overlay logic
    
    def extract_features(self, image: Image.Image, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Extracts dense DINOv2 features, downsamples the mask to 32x32, 
        and performs explicit masked max-pooling.
        """
        tensor_img = self.transform(image).unsqueeze(0).to(self.device)
        
        # Ensure mask is structured as [1, 1, H, W] for interpolation
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.ndim == 3:
            mask = mask.unsqueeze(0)
        
        # downsample binary mask M to 32x32 patch resolution grid
        mask_32 = F.interpolate(mask.float(), size=(32, 32), mode="nearest").to(self.device)
        mask_flat = mask_32.view(1, 1024, 1) # Flatten to [Batch, Num_Patches, 1]
        
        with torch.no_grad():
            # Extract features from DINOv2
            # DINOv2 returns patch tokens or global cls token depending on method called
            outputs = self.backbone.forward_features(tensor_img)
            patch_tokens = outputs["x_norm_patchtokens"] # Shape: [Batch, Num_Patches, Embedding_Dim]
            
            # element wise masking: set background patches to a large negative value
            # so that they are ignored using max-pooling
            masked_patches = patch_tokens * mask_flat
            masked_patches = masked_patches.masked_fill(mask_flat == 0, float('-inf'))
            
            # Global Max Pooling over the spatial/patch dimension as requested by the paper
            vision_embedding = torch.max(masked_patches, dim=1)[0] # Shape: [1, Embedding_Dim]
            
        return vision_embedding