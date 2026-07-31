import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from src.interfaces import FeatureExtractor
from torchvision import transforms
import numpy as np
import os

class VisionStreamExtractor(FeatureExtractor):
    def __init__(self) -> None:
        super().__init__()
        
        # Fetch the assigned GPU rank (defaults to 0 for standard single-GPU inference)
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        
        # Dynamically assign the correct GPU
        self.device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        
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
            
    def extract_features(self, images, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Extracts dense visual embeddings for a batch of PIL images and corresponding masks.
        
        Args:
            images: A single PIL Image or a list of PIL Images [B].
            mask: A FloatTensor mask [B, H, W] or [B, 1, H, W].
        Returns:
            torch.Tensor: Visual embeddings tensor [B, vision_dim].
        """
        
        # Normalize input to always be a list of PIL Images
        if not isinstance(images, list):
            images = [images]
            
        # Apply torchvision transforms to each image and stack into batch: [B, 3, H, W]
        tensor_imgs = torch.stack([self.transform(img) for img in images]).to(self.device)
        
        # Ensure mask is structured as [1, 1, H, W] for interpolation
        if mask is not None:
            if not isinstance(mask, list):
                mask = [mask]

            target_size = tensor_imgs.shape[-2:]  # (H_target, W_target)
            processed_masks = []

            for m in mask:
                if isinstance(m, torch.Tensor):
                    m_tensor = m.float()
                else:  # PIL Image or np.ndarray
                    m_tensor = torch.from_numpy(np.array(m) > 0).float()

                # Add batch and channel dims for interpolation: [1, 1, H, W]
                if m_tensor.dim() == 2:
                    m_tensor = m_tensor.unsqueeze(0).unsqueeze(0)
                elif m_tensor.dim() == 3:
                    m_tensor = m_tensor.unsqueeze(0)

                # Resize mask to match DINO's transformed resolution
                m_resized = F.interpolate(m_tensor, size=target_size, mode="nearest")
                processed_masks.append(m_resized.squeeze(0))  # [1, H_target, W_target]

            # Stack into a unified batch tensor: [B, 1, H_target, W_target]
            mask_batch = torch.stack(processed_masks).to(self.device)

            # Apply background blackout
            tensor_imgs = tensor_imgs * mask_batch
        
        with torch.no_grad():
            # Extract features from DINOv2
            # DINOv2 returns patch tokens or global cls token depending on method called
            features = self.backbone(tensor_imgs)
            # Extract standard CLS token output if backbone returns a dictionary
            if isinstance(features, dict):
                if "x_norm_clstoken" in features:
                    features = features["x_norm_clstoken"]
                elif "last_hidden_state" in features:
                    features = features["last_hidden_state"][:, 0, :]

        return features