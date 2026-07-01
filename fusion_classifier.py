from turtle import forward
import torch
import torch.nn as nn

class MaterialClassificationHead(nn.Module):
    """
    Trainable Multi-Layer Perceptron (MLP) mapping fused multimodal features
    to classification logits.
    """
    def __init__(self, vision_dim: int, language_dim: int, num_classes: int) -> None:
        super().__init__()
        
        # concatenated dimnesion sizing
        fused_dim = vision_dim + language_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, vision_features: torch.Tensor, language_features: torch.Tensor) -> torch.Tensor:
        # Enforce concatenation along feature dimension axis (dim=-1)
        fused_tensor = torch.cat((vision_features, language_features), dim=-1)
        logits = self.mlp(fused_tensor)
        return logits