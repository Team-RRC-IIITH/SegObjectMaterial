import torch
import torch.nn as nn

class MaterialClassificationHead(nn.Module):
    """
    MLP that projects fused visual-textual descriptors to a single match score logit.
    Matches ffuse = fvis ⊕ ftxt ∈ R^(768 + 512)
    """
    def __init__(self, vision_dim: int, language_dim: int, num_classes: int) -> None:
        super().__init__()
        
        self.vision_dim = vision_dim
        self.language_dim = language_dim
        
        # concatenated dimnesion sizing
        fused_dim = vision_dim + language_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes) 
        )
        
    def forward(self, vision_features: torch.Tensor, language_features: torch.Tensor) -> torch.Tensor:
        # Sanity checks 
        actual_fusion_dim = vision_features.shape[1] + language_features.shape[1]
        expected_fusion_dim = self.vision_dim + self.language_dim
        
        if actual_fusion_dim != expected_fusion_dim:
            raise ValueError(
                f"Dimension Mismatch! Model expected input dim {expected_fusion_dim} "
                f"({self.vision_dim} + {self.language_dim}), but received {actual_fusion_dim} "
                f"({vision_features.shape[1]} + {language_features.shape[1]}). "
                f"Please update 'vision_dim' and 'language_dim' in config.toml."
            )
        
        # Concatenate along the feature dimensions: [Batch, vision_dim] + [Batch, language_dim] -> [Batch, fusion_dim]
        fused_features = torch.cat((vision_features, language_features), dim=1)
        logits = self.mlp(fused_features)
        return logits