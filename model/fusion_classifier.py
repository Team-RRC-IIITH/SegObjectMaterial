import torch
import torch.nn as nn

class MaterialClassificationHead(nn.Module):
    """
    MLP that projects fused visual-textual descriptors to a single match score logit.
    Matches ffuse = fvis ⊕ ftxt ∈ R^(768 + 512)
    """
    def __init__(self, vision_dim: int = 768, language_dim: int = 512) -> None:
        super().__init__()
        
        # concatenated dimnesion sizing
        fused_dim = vision_dim + language_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(512, 1) 
        )
        
    def forward(self, vision_features: torch.Tensor, language_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vision_features: Tensor of shape [Batch, 768]
            language_features: Tensor of shape [Batch, 512]
        Returns:
            Logit matching scores: Shape [Batch, 1]
        """
        # Enforce concatenation along feature dimension axis (dim=-1)
        fused_tensor = torch.cat((vision_features, language_features), dim=-1)
        logits = self.mlp(fused_tensor)
        return logits