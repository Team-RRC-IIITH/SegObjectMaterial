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
            nn.Dropout(p=0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(p=0.5),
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


class GatedMaterialClassificationHead(nn.Module):
    """
    Gated Multimodal Unit (Arevalo et al. 2017) alternative to the plain concat+MLP head.

    Each stream is projected into a shared hidden space, and a learned per-dimension
    gate z decides how much of each modality survives:

        h_v = GELU(BN(W_v · fvis))
        h_l = GELU(BN(W_l · ftxt))
        z   = sigmoid(W_z · [fvis ; ftxt])
        h   = z * h_v + (1 - z) * h_l

    Unlike concatenation, this lets the model down-weight a stream per sample --
    useful when the VLM hallucinates a material for an ambiguous crop, or when the
    object is too small/occluded for the visual texture to be informative.

    Kept separate from MaterialClassificationHead so existing checkpoints, train.py
    and the inference/scene scripts are unaffected.
    """

    def __init__(
        self,
        vision_dim: int,
        language_dim: int,
        num_classes: int,
        hidden_dim: int = 512,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        self.vision_dim = vision_dim
        self.language_dim = language_dim

        self.vision_proj = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.language_proj = nn.Sequential(
            nn.Linear(language_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

        # Per-dimension gate computed from the raw (unprojected) pair
        self.gate = nn.Sequential(
            nn.Linear(vision_dim + language_dim, hidden_dim),
            nn.Sigmoid(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(
        self, vision_features: torch.Tensor, language_features: torch.Tensor
    ) -> torch.Tensor:
        actual_fusion_dim = vision_features.shape[1] + language_features.shape[1]
        expected_fusion_dim = self.vision_dim + self.language_dim

        if actual_fusion_dim != expected_fusion_dim:
            raise ValueError(
                f"Dimension Mismatch! Model expected input dim {expected_fusion_dim} "
                f"({self.vision_dim} + {self.language_dim}), but received {actual_fusion_dim} "
                f"({vision_features.shape[1]} + {language_features.shape[1]}). "
                f"Please update 'vision_dim' and 'language_dim' in the config."
            )

        h_v = self.vision_proj(vision_features)
        h_l = self.language_proj(language_features)

        z = self.gate(torch.cat((vision_features, language_features), dim=1))
        fused = z * h_v + (1.0 - z) * h_l

        return self.classifier(fused)


def build_fusion_head(
    fusion_type: str, vision_dim: int, language_dim: int, num_classes: int
) -> nn.Module:
    """Factory so train/eval/inference scripts can switch heads from one flag."""
    if fusion_type == "mlp":
        return MaterialClassificationHead(vision_dim, language_dim, num_classes)
    if fusion_type == "gated":
        return GatedMaterialClassificationHead(vision_dim, language_dim, num_classes)
    raise ValueError(f"Unknown fusion_type '{fusion_type}'. Expected 'mlp' or 'gated'.")

def detect_fusion_type(state_dict) -> str:
    """
    Infer which head produced a checkpoint, from its parameter names.

    The two heads have disjoint top-level prefixes -- 'mlp.' for the original
    concat+MLP, and 'vision_proj.'/'language_proj.'/'gate.'/'classifier.' for
    the gated one -- so the checkpoint is self-describing.
    """
    keys = list(state_dict.keys())
    if any(k.startswith("vision_proj.") or k.startswith("gate.") for k in keys):
        return "gated"
    if any(k.startswith("mlp.") for k in keys):
        return "mlp"
    raise ValueError(
        "Cannot tell which fusion head wrote this checkpoint. Top-level keys: "
        f"{sorted({k.split('.')[0] for k in keys})}"
    )


def load_fusion_head(ckpt_path, vision_dim, language_dim, num_classes,
                     device="cpu", fusion_type="auto"):
    """
    Build the right head for a checkpoint and load it.

    Prefer this over build_fusion_head + load_state_dict in any script that
    CONSUMES a checkpoint. Selecting the head with a flag that has to match how
    the model was trained is a footgun: the default silently disagreed with a
    gated checkpoint and produced a wall of missing/unexpected keys. The
    checkpoint knows what it is, so ask it.

    Pass fusion_type='mlp'/'gated' to force a choice; 'auto' (default) detects.
    """
    state = torch.load(ckpt_path, map_location=device, weights_only=True)

    detected = detect_fusion_type(state)
    if fusion_type not in ("auto", detected):
        raise ValueError(
            f"--fusion {fusion_type} was requested, but '{ckpt_path}' was trained "
            f"with the '{detected}' head. Drop the flag to autodetect."
        )

    model = build_fusion_head(detected, vision_dim, language_dim, num_classes)
    try:
        model.load_state_dict(state)
    except RuntimeError as e:
        # Almost always the config's dims not matching the cached features the
        # checkpoint was trained on -- say so instead of dumping shape errors.
        raise RuntimeError(
            f"'{ckpt_path}' is a '{detected}' head but would not load at "
            f"vision_dim={vision_dim}, language_dim={language_dim}, "
            f"num_classes={num_classes}. Check that the config matches the "
            f"stream pair this checkpoint was trained on.\n\n{e}"
        ) from e

    return model.to(device).eval(), detected
