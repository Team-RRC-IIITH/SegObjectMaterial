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


class LowRankFusionHead(nn.Module):
    """
    Low-rank Multimodal Fusion (LMF; Liu et al., ACL 2018).

    Tensor Fusion (Zadeh et al. 2017) classifies the outer product of the two
    streams, each padded with a constant 1:

        Z = [fvis ; 1] (x) [ftxt ; 1]          (1025 x 769 ~ 788k dims here)

    The appended 1 makes Z contain fvis alone, ftxt alone AND every pairwise
    product fvis_i * ftxt_j -- the multiplicative cross-modal interaction that
    concat+MLP and the GMU cannot express directly. LMF never materialises Z: it
    factorises the weight tensor into `rank` modality-specific factors,

        h = sum_r  w_r * ( [fvis;1] W_v^r )  (.)  ( [ftxt;1] W_t^r )  + b

    which costs rank * (d_v + d_t + 2) * hidden parameters instead of
    d_v * d_t * hidden. Rank 4 / hidden 256 is ~1.84M fusion parameters --
    deliberately close to the gated head (~1.97M total), so a comparison between
    the two measures the fusion operator, not model size.

    Additions over the paper, both for frozen-feature inputs:
      * LayerNorm on each stream first. DINOv3 CLS and SigLIP2 embeddings differ
        in scale, and a product of two projections amplifies that mismatch.
      * modality_dropout: during training, zero one stream for this fraction of
        samples (split evenly between vision and language). Because of the
        appended 1, a zeroed stream reduces the product to the OTHER stream's
        unimodal term, so the head learns to classify from either stream alone --
        robustness to a hallucinated caption or an uninformative crop.
    """

    def __init__(
        self,
        vision_dim: int,
        language_dim: int,
        num_classes: int,
        rank: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.5,
        modality_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= modality_dropout < 1.0:
            raise ValueError(f"modality_dropout must be in [0, 1), got {modality_dropout}")

        self.vision_dim = vision_dim
        self.language_dim = language_dim
        self.rank = rank
        self.hidden_dim = hidden_dim
        self.modality_dropout = modality_dropout

        self.vision_norm = nn.LayerNorm(vision_dim)
        self.language_norm = nn.LayerNorm(language_dim)

        # (rank, d+1, hidden): one factor per rank; the +1 row multiplies the
        # appended constant and carries the unimodal terms.
        self.vision_factor = nn.Parameter(torch.empty(rank, vision_dim + 1, hidden_dim))
        self.language_factor = nn.Parameter(torch.empty(rank, language_dim + 1, hidden_dim))
        self.fusion_weights = nn.Parameter(torch.empty(1, rank))
        self.fusion_bias = nn.Parameter(torch.zeros(1, hidden_dim))

        # Xavier per rank slice. Xavier on the whole 3-D tensor folds hidden_dim
        # into the fan-in and starts every factor ~20x too small.
        for factor in (self.vision_factor, self.language_factor):
            for r in range(rank):
                nn.init.xavier_normal_(factor.data[r])
        nn.init.xavier_normal_(self.fusion_weights)

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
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

        v = self.vision_norm(vision_features)
        t = self.language_norm(language_features)

        if self.training and self.modality_dropout > 0:
            u = torch.rand(v.shape[0], 1, device=v.device)
            half = self.modality_dropout / 2
            v = v * (u >= half)                                  # drop vision
            t = t * ((u < half) | (u >= self.modality_dropout))  # drop language

        ones = v.new_ones(v.shape[0], 1)
        v = torch.cat((v, ones), dim=1)                          # [B, d_v + 1]
        t = torch.cat((t, ones), dim=1)                          # [B, d_t + 1]

        fv = torch.einsum("bd,rdh->rbh", v, self.vision_factor)    # [R, B, H]
        ft = torch.einsum("bd,rdh->rbh", t, self.language_factor)  # [R, B, H]
        fused = torch.einsum("r,rbh->bh", self.fusion_weights[0], fv * ft) + self.fusion_bias

        return self.classifier(fused)


# Hyperparameters each head accepts from the config's [model] table. Anything
# else in [model] (dims, num_classes, fusion) is not a head kwarg.
HEAD_KWARGS = {
    "mlp": (),
    "gated": (),
    "lmf": ("lmf_rank", "lmf_hidden", "modality_dropout"),
}


def head_kwargs_from_config(fusion_type: str, model_cfg: dict) -> dict:
    """[model] lmf_rank/lmf_hidden/modality_dropout -> LowRankFusionHead kwargs."""
    rename = {"lmf_rank": "rank", "lmf_hidden": "hidden_dim"}
    return {rename.get(k, k): model_cfg[k]
            for k in HEAD_KWARGS[fusion_type] if k in model_cfg}


def build_fusion_head(
    fusion_type: str, vision_dim: int, language_dim: int, num_classes: int, **kwargs
) -> nn.Module:
    """Factory so train/eval/inference scripts can switch heads from one flag.

    kwargs go to the head (only 'lmf' takes any: rank, hidden_dim, modality_dropout).
    """
    if fusion_type == "mlp":
        return MaterialClassificationHead(vision_dim, language_dim, num_classes, **kwargs)
    if fusion_type == "gated":
        return GatedMaterialClassificationHead(vision_dim, language_dim, num_classes, **kwargs)
    if fusion_type == "lmf":
        return LowRankFusionHead(vision_dim, language_dim, num_classes, **kwargs)
    raise ValueError(f"Unknown fusion_type '{fusion_type}'. Expected 'mlp', 'gated' or 'lmf'.")

def detect_fusion_type(state_dict) -> str:
    """
    Infer which head produced a checkpoint, from its parameter names.

    The heads have disjoint top-level prefixes -- 'mlp.' for the original
    concat+MLP, 'vision_proj.'/'language_proj.'/'gate.' for the gated one, and
    'vision_factor'/'language_factor' for LMF -- so the checkpoint is
    self-describing.
    """
    keys = list(state_dict.keys())
    if "vision_factor" in keys:
        return "lmf"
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

    Pass fusion_type='mlp'/'gated'/'lmf' to force a choice; 'auto' (default) detects.
    """
    state = torch.load(ckpt_path, map_location=device, weights_only=True)

    detected = detect_fusion_type(state)
    if fusion_type not in ("auto", detected):
        raise ValueError(
            f"--fusion {fusion_type} was requested, but '{ckpt_path}' was trained "
            f"with the '{detected}' head. Drop the flag to autodetect."
        )

    # LMF's rank and hidden size are read off the factor shapes, so a checkpoint
    # loads without the config having to repeat them.
    kwargs = {}
    if detected == "lmf":
        rank, _, hidden = state["vision_factor"].shape
        kwargs = dict(rank=int(rank), hidden_dim=int(hidden))
    model = build_fusion_head(detected, vision_dim, language_dim, num_classes, **kwargs)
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
