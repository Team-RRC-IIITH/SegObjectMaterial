import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_enet_class_weights(labels, num_classes: int) -> torch.Tensor:
    """
    Class balancing weights as used by the Apple DMS paper (originally from ENet).

        W_i = 1 / log(1.02 + F_i / sum_j(F_j))

    The 1.02 offset bounds the weights to roughly [1, 50] as a class probability
    approaches 0, so classes absent from the split get ~50 rather than infinity.

    Args:
        labels: iterable of integer class ids present in the training split.
        num_classes: total label space size (from config[model][num_classes]).

    Returns:
        FloatTensor [num_classes] of per-class weights.
    """
    labels = np.asarray(list(labels), dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)

    total = counts.sum()
    if total <= 0:
        raise ValueError("Cannot compute class weights from an empty label set.")

    probs = counts / total
    weights = 1.0 / np.log(1.02 + probs)

    return torch.tensor(weights, dtype=torch.float32)


class SymmetricCrossEntropyLoss(nn.Module):
    """
    Symmetric Cross Entropy (Wang et al. 2019), as adopted by the Apple DMS paper
    to avoid overfitting to noisy material labels.

        L_SCE = alpha * L_CE + beta * L_RCE
        L_CE  = -sum(P log Q)      (standard cross entropy)
        L_RCE = -sum(Q log P)      (reverse cross entropy)

    P is the one-hot target and Q the predicted distribution. log(0) is undefined
    in the reverse term, so the zero entries of P are assigned the constant `A`
    (the paper's convention, A = -4). Class weights are applied to both terms.
    """

    def __init__(
        self,
        class_weights: torch.Tensor = None,
        alpha: float = 1.0,
        beta: float = 0.5,
        A: float = -4.0,
    ) -> None:
        super().__init__()

        self.alpha = alpha
        self.beta = beta
        self.A = A

        if class_weights is not None:
            # Registered as a buffer so .to(device) / state_dict follow the module
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]

        ce = F.cross_entropy(logits, targets, weight=self.class_weights)

        # Reverse cross entropy: -sum(Q log P) with log(0) := A
        pred = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes).to(pred.dtype)
        log_target = torch.where(
            one_hot > 0, torch.zeros_like(one_hot), torch.full_like(one_hot, self.A)
        )
        rce_per_sample = -(pred * log_target).sum(dim=1)

        if self.class_weights is not None:
            sample_weights = self.class_weights[targets]
            rce = (rce_per_sample * sample_weights).sum() / sample_weights.sum().clamp(min=1e-8)
        else:
            rce = rce_per_sample.mean()

        return self.alpha * ce + self.beta * rce
