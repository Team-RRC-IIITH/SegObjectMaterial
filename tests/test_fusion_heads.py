"""The three fusion heads: shapes, gradients, and self-describing checkpoints."""

import pytest
import torch

from src.fusion_classifier import (build_fusion_head, detect_fusion_type,
                                   head_kwargs_from_config, load_fusion_head)

HEADS = ["mlp", "gated", "lmf"]
V, L, C = 1024, 768, 57          # DINOv3 + SigLIP2, DMS classes


@pytest.mark.parametrize("fusion", HEADS)
def test_forward_backward(fusion):
    torch.manual_seed(0)
    m = build_fusion_head(fusion, V, L, C)
    v, t = torch.randn(8, V), torch.randn(8, L)
    out = m(v, t)
    assert out.shape == (8, C)
    torch.nn.functional.cross_entropy(out, torch.randint(0, C, (8,))).backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("fusion", HEADS)
def test_dimension_mismatch_is_a_clear_error(fusion):
    m = build_fusion_head(fusion, V, L, C)
    with pytest.raises(ValueError, match="Dimension Mismatch"):
        m(torch.randn(2, V), torch.randn(2, L + 1))


@pytest.mark.parametrize("fusion", HEADS)
def test_checkpoint_round_trip_autodetects_head(fusion, tmp_path):
    torch.manual_seed(0)
    m = build_fusion_head(fusion, V, L, C).eval()
    ck = tmp_path / f"{fusion}.pth"
    torch.save(m.state_dict(), ck)
    loaded, kind = load_fusion_head(str(ck), V, L, C)
    assert kind == fusion == detect_fusion_type(torch.load(ck, weights_only=True))
    v, t = torch.randn(4, V), torch.randn(4, L)
    assert torch.allclose(loaded(v, t), m(v, t))


def test_forcing_the_wrong_head_fails(tmp_path):
    ck = tmp_path / "g.pth"
    torch.save(build_fusion_head("gated", V, L, C).state_dict(), ck)
    with pytest.raises(ValueError, match="was trained"):
        load_fusion_head(str(ck), V, L, C, fusion_type="mlp")


def test_lmf_rank_and_hidden_are_read_back_from_the_checkpoint(tmp_path):
    m = build_fusion_head("lmf", V, L, C, rank=8, hidden_dim=128).eval()
    ck = tmp_path / "lmf.pth"
    torch.save(m.state_dict(), ck)
    loaded, _ = load_fusion_head(str(ck), V, L, C)       # no hints given
    assert (loaded.rank, loaded.hidden_dim) == (8, 128)


def test_lmf_config_keys_map_to_head_kwargs():
    cfg = {"fusion": "lmf", "vision_dim": V, "lmf_rank": 4, "lmf_hidden": 256,
           "modality_dropout": 0.2}
    assert head_kwargs_from_config("lmf", cfg) == {"rank": 4, "hidden_dim": 256,
                                                   "modality_dropout": 0.2}
    assert head_kwargs_from_config("gated", cfg) == {}


def test_lmf_modality_dropout():
    m = build_fusion_head("lmf", V, L, C, modality_dropout=0.2)
    m.eval()
    v, t = torch.randn(4, V), torch.randn(4, L)
    assert torch.equal(m(v, t), m(v, t)), "eval mode must be deterministic"
    with pytest.raises(ValueError):
        build_fusion_head("lmf", V, L, C, modality_dropout=1.0)


def test_lmf_and_gated_have_comparable_size():
    # The LMF-vs-gated ablation compares fusion operators, not model size.
    n = lambda m: sum(p.numel() for p in m.parameters())
    gated, lmf = n(build_fusion_head("gated", V, L, C)), n(build_fusion_head("lmf", V, L, C))
    assert abs(lmf - gated) / gated < 0.10


def test_unknown_head_is_rejected():
    with pytest.raises(ValueError, match="Unknown fusion_type"):
        build_fusion_head("transformer", V, L, C)
