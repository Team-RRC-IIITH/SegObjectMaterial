"""Metric maths, the cached-feature dataset, the leakage-free split, and losses."""

import numpy as np
import pytest
import torch

from tests.helpers import make_feature_cache


def test_compute_metrics_matches_hand_calculation():
    from evaluate import compute_metrics
    # class 2 is ABSENT from the eval split (zero row) but PREDICTED once
    conf = np.array([[5, 1, 1],
                     [2, 3, 0],
                     [0, 0, 0]])
    acc, iou, macc, miou = compute_metrics(conf)
    assert list(acc[:2]) == pytest.approx([5 / 7, 3 / 5])
    assert list(iou) == pytest.approx([5 / 9, 3 / 6, 0.0])
    # mAcc: present classes only; mIoU: present OR predicted (class 2 counts as 0)
    assert macc == pytest.approx((5 / 7 + 3 / 5) / 2)
    assert miou == pytest.approx((5 / 9 + 0.5 + 0.0) / 3)


def test_serialized_dataset_unrolls_and_pools(tmp_path):
    from utils.dataset import SerializedTensorDataset
    d = tmp_path / "cache"
    d.mkdir()
    # one file holding 3 objects; one with a sequence dimension to mean-pool
    torch.save(torch.randn(3, 8), d / "a__x_vision.pt")
    torch.save(torch.randn(3, 4), d / "a__x_language.pt")
    torch.save(torch.tensor(1), d / "a__x_label.pt")
    torch.save(torch.randn(8), d / "b__y_vision.pt")
    torch.save(torch.randn(5, 4), d / "b__y_language.pt")   # [seq, dim] -> pooled
    torch.save(torch.tensor(2), d / "b__y_label.pt")
    torch.save(torch.randn(8), d / "c__z_vision.pt")        # incomplete triplet: skipped
    ds = SerializedTensorDataset(str(d))
    assert len(ds) == 3 + 1
    v, t, y = ds[3]
    assert v.shape == (8,) and t.shape == (4,) and int(y) == 2
    assert list(ds.get_groups()) == ["a", "a", "a", "b"]


def test_split_is_grouped_and_stratified(tmp_path):
    from utils.dataset import SerializedTensorDataset, stratified_group_split
    make_feature_cache(str(tmp_path / "c"), n_classes=3, images_per_class=20, crops_per_image=2)
    ds = SerializedTensorDataset(str(tmp_path / "c"))
    tr, va = stratified_group_split(ds, val_ratio=0.2, seed=42)
    g, y = ds.get_groups(), ds.get_labels()
    assert not set(g[tr]) & set(g[va]), "crops of one image leaked across the split"
    assert set(y[va]) == {0, 1, 2}, "every class must be in validation"
    assert 0.15 < len(va) / len(ds) < 0.25
    tr2, va2 = stratified_group_split(ds, val_ratio=0.2, seed=42)
    assert np.array_equal(va, va2), "split must be reproducible for a seed"


def test_class_weights_favour_rare_classes_and_sce_is_finite():
    from src.losses import SymmetricCrossEntropyLoss, compute_enet_class_weights
    labels = np.array([0] * 90 + [1] * 9 + [2] * 1)
    w = compute_enet_class_weights(labels, num_classes=3)
    assert (w > 0).all() and w[2] > w[1] > w[0]
    loss = SymmetricCrossEntropyLoss(class_weights=w, alpha=1.0, beta=0.5)
    out = loss(torch.randn(6, 3), torch.tensor([0, 1, 2, 0, 1, 2]))
    assert torch.isfinite(out)
