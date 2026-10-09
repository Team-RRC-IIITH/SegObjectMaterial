"""
End-to-end: train_latest_models.py -> evaluate.py on a synthetic feature cache.

Runs the REAL scripts as subprocesses for every fusion head, on CPU, in about a
minute. The synthetic features are class-separable, so a pipeline that trains
and evaluates correctly must clearly beat chance -- a broken loss, label
mapping, split or checkpoint load would not.
"""

import json
import os

import pytest

from tests.helpers import make_feature_cache, run, write_train_config

N_CLASSES = 3


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    d = tmp_path_factory.mktemp("cache")
    make_feature_cache(str(d), n_classes=N_CLASSES, images_per_class=20, crops_per_image=2)
    return str(d)


@pytest.mark.slow
@pytest.mark.parametrize("fusion", ["mlp", "gated", "lmf"])
def test_train_then_evaluate(fusion, cache, tmp_path):
    cfg = write_train_config(str(tmp_path / "c.toml"), tmp_path, cache, fusion, N_CLASSES,
                             epochs=12)
    log = run(["train_latest_models.py", "--config", cfg])
    assert "Training successfully completed" in log
    ckpt = tmp_path / f"ckpt_{fusion}.pth"
    for suffix in (".pth", ".resume.pth", ".split.json"):
        assert os.path.exists(str(ckpt).replace(".pth", suffix)), suffix

    out = tmp_path / "eval"
    run(["evaluate.py", "--config", cfg, "--cache_dir", cache, "--output_dir", str(out)])
    m = json.load(open(out / "FMD_c_metrics.json"))          # <dataset>_<config stem>
    assert m["fusion_type"] == fusion, "evaluate.py must detect the head from the checkpoint"
    split = json.load(open(str(ckpt).replace(".pth", ".split.json")))
    assert m["num_eval_samples"] == 2 * len(split["val_groups"]), "scored the held-out images"
    assert m["mAcc"] > 0.8, f"separable data, chance is 0.33 -- got {m['mAcc']:.2f}"


@pytest.mark.slow
def test_regularised_recipe_early_stopping_and_resume(cache, tmp_path):
    reg = ('weight_decay = 1e-2\nlr_schedule = "cosine"\nmin_lr = 1e-6\n'
           "early_stopping_patience = 2")
    cfg = write_train_config(str(tmp_path / "r.toml"), tmp_path, cache, "lmf", N_CLASSES,
                             epochs=4, extra_training=reg, extra_model="modality_dropout = 0.2")
    log = run(["train_latest_models.py", "--config", cfg])
    assert "schedule=cosine" in log and "patience 2" in log

    # resume with a larger budget: must continue, not restart
    text = open(cfg).read().replace("epochs = 4", "epochs = 6")
    open(cfg, "w").write(text)
    log = run(["train_latest_models.py", "--config", cfg, "--resume"])
    assert "[Resume] Loaded" in log
    assert "Epoch [01/" not in log, "a resumed run must not restart from epoch 1"
