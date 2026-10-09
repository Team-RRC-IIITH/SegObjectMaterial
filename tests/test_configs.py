"""
Every config in config/ must be trainable as written.

Each rule here is a bug that actually happened in this repo:
  * a config with no `fusion` key silently trained a GATED head into a run meant
    to be the paper's MLP baseline;
  * two heads sharing an output name overwrote each other's results;
  * a config whose dims did not match its stream pair only failed hours into a
    run, in the fusion head.
"""

import collections
import glob
import json
import os

import pytest
import tomli

from src.fusion_classifier import HEAD_KWARGS, build_fusion_head, head_kwargs_from_config

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIGS = sorted(glob.glob(os.path.join(ROOT, "config", "*.toml")))
CLASSES = {"apple_dms": "config/material_classes.json", "FMD": "config/FMD_material_classes.json"}
# vision/language widths of each stream pair (see run_serialization*.py)
STREAM_DIMS = {(768, 768), (1024, 768)}


def load(path):
    with open(path, "rb") as f:
        return tomli.load(f)


def test_configs_exist():
    assert CONFIGS, "no config/*.toml found"


@pytest.mark.parametrize("path", CONFIGS, ids=os.path.basename)
def test_config_is_complete_and_buildable(path):
    c = load(path)
    for section in ("data", "model", "training", "inference", "logging"):
        assert section in c, f"missing [{section}]"
    m, t = c["model"], c["training"]

    assert "fusion" in m, ('[model] fusion is required -- without it train_latest_models.py '
                           'defaults to "gated", whatever the run is meant to be')
    assert m["fusion"] in HEAD_KWARGS, f"unknown fusion {m['fusion']!r}"
    assert (m["vision_dim"], m["language_dim"]) in STREAM_DIMS, "dims match no stream pair"

    names = json.load(open(os.path.join(ROOT, CLASSES[c["data"]["dataset_type"]])))["names"]
    assert m["num_classes"] == len(names), "num_classes != class list length"

    build_fusion_head(m["fusion"], m["vision_dim"], m["language_dim"], m["num_classes"],
                      **head_kwargs_from_config(m["fusion"], m))

    for k in ("batch_size", "learning_rate", "epochs", "val_ratio", "tensorboard_log_dir"):
        assert k in t, f"[training] {k} missing"
    assert 0 < t["val_ratio"] < 1
    assert t.get("lr_schedule", "constant") in ("constant", "cosine")
    assert int(t.get("early_stopping_patience", 0)) >= 0
    assert float(t.get("weight_decay", 1e-4)) >= 0


@pytest.mark.parametrize("key", [("inference", "checkpoint_path"),
                                 ("training", "tensorboard_log_dir"),
                                 ("logging", "wandb_run_name")], ids=lambda k: k[1])
def test_outputs_are_unique_across_configs(key):
    seen = collections.defaultdict(list)
    for p in CONFIGS:
        seen[load(p)[key[0]][key[1]]].append(os.path.basename(p))
    clashes = {v: f for v, f in seen.items() if len(f) > 1}
    assert not clashes, f"configs would overwrite each other's {key[1]}: {clashes}"
