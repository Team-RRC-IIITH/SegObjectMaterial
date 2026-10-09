"""utils/hub.py: staging is verified and path-clean, and a staged head loads back.

No network: the Hub download is pointed at the staged folder.
"""

import json
import os

import torch

from src.fusion_classifier import build_fusion_head
from tests.helpers import write_train_config


def stage(tmp_path, fusion="lmf"):
    from utils import hub
    torch.manual_seed(0)
    head = build_fusion_head(fusion, 1024, 768, 10).eval()
    cfg = write_train_config(str(tmp_path / f"{fusion}.toml"), tmp_path, "/scratch2/x/cache",
                             fusion, 10, vision_dim=1024, language_dim=768)
    torch.save(head.state_dict(), tmp_path / f"ckpt_{fusion}.pth")
    staging = str(tmp_path / "staging")
    sub, info = hub.stage_head(cfg, staging)
    return hub, head, staging, sub, info


def test_stage_writes_verified_clean_folder(tmp_path):
    hub, _, staging, sub, info = stage(tmp_path)
    assert sub == "FMD/dinov3_siglip2_lmf", "folders are named by encoders + fusion"
    out = os.path.join(staging, sub)
    for f in ("model.safetensors", "model.pth", "head.json", "config.toml", "README.md"):
        assert os.path.exists(os.path.join(out, f)), f
    assert info["sha256"]["pth"] == hub.sha256(os.path.join(out, "model.pth"))
    assert "/scratch2" not in open(os.path.join(out, "config.toml")).read(), \
        "server paths must be redacted before publishing"


def test_mislabelled_head_is_refused(tmp_path):
    from utils import hub
    cfg = write_train_config(str(tmp_path / "c.toml"), tmp_path, "/x", "mlp", 10,
                             vision_dim=1024, language_dim=768)
    torch.save(build_fusion_head("gated", 1024, 768, 10).state_dict(), tmp_path / "ckpt_mlp.pth")
    try:
        hub.stage_head(cfg, str(tmp_path / "s"))
    except SystemExit as e:
        assert "mislabelled" in str(e)
    else:
        raise AssertionError("a config/checkpoint head mismatch must not be published")


def test_staged_head_loads_back(tmp_path):
    hub, head, staging, sub, _ = stage(tmp_path)
    import huggingface_hub
    real = huggingface_hub.hf_hub_download
    huggingface_hub.hf_hub_download = lambda repo, filename, revision=None: os.path.join(staging, filename)
    try:
        loaded, info = hub.load_head_from_hub("any/repo", sub)
    finally:
        huggingface_hub.hf_hub_download = real
    v, t = torch.randn(3, 1024), torch.randn(3, 768)
    assert torch.equal(loaded(v, t), head(v, t)) and info["fusion"] == "lmf"


def test_dry_run_never_contacts_the_hub(tmp_path):
    hub, _, staging, _, _ = stage(tmp_path)
    import huggingface_hub

    def boom(*a, **k):
        raise AssertionError("dry run created a Hub client")

    real = huggingface_hub.HfApi
    huggingface_hub.HfApi = boom
    try:
        args = type("A", (), dict(repo_id="org/name", config=[], push=False, public=False,
                                  license="other", staging_dir=staging, token=None, message=None))
        hub.push(args)
    finally:
        huggingface_hub.HfApi = real
    index = open(os.path.join(staging, "README.md")).read()
    assert "FMD/dinov3_siglip2_lmf" in index, "index lists every staged head"
