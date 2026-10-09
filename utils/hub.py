"""
Publish trained fusion heads to the Hugging Face Hub, and load them back.

The heads are small (1-2M parameters, 4-8 MB) and are what someone needs to
reproduce the evaluation table -- the frozen encoders come from their own
model repos. Checkpoints live only on the lab server (checkpoints/ is
gitignored), so this runs there, not in GitHub Actions.

DRY RUN BY DEFAULT: builds and verifies the upload folder, uploads nothing.

    # stage + verify (no network)
    pixi run python utils/hub.py push --repo_id Team-RRC-IIITH/segobjectmaterial-heads \\
        --config config/config_latest_models_lmf.toml config/config.toml

    # actually upload (private repo unless --public)
    pixi run python utils/hub.py push ... --push

    # load a published head
    from utils.hub import load_head_from_hub
    head, info = load_head_from_hub("Team-RRC-IIITH/segobjectmaterial-heads", "DMS/config_latest_models_lmf")

Each config becomes one subfolder <DATASET>/<config stem>/ holding:
    model.safetensors  weights (the Hub's preferred format)
    model.pth          same weights, for src.fusion_classifier.load_fusion_head
    head.json          head type, dims, classes, encoders, sha256, git commit
    config.toml        the training config, verbatim
    split.json         the held-out source images it was evaluated on
    metrics.json       evaluate.py output, if found
    README.md          model card
plus a top-level README.md indexing every head in the staging folder.

On a shared server the cached Hub token may not be yours: --push prints the
account it authenticates as and refuses a repo outside that account's namespaces.
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import tomli
import torch

from src.fusion_classifier import (detect_fusion_type, head_kwargs_from_config,
                                   load_fusion_head)

ENCODERS = {
    (1024, 768): dict(vision="DINOv3 ViT-L/16 (CLS token, frozen)",
                      language="SigLIP2 base text encoder over Qwen3-VL-8B captions (frozen)",
                      short="DINOv3-SigLIP2", slug="dinov3_siglip2"),
    (768, 768): dict(vision="DINOv2 ViT-B/14 (CLS token, frozen)",
                     language="CLIP ViT-L/14 text encoder over Qwen2.5-VL-7B captions (frozen)",
                     short="DINOv2-CLIP", slug="dinov2_clip"),
}
HEAD_NAMES = {"mlp": "Concat + MLP", "gated": "Gated Multimodal Unit",
              "lmf": "Low-rank Multimodal Fusion"}
DATASETS = {"apple_dms": ("DMS", "Apple Dense Material Segmentation", "config/material_classes.json"),
            "FMD": ("FMD", "Flickr Material Database", "config/FMD_material_classes.json")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def redact_paths(text):
    """Absolute server paths -> <local>/<basename>: a model page should not publish
    the lab server's directory layout and user names."""
    import re
    return re.sub(r'"(/[^"\n]+)"', lambda m: f'"<local>/{os.path.basename(m.group(1).rstrip("/"))}"', text)


def git_commit():
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def find_metrics(ckpt_path):
    """Newest evaluate.py output whose checkpoint is this one."""
    hits = []
    for p in glob.glob(os.path.join(ROOT, "results", "**", "*_metrics.json"), recursive=True):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if os.path.abspath(d.get("checkpoint", "")) == os.path.abspath(ckpt_path):
            hits.append((os.path.getmtime(p), p, d))
    return max(hits)[1:] if hits else (None, None)


def stage_head(config_path, staging):
    """Build one head's folder; returns its index entry. Verifies the weights load."""
    cfg = tomli.load(open(config_path, "rb"))
    m, ckpt = cfg["model"], cfg["inference"]["checkpoint_path"]
    if not os.path.exists(ckpt):
        raise SystemExit(f"{config_path}: checkpoint {ckpt} not found -- train it first")
    ds_key, ds_name, classes_path = DATASETS[cfg["data"]["dataset_type"]]
    dims = (m["vision_dim"], m["language_dim"])
    if dims not in ENCODERS:
        raise SystemExit(f"{config_path}: no known encoder pair for dims {dims}")
    enc = ENCODERS[dims]
    names = json.load(open(os.path.join(ROOT, classes_path)))["names"]

    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    kind = detect_fusion_type(state)
    if m.get("fusion", kind) != kind:
        raise SystemExit(f"{config_path} says fusion={m['fusion']!r} but {ckpt} holds a {kind!r} "
                         "head -- refusing to publish a mislabelled model")
    head, _ = load_fusion_head(ckpt, dims[0], dims[1], m["num_classes"])
    n_params = sum(p.numel() for p in head.parameters())

    # Name the folder by what the head IS (encoders, fusion, recipe), not by the
    # config file name -- "DMS/config" says nothing on a model page.
    t = cfg["training"]
    regularised = (t.get("lr_schedule", "constant") != "constant"
                   or int(t.get("early_stopping_patience", 0)) > 0)
    name = f"{enc['slug']}_{kind}" + ("_reg" if regularised else "")
    sub = f"{ds_key}/{name}"
    prev = os.path.join(staging, sub, "head.json")
    if os.path.exists(prev) and json.load(open(prev))["source"]["config"] != os.path.relpath(config_path, ROOT):
        sub = f"{ds_key}/{name}__{os.path.splitext(os.path.basename(config_path))[0]}"
    out = os.path.join(staging, sub)
    os.makedirs(out, exist_ok=True)

    from safetensors.torch import load_file, save_file
    save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(out, "model.safetensors"))
    shutil.copyfile(ckpt, os.path.join(out, "model.pth"))
    open(os.path.join(out, "config.toml"), "w").write(redact_paths(open(config_path).read()))
    split = os.path.splitext(ckpt)[0] + ".split.json"
    if os.path.exists(split):
        shutil.copyfile(split, os.path.join(out, "split.json"))
    metrics_path, metrics = find_metrics(ckpt)
    if metrics:
        open(os.path.join(out, "metrics.json"), "w").write(redact_paths(json.dumps(metrics, indent=2)))

    # verify: both files reproduce the original head exactly
    reloaded, _ = load_fusion_head(os.path.join(out, "model.pth"), dims[0], dims[1], m["num_classes"])
    st = load_file(os.path.join(out, "model.safetensors"))
    assert all(torch.equal(st[k], state[k]) for k in state), "safetensors mismatch"
    x_v, x_t = torch.randn(4, dims[0]), torch.randn(4, dims[1])
    assert torch.equal(reloaded(x_v, x_t), head(x_v, x_t)), "model.pth does not reproduce the head"

    info = dict(
        fusion=kind, head=HEAD_NAMES[kind], head_kwargs=head_kwargs_from_config(kind, m),
        vision_dim=dims[0], language_dim=dims[1], num_classes=m["num_classes"], classes=names,
        dataset=ds_name, dataset_key=ds_key, encoders=enc, parameters=n_params,
        training=dict(learning_rate=t["learning_rate"], epochs=t["epochs"],
                      batch_size=t["batch_size"], weight_decay=t.get("weight_decay", 1e-4),
                      lr_schedule=t.get("lr_schedule", "constant"),
                      early_stopping_patience=t.get("early_stopping_patience", 0),
                      checkpoint="best validation loss"),
        sha256=dict(safetensors=sha256(os.path.join(out, "model.safetensors")),
                    pth=sha256(os.path.join(out, "model.pth"))),
        source=dict(config=os.path.relpath(config_path, ROOT), git_commit=git_commit(),
                    checkpoint_mtime=datetime.datetime.fromtimestamp(os.path.getmtime(ckpt)).isoformat(timespec="seconds")),
        metrics=None if not metrics else dict(mIoU=metrics["mIoU"], mAcc=metrics["mAcc"],
                                              eval_samples=metrics["num_eval_samples"]),
    )
    json.dump(info, open(os.path.join(out, "head.json"), "w"), indent=2)
    open(os.path.join(out, "README.md"), "w").write(model_card(sub, info))
    return sub, info


def model_card(sub, info, repo_id="<repo_id>"):
    mt = info["metrics"]
    res = ("| mIoU | mAcc | eval samples |\n|---|---|---|\n"
           f"| {mt['mIoU']:.4f} | {mt['mAcc']:.4f} | {mt['eval_samples']:,} |"
           if mt else "_Not evaluated yet._")
    kw = ", ".join(f"{k}={v}" for k, v in info["head_kwargs"].items()) or "defaults"
    return f"""# {info['encoders']['short']} + {info['head']} on {info['dataset']}

A material-classification **fusion head** from SegObjectMaterial. It classifies the
material of a masked object from two frozen embeddings:

| | |
|---|---|
| vision | {info['encoders']['vision']} -> {info['vision_dim']}-d |
| language | {info['encoders']['language']} -> {info['language_dim']}-d |
| head | {info['head']} (`{info['fusion']}`, {kw}), {info['parameters']:,} parameters |
| classes | {info['num_classes']} ({info['dataset']}) |

**This repo holds only the head.** Features must come from the same encoders,
captioner and prompts as training (see the SegObjectMaterial repository); the
encoders are downloaded from their own model pages under their own licenses.

## Evaluation

Held-out split recorded in `split.json` (source images never seen in training).
Single training run -- differences under ~0.5 mIoU points between heads are within
run-to-run noise.

{res}

## Training

```json
{json.dumps(info['training'], indent=2)}
```

## Use

```python
from utils.hub import load_head_from_hub      # SegObjectMaterial repository
head, info = load_head_from_hub("{repo_id}", "{sub}")
logits = head(vision_features, language_features)   # [B, {info['vision_dim']}], [B, {info['language_dim']}]
```

## Integrity

- `model.safetensors` sha256 `{info['sha256']['safetensors']}`
- source config `{info['source']['config']}`, code commit `{info['source']['git_commit']}`
"""


def index_card(staging, repo_id, license_):
    rows = []
    for hj in sorted(glob.glob(os.path.join(staging, "*", "*", "head.json"))):
        i = json.load(open(hj))
        sub = os.path.relpath(os.path.dirname(hj), staging)
        mt = i["metrics"]
        rows.append(f"| [`{sub}`]({sub}) | {i['dataset_key']} "
                    f"| {i['encoders']['short']} | {i['head']} | "
                    + (f"{mt['mIoU']:.4f} | {mt['mAcc']:.4f}" if mt else "- | -") + " |")
    return f"""---
license: {license_}
library_name: pytorch
tags:
- material-classification
- multimodal-fusion
- robotics
---

# SegObjectMaterial fusion heads

Trained heads that classify an object's material from frozen vision + language
embeddings. Each folder holds one head with its weights, training config,
held-out split, evaluation metrics and model card.

| head | dataset | encoders | fusion | mIoU | mAcc |
|---|---|---|---|---|---|
{chr(10).join(rows)}

Every row is a single training run; see each folder's README for caveats.
"""


def push(args):
    staging = os.path.abspath(args.staging_dir or os.path.join(
        ROOT, "results", "hub_staging", args.repo_id.replace("/", "__")))
    os.makedirs(staging, exist_ok=True)
    for c in args.config:
        sub, info = stage_head(c, staging)
        card = model_card(sub, info, args.repo_id)
        open(os.path.join(staging, sub, "README.md"), "w").write(card)
        mt = info["metrics"]
        print(f"[staged] {sub}: {info['head']}, {info['parameters']:,} params, "
              + (f"mIoU {mt['mIoU']:.4f} mAcc {mt['mAcc']:.4f}" if mt else "no metrics found")
              + " -- weights verified")
    def write_index(license_):
        open(os.path.join(staging, "README.md"), "w").write(
            index_card(staging, args.repo_id, license_))

    write_index(args.license or "other")
    print(f"[staged] {staging}")

    if not args.push:
        print("\nDry run: nothing uploaded. Inspect the folder above, then re-run with --push.")
        return staging

    from huggingface_hub import HfApi
    api = HfApi(token=args.token or os.environ.get("HF_TOKEN"))
    who = api.whoami()
    namespaces = {who["name"]} | {o["name"] for o in who.get("orgs", [])}
    owner = args.repo_id.split("/")[0]
    print(f"[hub] authenticated as '{who['name']}' (orgs: {sorted(namespaces - {who['name']}) or 'none'})")
    if owner not in namespaces:
        raise SystemExit(f"'{owner}' is not this token's account or one of its orgs -- refusing. "
                         "On a shared server the cached token may be someone else's: run "
                         "`hf auth login` with your own token, or pass --token.")
    if api.repo_exists(args.repo_id):
        # An existing repo may hold the owner's own files and license. Keep its
        # license unless --license overrides it (an earlier version of this script
        # replaced a repo's cc-by-nc-4.0 with the 'other' placeholder), and say
        # which files are not ours, so nothing there is mistaken for an upload.
        existing = api.list_repo_files(args.repo_id)
        ours = {os.path.relpath(os.path.join(d, f), staging)
                for d, _, fs in os.walk(staging) for f in fs}
        foreign = sorted(set(existing) - ours - {".gitattributes"})
        if foreign:
            print(f"[hub] {args.repo_id} already holds {len(foreign)} other file(s); left untouched, "
                  f"e.g. {foreign[:3]}")
        if args.license is None and "README.md" in existing:
            from huggingface_hub import hf_hub_download
            import re
            m = re.search(r"^license:\s*(\S+)", open(hf_hub_download(args.repo_id, "README.md")).read(), re.M)
            if m:
                write_index(m.group(1))
                print(f"[hub] keeping the repo's license: {m.group(1)}")
    api.create_repo(args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
    commit = api.upload_folder(folder_path=staging, repo_id=args.repo_id, repo_type="model",
                               commit_message=args.message or f"Upload {len(args.config)} head(s) "
                               f"from {git_commit()[:12]}")
    print(f"[hub] uploaded -> https://huggingface.co/{args.repo_id} "
          f"({'public' if args.public else 'private'})\n[hub] commit {commit.oid if hasattr(commit, 'oid') else commit}")
    return staging


def load_head_from_hub(repo_id, subfolder, revision=None, device="cpu"):
    """Download one published head and return (model, head.json dict)."""
    from huggingface_hub import hf_hub_download
    info = json.load(open(hf_hub_download(repo_id, f"{subfolder}/head.json", revision=revision)))
    path = hf_hub_download(repo_id, f"{subfolder}/model.pth", revision=revision)
    if sha256(path) != info["sha256"]["pth"]:
        raise RuntimeError(f"{repo_id}/{subfolder}/model.pth does not match its recorded sha256")
    head, _ = load_fusion_head(path, info["vision_dim"], info["language_dim"], info["num_classes"],
                               device=device)
    return head, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("push", help="stage (and with --push, upload) trained heads")
    p.add_argument("--repo_id", required=True, help="e.g. Team-RRC-IIITH/segobjectmaterial-heads")
    p.add_argument("--config", nargs="+", required=True, help="training config(s) of the heads")
    p.add_argument("--push", action="store_true", help="actually upload (default: dry run)")
    p.add_argument("--public", action="store_true", help="create the repo public (default: private)")
    p.add_argument("--license", default=None,
                   help="model-card license (default: keep the existing repo's, else 'other')")
    p.add_argument("--staging_dir", default=None)
    p.add_argument("--token", default=None, help="defaults to HF_TOKEN / the cached login")
    p.add_argument("--message", default=None, help="Hub commit message")
    args = ap.parse_args()
    if args.cmd == "push":
        push(args)


if __name__ == "__main__":
    main()
