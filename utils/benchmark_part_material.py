"""
Per-module execution time for the part+material inference pipeline.

Every GPU section is wrapped in torch.cuda.synchronize() -- CUDA calls are
asynchronous, so timing them without a sync measures queue-submission latency
rather than actual work, which typically under-reports by an order of magnitude.

    pixi run python utils/benchmark_part_material.py --scene 000000

One-off model loads are reported separately from per-item inference, because
only the latter scales with scene content.
"""

import argparse
import json
import os
import statistics as st
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import tomli
import torch
from PIL import Image

from utils.part_common import (DEFAULT_CONCEPTS, _sam3_masks, detect_objects_sam3,
                               load_frame_objects, load_sam3, release_cuda_memory,
                               ON_OBJECT_MIN, PART_FRAC_MIN, PART_FRAC_MAX)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class T:
    """Accumulate wall-clock per named stage."""
    def __init__(self): self.d = {}
    def __call__(self, name):
        t = self
        class Ctx:
            def __enter__(s): sync(); s.t0 = time.perf_counter(); return s
            def __exit__(s, *a): sync(); t.d.setdefault(name, []).append(time.perf_counter() - s.t0)
        return Ctx()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--scene", default="000000")
    ap.add_argument("--frame_id", default="000001")
    ap.add_argument("--config", default="config/fmd_config_latest_models.toml")
    ap.add_argument("--classes", default="config/FMD_material_classes.json")
    ap.add_argument("--concepts", nargs="+", default=DEFAULT_CONCEPTS)
    ap.add_argument("--out", default="results/partmaterial/timing.json")
    args = ap.parse_args()

    cfg = tomli.load(open(args.config, "rb"))
    scene_dir = os.path.join(args.data_root, args.scene)
    t = T()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    with t("00 read RGB + masks"):
        rgb, _ = load_frame_objects(scene_dir, args.frame_id, min_area=10**9)

    with t("01 LOAD SAM 3"):
        models = load_sam3()
    proc, sam, device = models

    with t("02 object detection (1 call)"):
        objs = detect_objects_sam3(rgb, prompt="item", models=models, verbose=False)

    # part proposal, timed per concept-call so the per-call cost is visible
    W, H = rgb.size
    parts = []
    with t("03 part proposal TOTAL"):
        for name, gt in objs:
            ys, xs = np.where(gt)
            pw, ph = int((xs.max()-xs.min())*0.2), int((ys.max()-ys.min())*0.2)
            bx0, by0 = max(0, xs.min()-pw), max(0, ys.min()-ph)
            bx1, by1 = min(W, xs.max()+pw), min(H, ys.max()+ph)
            crop = rgb.crop((bx0, by0, bx1, by1)); gtc = gt[by0:by1, bx0:bx1]
            for c in args.concepts:
                with t("03a   one SAM3 concept call"):
                    found = _sam3_masks(proc, sam, device, crop, c, 0.50)
                for score, m in found:
                    if m.sum() == 0: continue
                    inter = (m & gtc).sum()
                    if inter/m.sum() < ON_OBJECT_MIN: continue
                    f = inter/max(gtc.sum(), 1)
                    if not (PART_FRAC_MIN <= f <= PART_FRAC_MAX): continue
                    full = np.zeros((H, W), bool); full[by0:by1, bx0:bx1] = (m & gtc)
                    parts.append(dict(name=name, concept=c, score=float(score),
                                      frac=float(f), mask=full))
    n_calls = len(objs)*len(args.concepts)

    with t("04 release SAM 3"):
        models = None; proc = None; sam = None
        release_cuda_memory()

    from src.fusion_classifier import load_fusion_head
    from src.streams import build_streams, language_features_for_box
    with t("05 LOAD material stack"):
        vision, language, kind = build_streams(cfg["model"]["vision_dim"])
        head, _ = load_fusion_head(cfg["inference"]["checkpoint_path"],
                                   cfg["model"]["vision_dim"], cfg["model"]["language_dim"],
                                   cfg["model"]["num_classes"], device=dev)
    names = json.load(open(args.classes))["names"]

    for p in parts:
        mp = Image.fromarray((p["mask"]*255).astype(np.uint8), mode="L")
        ys, xs = np.where(p["mask"])
        bb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        with torch.no_grad():
            with t("06a   vision (DINOv3)"):
                v = vision.extract_features(rgb, mask=mp).to(dev)
            with t("06b   language (Qwen3-VL + SigLIP2)"):
                l = language_features_for_box(language, rgb, bb).to(dev)
            with t("06c   fusion head"):
                _ = torch.softmax(head(v, l), -1)

    print(f"\n{'='*74}\n  Part+material inference timing — scene {args.scene} frame {args.frame_id}")
    print(f"  {gpu} | {len(objs)} objects, {len(parts)} parts, {n_calls} SAM3 concept calls\n{'='*74}")
    print(f"  {'stage':<40}{'calls':>6}{'mean':>10}{'total':>11}")
    print("  " + "-"*72)
    one_off = total_scaling = 0.0
    for k in sorted(t.d):
        v = t.d[k]; tot = sum(v)
        print(f"  {k:<40}{len(v):>6}{tot/len(v):>9.2f}s{tot:>10.2f}s")
        if "LOAD" in k: one_off += tot
        elif not k.startswith(("03a", "06a", "06b", "06c")): total_scaling += tot
    print("  " + "-"*72)
    print(f"  {'one-off model loads':<40}{'':>6}{'':>10}{one_off:>10.2f}s")
    print(f"  {'per-frame work (excl. loads)':<40}{'':>6}{'':>10}{total_scaling:>10.2f}s")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({k: dict(calls=len(v), mean_s=sum(v)/len(v), total_s=sum(v)) for k, v in t.d.items()},
              open(args.out, "w"), indent=1)
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
