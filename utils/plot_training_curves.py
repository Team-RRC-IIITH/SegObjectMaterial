"""
Train-vs-validation curves for several training runs, side by side.

One column per run, loss on top and accuracy below, shared y per row. The
best-val-loss epoch (the checkpoint train_latest_models.py keeps) is marked,
with the val-loss rise after it and the final train-val accuracy gap -- the two
numbers that say whether a run overfit.

    pixi run python utils/plot_training_curves.py \\
        --runs gated=runs/dms_dinov3_siglip2 lmf=runs/dms_dinov3_siglip2_lmf \\
               gated_reg=runs/dms_dinov3_siglip2_gated_reg lmf_reg=runs/dms_dinov3_siglip2_lmf_reg \\
        --title DMS --out results/training_curves/DMS_reg_curves.png
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
TRAIN, VAL = "#2a78d6", "#eb6834"


def load(run_dir):
    """Epoch scalars from every event file in the dir; a resumed run's later file wins."""
    files = sorted(glob.glob(os.path.join(run_dir, "events*")))
    if not files:
        raise SystemExit(f"no TensorBoard event files in {run_dir}")
    out = {}
    for f in files:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ("Loss/train_epoch", "Loss/val_epoch", "Accuracy/train_epoch", "Accuracy/val_epoch"):
            if tag in ea.Tags()["scalars"]:
                out.setdefault(tag, {}).update({e.step: e.value for e in ea.Scalars(tag)})
    steps = sorted(out["Loss/val_epoch"])
    return {k: np.array([out[t][s] for s in steps]) for k, t in
            [("tl", "Loss/train_epoch"), ("vl", "Loss/val_epoch"),
             ("ta", "Accuracy/train_epoch"), ("va", "Accuracy/val_epoch")]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, metavar="LABEL=RUN_DIR")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = [r.split("=", 1) for r in args.runs]
    data = [(label, load(d)) for label, d in runs]
    n = len(data)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 8), sharey="row", facecolor=SURF, squeeze=False)

    print(f"{'run':14s} {'epochs':>6} {'best ep':>7} {'best val loss':>13} {'rise after':>10} "
          f"{'val acc@best':>12} {'train-val gap':>13}")
    for c, (label, r) in enumerate(data):
        ep = np.arange(1, len(r["vl"]) + 1)
        b = int(np.argmin(r["vl"]))
        rise = r["vl"][-1] - r["vl"][b]
        gap = (r["ta"][-1] - r["va"][-1]) * 100
        print(f"{label:14s} {len(ep):6d} {b + 1:7d} {r['vl'][b]:13.4f} {rise:+10.4f} "
              f"{r['va'][b] * 100:11.2f}% {gap:+12.1f}pt")
        for row, (tk, vk, ylab, k) in enumerate([("tl", "vl", "loss", 1), ("ta", "va", "accuracy (%)", 100)]):
            ax = axes[row, c]
            ax.set_facecolor(SURF)
            ax.plot(ep, r[tk] * k, color=TRAIN, lw=2, label="train")
            ax.plot(ep, r[vk] * k, color=VAL, lw=2, label="validation")
            ax.axvline(b + 1, color=INK2, lw=1, ls=(0, (3, 3)))
            ax.plot(b + 1, r[vk][b] * k, "o", ms=8, color=VAL, mec=SURF, mew=2, zorder=5)
            if row == 0:
                ax.set_title(label, color=INK, fontsize=13, loc="left")
                ax.text(0.98, 0.95, f"best epoch {b + 1} / {len(ep)}\nval loss after best: {rise:+.3f}",
                        transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK2)
            else:
                ax.text(0.98, 0.05, f"final train − val acc: {gap:+.1f} pts", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=9, color=INK2)
                ax.set_xlabel("epoch", color=INK2)
            if c == 0:
                ax.set_ylabel(ylab, color=INK2)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=INK2)
    axes[0, 0].legend(frameon=False, loc="center right", labelcolor=INK)
    fig.suptitle(f"{args.title}: training vs validation (best-val-loss checkpoint marked)".lstrip(": "),
                 color=INK, fontsize=14, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=110, facecolor=SURF)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
