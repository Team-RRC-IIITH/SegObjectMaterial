"""
SAM 3 object masks vs GraspClutter6D ground truth, side by side.

    pixi run python utils/compare_sam3_gt.py --scenes 000000 000001 000003

Three panels per scene: RGB | ground truth | SAM 3. Each SAM 3 mask is matched
one-to-one to a GT mask (Hungarian on IoU) and a MATCHED PAIR SHARES A COLOUR,
so the same object reads the same in both panels. Unmatched GT objects (missed)
and unmatched SAM 3 masks (extra) are outlined in red.

GT defaults to mask_visib/ -- the VISIBLE pixels. GC6D's mask/ is AMODAL (it
includes occluded surface no camera sees), which would penalise SAM 3 for not
hallucinating hidden geometry. --gt_folder mask switches to amodal if wanted.
"""

import argparse
import glob
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from utils.part_common import detect_objects_sam3, load_sam3, release_cuda_memory


def load_gt(scene_dir, frame, folder, min_area):
    out = []
    for f in sorted(glob.glob(f"{scene_dir}/{folder}/{frame}_*.png")):
        m = np.array(Image.open(f).convert("L")) > 127
        if m.sum() >= min_area:
            out.append((os.path.basename(f), m))
    return out


def iou_matrix(a, b):
    M = np.zeros((len(a), len(b)))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            inter = (x & y).sum()
            if inter:
                M[i, j] = inter / (x | y).sum()
    return M


def draw(ax, rgb, masks, colours, alpha, red_idx, title, line=1.0):
    ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])
    ov = np.zeros((rgb.size[1], rgb.size[0], 4))
    for m, c in zip(masks, colours):
        cc = np.array(c, float); cc[3] = alpha
        ov[m] = cc
    ax.imshow(ov)
    for k, m in enumerate(masks):
        red = k in red_idx
        ax.contour(m.astype(np.uint8), levels=[0.5],
                   colors=["red" if red else "white"],
                   linewidths=2.4 if red else line)
    ax.set_title(title, fontsize=12)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--scenes", nargs="+", default=["000000", "000001", "000003"])
    ap.add_argument("--frame_id", default="000001")
    ap.add_argument("--prompt", default="item")
    ap.add_argument("--threshold", type=float, default=0.50)
    ap.add_argument("--max_area_frac", type=float, default=0.15)
    ap.add_argument("--gt_folder", default="mask_visib", choices=["mask_visib", "mask"])
    ap.add_argument("--min_area", type=int, default=2000)
    ap.add_argument("--match_iou", type=float, default=0.50)
    ap.add_argument("--gt_alpha", "--alpha", dest="gt_alpha", type=float, default=0.62,
                    help="ground-truth mask opacity")
    ap.add_argument("--pred_alpha", type=float, default=0.88,
                    help="SAM 3 mask opacity -- higher than GT so predictions stand out. "
                         "Opacity, not darker RGB, so matched pairs keep identical colours.")
    ap.add_argument("--output_dir", default="results/sam3_vs_gt")
    ap.add_argument("--no_binary", dest="binary", action="store_false", default=True,
                    help="skip writing binary foreground masks")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    models = load_sam3()
    palette = [plt.get_cmap("tab20")(i % 20) for i in range(40)]
    report, panels = [], []

    for sc in args.scenes:
        sd = os.path.join(args.data_root, sc)
        rgb = Image.open(f"{sd}/rgb/{args.frame_id}.png").convert("RGB")
        gt = load_gt(sd, args.frame_id, args.gt_folder, args.min_area)
        pr = detect_objects_sam3(rgb, prompt=args.prompt, threshold=args.threshold,
                                 max_area_frac=args.max_area_frac, models=models,
                                 min_area=args.min_area, verbose=False)
        G = [m for _, m in gt]; P = [m for _, m in pr]

        M = iou_matrix(G, P)
        r, c = linear_sum_assignment(-M) if M.size else ([], [])
        pairs = [(i, j, M[i, j]) for i, j in zip(r, c) if M[i, j] >= args.match_iou]
        mg = {i for i, _, _ in pairs}; mp = {j for _, j, _ in pairs}

        # matched pair -> same colour; unmatched get their own, outlined red
        gcol = [palette[i] for i in range(len(G))]
        pcol = [None] * len(P)
        for i, j, _ in pairs:
            pcol[j] = palette[i]
        spare = len(G)
        for j in range(len(P)):
            if pcol[j] is None:
                pcol[j] = palette[spare % 40]; spare += 1

        missed = sorted(set(range(len(G))) - mg)
        extra = sorted(set(range(len(P))) - mp)
        mean_iou = float(np.mean([v for _, _, v in pairs])) if pairs else 0.0
        prec = len(pairs) / max(len(P), 1); rec = len(pairs) / max(len(G), 1)
        rec_d = dict(scene=sc, gt=len(G), sam3=len(P), matched=len(pairs),
                     missed=len(missed), extra=len(extra),
                     precision=prec, recall=rec, mean_matched_iou=mean_iou)
        report.append(rec_d)
        print(f"  {sc}: GT {len(G):2d} | SAM3 {len(P):2d} | matched {len(pairs):2d} "
              f"(IoU>={args.match_iou}) | missed {len(missed)} | extra {len(extra)} | "
              f"mean IoU {mean_iou:.3f}", flush=True)
        panels.append((sc, rgb, G, gcol, missed, P, pcol, extra, rec_d))

        fig, ax = plt.subplots(1, 3, figsize=(27, 6.4))
        ax[0].imshow(rgb); ax[0].set_xticks([]); ax[0].set_yticks([])
        ax[0].set_title(f"scene {sc} · frame {args.frame_id} · RGB", fontsize=12)
        draw(ax[1], rgb, G, gcol, args.gt_alpha, set(missed),
             f"ground truth ({args.gt_folder}) · {len(G)} objects · red = missed by SAM 3")
        draw(ax[2], rgb, P, pcol, args.pred_alpha, set(extra),
             f"SAM 3 '{args.prompt}' · {len(P)} masks · red = no GT match", line=1.6)
        fig.suptitle(f"matched {len(pairs)}/{len(G)} · precision {prec:.2f} · recall {rec:.2f} "
                     f"· mean matched IoU {mean_iou:.3f}   (same colour = same object)",
                     fontsize=13)
        plt.tight_layout()
        p = os.path.join(args.output_dir, f"{sc}_{args.frame_id}_sam3_vs_gt.png")
        plt.savefig(p, dpi=90, bbox_inches="tight"); plt.close(fig)

        if args.binary:
            H, W = rgb.size[1], rgb.size[0]
            fg_p = np.any(P, 0) if P else np.zeros((H, W), bool)
            fg_g = np.any(G, 0) if G else np.zeros((H, W), bool)
            bdir = os.path.join(args.output_dir, "binary")
            os.makedirs(bdir, exist_ok=True)
            # single-channel 0/255 at full resolution -> usable as a mask directly
            Image.fromarray((fg_p * 255).astype(np.uint8), mode="L").save(
                os.path.join(bdir, f"{sc}_{args.frame_id}_sam3_fg.png"))
            Image.fromarray((fg_g * 255).astype(np.uint8), mode="L").save(
                os.path.join(bdir, f"{sc}_{args.frame_id}_gt_fg.png"))

            tp = (fg_p & fg_g).sum(); fp = (fg_p & ~fg_g).sum(); fn = (~fg_p & fg_g).sum()
            fg_iou = tp / max(tp + fp + fn, 1)
            rec_d.update(fg_iou=float(fg_iou), fg_precision=float(tp / max(tp + fp, 1)),
                         fg_recall=float(tp / max(tp + fn, 1)),
                         fg_pixels_sam3=int(fg_p.sum()), fg_pixels_gt=int(fg_g.sum()))

            diff = np.zeros((H, W, 3), np.uint8)
            diff[fg_p & fg_g] = (255, 255, 255)   # both
            diff[fg_p & ~fg_g] = (230, 40, 40)    # SAM 3 only (false positive)
            diff[~fg_p & fg_g] = (40, 170, 255)   # GT only (missed)
            Image.fromarray(diff).save(os.path.join(bdir, f"{sc}_{args.frame_id}_fg_diff.png"))

            fig, ax = plt.subplots(1, 3, figsize=(27, 6.4))
            for a, im, t in [(ax[0], fg_g, f"GT foreground ({args.gt_folder})"),
                             (ax[1], fg_p, f"SAM 3 '{args.prompt}' foreground"),
                             (ax[2], diff, "difference")]:
                a.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1)
                a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=12)
            fig.suptitle(f"scene {sc} · foreground IoU {fg_iou:.3f} · "
                         f"white = both · red = SAM 3 only · blue = GT only (missed)",
                         fontsize=13)
            plt.tight_layout()
            plt.savefig(os.path.join(bdir, f"{sc}_{args.frame_id}_fg_compare.png"),
                        dpi=90, bbox_inches="tight")
            plt.close(fig)
            print(f"         foreground IoU {fg_iou:.3f} | precision "
                  f"{rec_d['fg_precision']:.3f} | recall {rec_d['fg_recall']:.3f}", flush=True)

    models = None
    release_cuda_memory()

    # combined grid: one row per scene
    fig, axes = plt.subplots(len(panels), 2, figsize=(20, 6.2 * len(panels)))
    axes = np.atleast_2d(axes)
    for row, (sc, rgb, G, gcol, missed, P, pcol, extra, rd) in enumerate(panels):
        draw(axes[row, 0], rgb, G, gcol, args.gt_alpha, set(missed),
             f"{sc} · GT · {len(G)} objects")
        draw(axes[row, 1], rgb, P, pcol, args.pred_alpha, set(extra),
             f"{sc} · SAM 3 '{args.prompt}' · {rd['matched']}/{len(G)} matched, "
             f"mIoU {rd['mean_matched_iou']:.3f}", line=1.6)
    fig.suptitle("SAM 3 vs ground truth — same colour = same object · red outline = missed (GT) / extra (SAM 3)",
                 fontsize=14)
    plt.tight_layout()
    p = os.path.join(args.output_dir, f"all_scenes_{args.frame_id}_sam3_vs_gt.png")
    plt.savefig(p, dpi=85, bbox_inches="tight")
    json.dump(report, open(os.path.join(args.output_dir, "sam3_vs_gt.json"), "w"), indent=1)
    print(f"\n  wrote {args.output_dir}/<scene>_{args.frame_id}_sam3_vs_gt.png  x{len(panels)}")
    print(f"  wrote {p}")


if __name__ == "__main__":
    main()
