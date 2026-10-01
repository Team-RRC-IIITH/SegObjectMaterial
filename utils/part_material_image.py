"""
2D part-level material segmentation for one GraspClutter6D frame.

SAM 3 proposes part masks inside each GT object mask; the material classifier
labels each part. Output is an annotated PNG plus a JSON of every part.

    pixi run python utils/part_material_image.py --scene 000000

Frame 000001 is camera slot 1 (GC6D interleaves 4 cameras by frame_id % 4),
which is the slot the rest of this repo standardises on.
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tomli
from matplotlib.patches import Patch

from utils.part_common import (DEFAULT_CONCEPTS, classify_parts,
                               detect_objects_sam3, extract_part_masks,
                               load_frame_objects, load_sam3,
                               release_cuda_memory)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--scene", default="000000")
    ap.add_argument("--frame_id", default="000001", help="camera slot = frame_id %% 4")
    ap.add_argument("--config", default="config/fmd_config_latest_models.toml")
    ap.add_argument("--classes", default="config/FMD_material_classes.json")
    ap.add_argument("--ckpt", default=None, help="defaults to the config's checkpoint_path")
    ap.add_argument("--concepts", nargs="+", default=DEFAULT_CONCEPTS)
    ap.add_argument("--score_threshold", type=float, default=0.50)
    ap.add_argument("--max_parts", type=int, default=5, help="per object")
    ap.add_argument("--object_source", choices=["gt", "sam3"], default="gt",
                    help="gt = GraspClutter6D ground-truth masks; "
                         "sam3 = detect objects with SAM 3 (works without annotations)")
    ap.add_argument("--object_prompt", default="item",
                    help="SAM 3 concept for objects. Use a concrete singular noun: "
                         "'objects' scores 0.490 and returns nothing at threshold 0.5")
    ap.add_argument("--object_threshold", type=float, default=0.50)
    ap.add_argument("--max_object_area_frac", type=float, default=0.15,
                    help="drop masks bigger than this fraction of the frame (the bin)")
    ap.add_argument("--level", choices=["part", "object"], default="part",
                    help="part = SAM 3 parts inside each object; "
                         "object = classify whole objects, no part stage")
    ap.add_argument("--show_objects", dest="show_objects", action="store_true", default=True,
                    help="tint each object mask in its own light colour (default on)")
    ap.add_argument("--object_alpha", type=float, default=0.40,
                    help="object tint opacity; light enough to read the object through it")
    ap.add_argument("--label_objects", action="store_true",
                    help="number each object mask")
    ap.add_argument("--no_show_objects", dest="show_objects", action="store_false")
    ap.add_argument("--output_dir", default="results/partmaterial")
    args = ap.parse_args()

    cfg = tomli.load(open(args.config, "rb"))
    os.makedirs(args.output_dir, exist_ok=True)
    scene_dir = os.path.join(args.data_root, args.scene)

    if args.object_source == "gt":
        rgb, objs = load_frame_objects(scene_dir, args.frame_id)
        models = None
    else:
        rgb, _ = load_frame_objects(scene_dir, args.frame_id, min_area=10**9)  # rgb only
        models = load_sam3()
        objs = detect_objects_sam3(rgb, prompt=args.object_prompt,
                                   threshold=args.object_threshold,
                                   max_area_frac=args.max_object_area_frac,
                                   models=models)
    print(f"scene {args.scene} frame {args.frame_id}: {rgb.size[0]}x{rgb.size[1]}, "
          f"{len(objs)} GT objects")

    if args.level == "part":
        parts = extract_part_masks(rgb, objs, concepts=args.concepts,
                                   score_threshold=args.score_threshold,
                                   max_parts_per_object=args.max_parts, models=models)
        if not parts:
            raise SystemExit("No part masks survived filtering -- try --score_threshold 0.3")
    else:
        # whole objects, no part decomposition
        parts = [dict(name=n, concept="object", score=1.0, frac=1.0, mask=m)
                 for n, m in objs]
        print(f"[objects] classifying {len(parts)} whole objects (--level object)")

    # Release SAM 3 before the ~18 GB material stack loads. Dropping the tuple
    # is the point: free_model alone cannot reclaim it while `models` holds it.
    if models is not None:
        models = None          # the tuple is the last reference -- drop it
        release_cuda_memory()
        print("[parts] SAM 3 released", flush=True)

    parts, _ = classify_parts(rgb, parts, dict(
        vision_dim=cfg["model"]["vision_dim"], language_dim=cfg["model"]["language_dim"],
        num_classes=cfg["model"]["num_classes"],
        checkpoint=args.ckpt or cfg["inference"]["checkpoint_path"],
        classes_json=args.classes))

    mats = sorted({p["material"] for p in parts})
    cmap = {m: plt.get_cmap("tab10")(i % 10) for i, m in enumerate(mats)}

    fig, ax = plt.subplots(figsize=(19, 11))
    ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])

    # Objects first, as context. Without this the figure shows only the part
    # slivers and gives no evidence the object stage ran at all.
    if args.show_objects:
        obj_ov = np.zeros((rgb.size[1], rgb.size[0], 4))
        for i, (name, m) in enumerate(objs):
            # tab20 alternates a saturated and a pale tone per hue; the odd
            # entries are the pale ones, which read as a tint rather than paint.
            c = np.array(plt.get_cmap("tab20")((i * 2 + 1) % 20))
            c[3] = args.object_alpha
            obj_ov[m] = c
            ax.contour(m.astype(np.uint8), levels=[0.5],
                       colors=["white"], linewidths=1.3)
            if args.label_objects:
                ys, xs = np.where(m)
                ax.text(xs.mean(), ys.mean(), str(i), fontsize=9, fontweight="bold",
                        ha="center", va="center", color="black",
                        bbox=dict(fc="white", alpha=0.6, pad=0.8, ec="none"))
        ax.imshow(obj_ov)

    overlay = np.zeros((rgb.size[1], rgb.size[0], 4))
    for p in sorted(parts, key=lambda d: -d["mask"].sum()):
        c = np.array(cmap[p["material"]]); c[3] = 0.60
        overlay[p["mask"]] = c
    ax.imshow(overlay)
    for p in parts:
        ys, xs = np.where(p["mask"])
        ax.text(xs.mean(), ys.mean(), f"{p['concept']}\n{p['material']} {p['confidence']:.2f}",
                fontsize=7, ha="center", va="center", color="black",
                bbox=dict(fc="white", alpha=0.75, pad=1.0, ec="none"))
    ax.legend(handles=[Patch(facecolor=cmap[m], label=m) for m in mats],
              loc="upper right", fontsize=11)
    src = ("GT masks" if args.object_source == "gt"
           else f"SAM 3 '{args.object_prompt}'")
    ax.set_title(f"Part-level material — scene {args.scene} frame {args.frame_id} "
                 f"(cam slot {int(args.frame_id) % 4})\n"
                 f"objects: {len(objs)} from {src} (faint fill + white outline)   |   "
                 f"parts: {len(parts)} on {len({p['name'] for p in parts})} objects "
                 f"(solid, coloured by material)", fontsize=13)
    plt.tight_layout()
    png = os.path.join(args.output_dir, f"{args.scene}_{args.frame_id}_part_material.png")
    plt.savefig(png, dpi=110, bbox_inches="tight")

    js = os.path.join(args.output_dir, f"{args.scene}_{args.frame_id}_part_material.json")
    json.dump([{k: v for k, v in p.items() if k != "mask"} for p in parts],
              open(js, "w"), indent=1, default=float)
    print(f"\nwrote {png}\nwrote {js}")


if __name__ == "__main__":
    main()
