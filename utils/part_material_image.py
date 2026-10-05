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
from PIL import Image
from matplotlib.patches import Patch

from utils.part_common import (DEFAULT_CONCEPTS, classify_parts, describe_parts_vlm,
                               detect_objects_sam3, extract_part_masks,
                               load_frame_objects, load_sam3,
                               release_cuda_memory)


REST_MIN_PX = 500   # rest regions smaller than this are not worth a classifier call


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
    ap.add_argument("--part_alpha", type=float, default=0.60,
                    help="part mask opacity (drawn on top of the object tint)")
    ap.add_argument("--label_objects", action="store_true",
                    help="number each object mask")
    ap.add_argument("--no_show_objects", dest="show_objects", action="store_false")
    ap.add_argument("--part_source", choices=["fixed", "vlm"], default="fixed",
                    help="fixed = --concepts for every object; vlm = Qwen3-VL names each "
                         "object's own parts, which are then sent to SAM 3")
    ap.add_argument("--part_crop", choices=["mask", "bbox"], default="mask",
                    help="mask = object crop with background greyed out (SAM 3 and the VLM "
                         "see only the target); bbox = plain padded box (neighbours visible)")
    ap.add_argument("--max_vlm_parts", type=int, default=5)
    ap.add_argument("--image", default=None,
                    help="run on any RGB photo instead of a GC6D frame (needs "
                         "--object_source sam3; there are no GT masks). Ignores --scene/--frame_id")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None,
                    help="--image only: crop to this pixel box first (e.g. the tray), so the "
                         "table and room are not segmented and the objects fill the frame")
    ap.add_argument("--upscale", type=float, default=1.0,
                    help="--image only: resize the (cropped) image by this factor, so small "
                         "objects clear SAM 3's minimum area and part crops are not tiny")
    ap.add_argument("--fill_rest", action="store_true",
                    help="also classify each object's area outside its parts, so every "
                         "object pixel gets a material; adds <stem>_full.png")
    ap.add_argument("--save_masks", action="store_true",
                    help="write <stem>_masks.npz (object + part masks, labels, colours) for "
                         "part_material_pointcloud.py --masks")
    ap.add_argument("--output_dir", default="results/partmaterial")
    args = ap.parse_args()

    cfg = tomli.load(open(args.config, "rb"))
    os.makedirs(args.output_dir, exist_ok=True)
    scene_dir = os.path.join(args.data_root, args.scene)
    if args.image:
        if args.object_source != "sam3":
            raise SystemExit("--image has no ground-truth masks: add --object_source sam3")
        tag = os.path.splitext(os.path.basename(args.image))[0]
        header = f"{os.path.basename(args.image)}"
    else:
        tag = f"{args.scene}_{args.frame_id}"
        header = (f"scene {args.scene} frame {args.frame_id} "
                  f"(cam slot {int(args.frame_id) % 4})")

    if args.image:
        rgb = Image.open(args.image).convert("RGB")
        if args.roi:
            rgb = rgb.crop(tuple(args.roi))
            header += f", roi {tuple(args.roi)}"
        if args.upscale != 1.0:
            rgb = rgb.resize((round(rgb.size[0] * args.upscale),
                              round(rgb.size[1] * args.upscale)), Image.LANCZOS)
            header += f", x{args.upscale:g}"
        models = load_sam3()
        objs = detect_objects_sam3(rgb, prompt=args.object_prompt,
                                   threshold=args.object_threshold,
                                   max_area_frac=args.max_object_area_frac,
                                   models=models)
    elif args.object_source == "gt":
        rgb, objs = load_frame_objects(scene_dir, args.frame_id)
        models = None
    else:
        rgb, _ = load_frame_objects(scene_dir, args.frame_id, min_area=10**9)  # rgb only
        models = load_sam3()
        objs = detect_objects_sam3(rgb, prompt=args.object_prompt,
                                   threshold=args.object_threshold,
                                   max_area_frac=args.max_object_area_frac,
                                   models=models)
    print(f"{header}: {rgb.size[0]}x{rgb.size[1]}, {len(objs)} objects")

    vocab = None
    if args.level == "part":
        if args.part_source == "vlm":
            # Qwen3-VL (~17.5 GB) and SAM 3 do not co-fit on 24 GB: drop SAM 3
            # first, let the VLM name the parts, then reload SAM 3 to segment them.
            models = None
            release_cuda_memory()
            vocab = describe_parts_vlm(rgb, objs, max_parts=args.max_vlm_parts,
                                       crop_mode=args.part_crop)
            models = load_sam3()
            per_obj = {n: v["parts"] for n, v in vocab.items()}
        else:
            per_obj = None
        parts = extract_part_masks(rgb, objs, concepts=args.concepts,
                                   score_threshold=args.score_threshold,
                                   max_parts_per_object=args.max_parts, models=models,
                                   concepts_per_object=per_obj, crop_mode=args.part_crop)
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

    # Rest regions: the part of each object that no part mask covers. Classified
    # like a part so every object pixel carries a material -- otherwise objects
    # with no parts (and the bodies around labels/caps) stay uncoloured.
    rests, tiny = [], {}
    if args.fill_rest and args.level == "part":
        for name, om in objs:
            covered = np.zeros_like(om)
            for p in parts:
                if p["name"] == name:
                    covered |= p["mask"]
            rest = om & ~covered
            if rest.sum() >= REST_MIN_PX:
                rests.append(dict(name=name, concept="rest", score=1.0,
                                  frac=float(rest.sum() / om.sum()), mask=rest, rest=True))
            elif rest.any():
                tiny[name] = rest      # too few pixels to classify; inherits below
        print(f"[rest] {len(rests)} rest regions to classify, {len(tiny)} too small "
              f"(inherit their object's largest part)", flush=True)

    entries, _ = classify_parts(rgb, parts + rests, dict(
        vision_dim=cfg["model"]["vision_dim"], language_dim=cfg["model"]["language_dim"],
        num_classes=cfg["model"]["num_classes"],
        checkpoint=args.ckpt or cfg["inference"]["checkpoint_path"],
        classes_json=args.classes))
    parts, rests = entries[:len(parts)], entries[len(parts):]
    for name, rest in tiny.items():
        big = max((p for p in parts if p["name"] == name), key=lambda d: d["mask"].sum())
        rests.append(dict(name=name, concept="rest", score=1.0, frac=0.0, mask=rest,
                          rest=True, material=big["material"],
                          material_idx=big["material_idx"], confidence=big["confidence"],
                          inherited_from=big["concept"]))

    # One colour map over parts AND rests, shared by both figures and the .npz,
    # so the point cloud built from it uses exactly the same colours.
    mats = sorted({p["material"] for p in parts + rests})
    cmap = {m: plt.get_cmap("tab10")(i % 10) for i, m in enumerate(mats)}
    src = ("GT masks" if args.object_source == "gt"
           else f"SAM 3 '{args.object_prompt}'")
    psrc = ("Qwen3-VL-named parts" if args.part_source == "vlm"
            else f"fixed vocabulary ({len(args.concepts)})")
    stem = os.path.join(args.output_dir, f"{tag}_part_material")

    def draw(png, with_rest):
        fig, ax = plt.subplots(figsize=(19, 11))
        ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])

        # Objects first, as context. Without this the figure shows only the part
        # slivers and gives no evidence the object stage ran at all.
        if args.show_objects and not with_rest:
            obj_ov = np.zeros((rgb.size[1], rgb.size[0], 4))
            for i, (name, m) in enumerate(objs):
                # tab20 alternates a saturated and a pale tone per hue; the odd
                # entries are the pale ones, which read as a tint rather than paint.
                c = np.array(plt.get_cmap("tab20")((i * 2 + 1) % 20))
                c[3] = args.object_alpha
                obj_ov[m] = c
            ax.imshow(obj_ov)

        overlay = np.zeros((rgb.size[1], rgb.size[0], 4))
        if with_rest:   # rest slightly lighter than parts, so parts still stand out
            for p in rests:
                c = np.array(cmap[p["material"]]); c[3] = 0.75 * args.part_alpha
                overlay[p["mask"]] = c
        for p in sorted(parts, key=lambda d: -d["mask"].sum()):
            c = np.array(cmap[p["material"]]); c[3] = args.part_alpha
            overlay[p["mask"]] = c
        ax.imshow(overlay)
        if with_rest:
            for p in parts:
                ax.contour(p["mask"].astype(np.uint8), levels=[0.5],
                           colors=["black"], linewidths=0.8)

        for i, (name, m) in enumerate(objs):
            ax.contour(m.astype(np.uint8), levels=[0.5], colors=["white"], linewidths=1.3)
            if args.label_objects:
                ys, xs = np.where(m)
                lab = str(i)
                if vocab and vocab.get(name, {}).get("object"):
                    lab = f"{i}: {vocab[name]['object']}"
                if with_rest:
                    r = next((q for q in rests if q["name"] == name), None)
                    if r is not None:
                        lab += f"\nrest: {r['material']} {r['confidence']:.2f}"
                ax.text(xs.mean(), ys.mean(), lab, fontsize=8, fontweight="bold",
                        ha="center", va="center", color="black",
                        bbox=dict(fc="white", alpha=0.6, pad=0.8, ec="none"))
        for p in parts:
            ys, xs = np.where(p["mask"])
            ax.text(xs.mean(), ys.mean(), f"{p['concept']}\n{p['material']} {p['confidence']:.2f}",
                    fontsize=7, ha="center", va="center", color="black",
                    bbox=dict(fc="white", alpha=0.75, pad=1.0, ec="none"))
        used = sorted({p["material"] for p in parts + (rests if with_rest else [])})
        ax.legend(handles=[Patch(facecolor=cmap[m], label=m) for m in used],
                  loc="upper right", fontsize=11)
        what = ("every object pixel coloured by material: parts solid with black outline, "
                "rest of each object lighter" if with_rest else
                f"objects: {len(objs)} from {src} (faint fill + white outline)")
        ax.set_title(f"Part-level material — {header}\n"
                     f"{what}   |   parts: {len(parts)} on {len({p['name'] for p in parts})} "
                     f"objects ({psrc}, {args.part_crop} crops)", fontsize=12)
        plt.tight_layout()
        plt.savefig(png, dpi=110, bbox_inches="tight")
        plt.close(fig)
        return png

    written = [draw(stem + ".png", with_rest=False)]
    if rests:
        written.append(draw(stem + "_full.png", with_rest=True))

    js = stem + ".json"
    json.dump([{k: v for k, v in p.items() if k != "mask"} for p in parts + rests],
              open(js, "w"), indent=1, default=float)
    written.append(js)
    if args.save_masks:
        # Everything part_material_pointcloud.py --masks needs to back-project
        # these exact masks with these exact labels, without re-running any model.
        ent = parts + rests
        npz = stem + "_masks.npz"
        np.savez_compressed(
            npz,
            object_masks=np.stack([m for _, m in objs]),
            part_masks=np.stack([p["mask"] for p in ent]),
            meta=json.dumps(dict(
                scene=None if args.image else args.scene,
                frame_id=None if args.image else args.frame_id, image=args.image,
                roi=args.roi, upscale=args.upscale,
                objects=[n for n, _ in objs],
                object_labels=[(vocab or {}).get(n, {}).get("object", "") for n, _ in objs],
                parts=[{k: v for k, v in p.items() if k != "mask"} for p in ent],
                colors={m: [int(round(c * 255)) for c in cmap[m][:3]] for m in mats}),
                default=float))
        written.append(npz)
    if vocab is not None:
        vj = os.path.join(args.output_dir, f"{tag}_part_vocab.json")
        json.dump(vocab, open(vj, "w"), indent=1)
        written.append(vj)
    print("\n" + "\n".join(f"wrote {w}" for w in written))

if __name__ == "__main__":
    main()
