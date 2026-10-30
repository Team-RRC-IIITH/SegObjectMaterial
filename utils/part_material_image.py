"""
2D part-level material segmentation for one GraspClutter6D frame.

SAM 3 proposes part masks inside each GT object mask; the material classifier
labels each part. Output is an annotated PNG plus a JSON of every part.

    pixi run python utils/part_material_image.py --scene 000000

--part_source partcatseg uses PartCATSeg instead of SAM 3 for the parts
(utils/part_partcatseg.py; it runs in part-catseg's own env as a subprocess).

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
from utils.part_partcatseg import (add_partcatseg_args, extract_part_masks_partcatseg,
                                   partcatseg_kwargs)


REST_MIN_PX = 500   # rest regions smaller than this are not worth a classifier call


def cam_slot_note(frame_id):
    """GC6D's numeric frame ids interleave 4 cameras by frame_id % 4. Other datasets
    laid out the same way (e.g. Samsung, utils/samsung_prepare.py) use ids like
    'cam1_000', which carry their camera in the name instead."""
    return f" (cam slot {int(frame_id) % 4})" if str(frame_id).isdigit() else ""


def interior_points(mask, step=10, keep=40):
    """
    Label anchors inside a mask, deepest first.

    The first is the pole of inaccessibility -- the pixel farthest from the mask's
    edge. Unlike the centroid it is always ON the mask: a mug's centroid falls
    between body and handle, and an object's centroid lands on top of its largest
    part's, which is how object and part labels ended up stacked on each other.
    The rest are other deep points, alternatives when the first is taken.
    """
    import cv2
    ys, xs = np.where(mask)
    y0, x0 = ys.min(), xs.min()
    sub = np.pad(mask[y0:ys.max() + 1, x0:xs.max() + 1], 1).astype(np.uint8)
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    best = np.unravel_index(dist.argmax(), dist.shape)
    gy, gx = np.mgrid[0:dist.shape[0]:step, 0:dist.shape[1]:step]
    d = dist[gy, gx]
    ok = d >= 0.35 * dist.max()
    pts = sorted(zip(-d[ok], gy[ok], gx[ok]))[:keep]
    return [(best[1] + x0 - 1, best[0] + y0 - 1)] + [(x + x0 - 1, y + y0 - 1) for _, y, x in pts]


def place_labels(ax, labels, W, H, fontsize=7.5, gap=3):
    """
    Draw labels so that no two overlap, each as close to its own region as possible.

    labels: dicts with text, mask, edge (box border colour). Small regions are
    placed first because they have the fewest spots to choose from; big regions
    can still find room somewhere inside themselves. Each label tries points inside
    its own mask first (no leader line needed), then rings of growing radius
    around it, where a leader line and dot point back at the region.
    Call after tight_layout: sizes are measured in the final data coordinates.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    (ax0, ay0), (ax1, ay1) = to_data.transform([[0, 0], [1, 1]])
    sx, sy = abs(ax1 - ax0), abs(ay1 - ay0)            # data px per display px

    taken = []                                          # [x0, y0, x1, y1] in data px
    if ax.get_legend():
        bb = ax.get_legend().get_window_extent(renderer)
        (lx0, ly0), (lx1, ly1) = to_data.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        taken.append([min(lx0, lx1), min(ly0, ly1), max(lx0, lx1), max(ly0, ly1)])

    def free(cx, cy, w, h):
        b = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
            return None
        if any(b[0] < t[2] + gap and t[0] < b[2] + gap and b[1] < t[3] + gap and t[1] < b[3] + gap
               for t in taken):
            return None
        return b

    for lab in sorted(labels, key=lambda l: l["mask"].sum()):
        t = ax.text(0, 0, lab["text"], fontsize=fontsize, ha="center", va="center",
                    color="black", zorder=6, linespacing=1.15,
                    bbox=dict(fc="white", alpha=0.85, pad=1.5, ec=lab["edge"], lw=1.2))
        ext = t.get_window_extent(renderer)
        pad = 2 * 1.5 * fig.dpi / 72 + 2                # bbox pad on both sides + border
        w, h = (ext.width + pad) * sx, (ext.height + pad) * sy

        pts = interior_points(lab["mask"])
        ax_, ay_ = pts[0]
        spot, leader = None, False
        for cx, cy in pts:
            spot = free(cx, cy, w, h)
            if spot:
                break
        if spot is None:
            leader = True
            for r in np.arange(0.6 * max(w, h), 0.35 * max(W, H), 0.25 * h + 6):
                for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                    spot = free(ax_ + r * np.cos(a), ay_ + r * np.sin(a), w, h)
                    if spot:
                        break
                if spot:
                    break
        if spot is None:                                # nowhere free: overlap rather than drop
            spot, leader = [ax_ - w / 2, ay_ - h / 2, ax_ + w / 2, ay_ + h / 2], False
        taken.append(spot)
        cx, cy = (spot[0] + spot[2]) / 2, (spot[1] + spot[3]) / 2
        t.set_position((cx, cy))
        if leader:
            ex, ey = np.clip(ax_, spot[0], spot[2]), np.clip(ay_, spot[1], spot[3])
            ax.plot([ax_, ex], [ay_, ey], color=lab["edge"], lw=1.0, zorder=5)
            ax.plot([ax_], [ay_], "o", ms=3.5, color=lab["edge"], mec="black", mew=0.5, zorder=5)


def draw_figure(png, with_rest, args, rgb, objs, parts, rests, vocab, cmap, header, src, psrc):
    """The part/material figure. with_rest=True colours every object pixel (_full.png)."""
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

    for name, m in objs:
        ax.contour(m.astype(np.uint8), levels=[0.5], colors=["white"], linewidths=1.3)

    used = sorted({p["material"] for p in parts + (rests if with_rest else [])})
    ax.legend(handles=[Patch(facecolor=cmap[m], label=m) for m in used],
              loc="upper right", fontsize=11)
    what = ("every object pixel coloured by material: parts solid with black outline, "
            "rest of each object lighter" if with_rest else
            f"objects: {len(objs)} from {src} (faint fill + white outline)")
    ax.set_title(f"Part-level material — {header}\n"
                 f"{what}   |   parts: {len(parts)} on {len({p['name'] for p in parts})} "
                 f"objects ({psrc})   |   label border = object", fontsize=12)
    plt.tight_layout()

    # One label per part; the object's own line ("3: mug", plus its rest
    # material in the full figure) rides on its LARGEST part's label rather
    # than getting a second box at nearly the same spot. The box border is the
    # object's colour (the saturated twin of its tint), tying parts to objects.
    labels = []
    for i, (name, m) in enumerate(objs):
        head = []
        if args.label_objects:
            obj = (vocab or {}).get(name, {}).get("object")
            head.append(f"{i}: {obj}" if obj else str(i))
            if with_rest:
                r = next((q for q in rests if q["name"] == name), None)
                if r is not None:
                    head.append(f"rest: {r['material']} {r['confidence']:.2f}")
        mine = sorted((p for p in parts if p["name"] == name), key=lambda d: -d["mask"].sum())
        edge = plt.get_cmap("tab20")((i * 2) % 20)
        for k, p in enumerate(mine):
            line = f"{p['concept']}: {p['material']} {p['confidence']:.2f}"
            labels.append(dict(text="\n".join((head if k == 0 else []) + [line]),
                               mask=p["mask"], edge=edge))
        if not mine and head and m.any():
            labels.append(dict(text="\n".join(head), mask=m, edge=edge))
    place_labels(ax, [l for l in labels if l["mask"].any()], rgb.size[0], rgb.size[1])
    plt.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return png


def redraw_from_masks(args):
    """
    --from_masks: redraw the figures from a saved _masks.npz -- raw, smoothed
    (utils/smooth_masks.py) or corrected in CVAT (import_annotations.py). No model
    runs, so two versions of the same frame can be compared with identical colours
    and the same label layout rules.
    """
    from utils.export_annotations import source_rgb
    z = np.load(args.from_masks)
    meta = json.loads(str(z["meta"]))
    rgb, _ = source_rgb(meta, args.data_root)
    objs = list(zip(meta["objects"], z["object_masks"]))
    ent = [dict(p, mask=m) for p, m in zip(meta["parts"], z["part_masks"])]
    parts = [p for p in ent if not p.get("rest")]
    rests = [p for p in ent if p.get("rest")]
    vocab = {n: dict(object=o) for n, o in zip(meta["objects"], meta.get("object_labels") or []) if o}
    cmap = {m: (r / 255, g / 255, b / 255, 1.0) for m, (r, g, b) in meta["colors"].items()}
    if meta.get("image"):
        header = os.path.basename(meta["image"])
    else:
        header = f"scene {meta['scene']} frame {meta['frame_id']}{cam_slot_note(meta['frame_id'])}"
    psrc = meta.get("part_source", "parts")
    if meta.get("smoothing"):
        psrc += ", boundaries smoothed (FastSmoothSAM)"
    os.makedirs(args.output_dir, exist_ok=True)
    stem = os.path.join(args.output_dir,
                        os.path.basename(args.from_masks).replace("_masks.npz", ""))
    ctx = dict(args=args, rgb=rgb, objs=objs, parts=parts, rests=rests, vocab=vocab,
               cmap=cmap, header=header, src="saved masks", psrc=psrc)
    written = [draw_figure(stem + ".png", with_rest=False, **ctx)]
    if rests:
        written.append(draw_figure(stem + "_full.png", with_rest=True, **ctx))
    json.dump([{k: v for k, v in p.items() if k != "mask"} for p in parts + rests],
              open(stem + ".json", "w"), indent=1, default=float)
    written.append(stem + ".json")
    print("\n".join(f"wrote {w}" for w in written))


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
    ap.add_argument("--gt_mask_dir", default="mask_visib", choices=["mask_visib", "mask"],
                    help="GT object masks: mask_visib = visible pixels (default); "
                         "mask = amodal, includes occluded pixels, so objects overlap")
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
    ap.add_argument("--part_source", choices=["fixed", "vlm", "partcatseg"], default="fixed",
                    help="fixed = --concepts for every object; vlm = Qwen3-VL names each "
                         "object's own parts, which are then sent to SAM 3; partcatseg = "
                         "PartCATSeg segments each object into its parts (no SAM 3 part stage)")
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
    ap.add_argument("--from_masks", default=None,
                    help="redraw the figures from this <stem>_masks.npz (e.g. a smoothed one) "
                         "into --output_dir; runs no model. Uses --data_root for the RGB")
    add_partcatseg_args(ap)
    args = ap.parse_args()
    if args.from_masks:
        return redraw_from_masks(args)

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
        header = f"scene {args.scene} frame {args.frame_id}{cam_slot_note(args.frame_id)}"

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
        rgb, objs = load_frame_objects(scene_dir, args.frame_id, mask_dir=args.gt_mask_dir)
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
    if args.level == "part" and args.part_source == "partcatseg":
        # PartCATSeg runs in its own process; drop SAM 3 first so the two never
        # hold the card at the same time.
        models = None
        release_cuda_memory()
        parts, vocab = extract_part_masks_partcatseg(
            rgb, objs, work_dir=args.partcatseg_dir or os.path.join(args.output_dir, "partcatseg", tag),
            max_parts_per_object=args.max_parts, **partcatseg_kwargs(args))
        if not parts:
            raise SystemExit("PartCATSeg kept no parts -- lower --partcatseg_min_score "
                             "or --partcatseg_min_part_frac")
    elif args.level == "part":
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
            if rest.sum() >= REST_MIN_PX or not any(p["name"] == name for p in parts):
                rests.append(dict(name=name, concept="rest", score=1.0,
                                  frac=float(rest.sum() / om.sum()), mask=rest, rest=True))
            else:
                # Too few pixels to classify -- or none: PartCATSeg tiles the whole
                # object with parts. Still emitted (inheriting below), because
                # export_annotations.py and grasp_antipodal.py take an object's
                # material from its rest entry and need one per object.
                tiny[name] = rest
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
    src = (f"GT {args.gt_mask_dir}/" if args.object_source == "gt"
           else f"SAM 3 '{args.object_prompt}'")
    psrc = {"vlm": f"Qwen3-VL-named parts, {args.part_crop} crops",
            "partcatseg": f"PartCATSeg {args.partcatseg_model}",
            "fixed": f"fixed vocabulary ({len(args.concepts)}), {args.part_crop} crops",
            }[args.part_source]
    stem = os.path.join(args.output_dir, f"{tag}_part_material")


    ctx = dict(args=args, rgb=rgb, objs=objs, parts=parts, rests=rests, vocab=vocab,
               cmap=cmap, header=header, src=src, psrc=psrc)
    written = [draw_figure(stem + ".png", with_rest=False, **ctx)]
    if rests:
        written.append(draw_figure(stem + "_full.png", with_rest=True, **ctx))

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
                part_source=args.part_source if args.level == "part" else "object",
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
