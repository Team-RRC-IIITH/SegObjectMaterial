"""
Export a part+material result to COCO 1.0 for correction in CVAT.

Reads the <stem>_masks.npz written by `part_material_image.py --save_masks`
and writes, into --out_dir:

    images/<file_name>         the exact RGB the masks were computed on
    annotations/instances_default.json
                               COCO 1.0 -- CVAT's "Upload annotations" -> COCO 1.0
    cvat_labels.json           paste into CVAT's label constructor ("Raw") BEFORE
                               uploading, so the attributes exist on every label
    export_manifest.json       uid -> original prediction, for import_annotations.py
    <stem>_cvat.zip            images/ + annotations/ + cvat_labels.json: the file to upload
                               (CVAT's COCO 1.0 import takes this zip, not the folder)

Design:
  * category = MATERIAL. Changing a material is the most common fix, and in CVAT a
    label change is one click.
  * one annotation per OBJECT (full mask, material = its "rest" material) and one
    per PART. Rest regions are NOT exported: they are object minus parts, have
    holes, and are recomputed on import -- so they cannot drift out of sync.
  * every annotation carries a `uid` text attribute ("o3", "p3_1"). CVAT renumbers
    annotation ids on export; the uid is what lets the corrected file be matched
    back to the prediction.
  * polygons where they reproduce the mask -- on average within --poly_max_px of the
    true boundary (a pure-IoU test wrongly rejects small parts, where the
    half-pixel a pixel-centre contour always loses is a big share); otherwise RLE
    (iscrowd=1), which CVAT imports as an editable brush mask. Masks with holes --
    a tape roll, a mug seen from above -- always need RLE.

    pixi run python utils/export_annotations.py \\
        --masks results/partmaterial_vlm_3d/000000_000001_part_material_masks.npz \\
        --out_dir results/cvat/000000_000001
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

ATTRS = [
    dict(name="uid", mutable=False, input_type="text", default_value="", values=[""]),
    dict(name="kind", mutable=False, input_type="select", default_value="object",
         values=["object", "part"]),
    dict(name="object_id", mutable=False, input_type="number", default_value="0",
         values=["0", "999", "1"]),
    dict(name="object_name", mutable=False, input_type="text", default_value="", values=[""]),
    dict(name="part_name", mutable=False, input_type="text", default_value="", values=[""]),
    dict(name="confidence_pct", mutable=False, input_type="number", default_value="0",
         values=["0", "100", "1"]),
    dict(name="reviewed", mutable=False, input_type="checkbox", default_value="false",
         values=["false"]),
]


def source_rgb(meta, data_root):
    """Rebuild the exact image the masks live on (crop + upscale included)."""
    if meta.get("image"):
        rgb = Image.open(meta["image"]).convert("RGB")
        if meta.get("roi"):
            rgb = rgb.crop(tuple(meta["roi"]))
        if meta.get("upscale", 1.0) != 1.0:
            s = meta["upscale"]
            rgb = rgb.resize((round(rgb.size[0] * s), round(rgb.size[1] * s)), Image.LANCZOS)
        name = os.path.splitext(os.path.basename(meta["image"]))[0]
        return rgb, f"{name}.png"
    path = os.path.join(data_root, meta["scene"], "rgb", f"{meta['frame_id']}.png")
    return Image.open(path).convert("RGB"), f"{meta['scene']}_{meta['frame_id']}.png"


def encode(mask, poly_max_px, min_piece_px=20):
    """COCO segmentation for one mask: polygons if faithful, else uncompressed RLE."""
    m8 = mask.astype(np.uint8)
    cnts, hier = cv2.findContours(m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    # Real holes (tape roll, mug opening) force RLE; SAM's pinholes do not --
    # polygons drop them, and the IoU gate below catches it if that matters.
    min_hole = max(100.0, 0.01 * mask.sum())
    has_hole = hier is not None and any(
        h[3] >= 0 and cv2.contourArea(c) >= min_hole for c, h in zip(cnts, hier[0]))
    # Trace on a 2x grid so vertices sit on pixel CORNERS. A contour through
    # boundary pixel centres rasterises half a pixel inside the mask: measured
    # -1.9% area and IoU 0.976 on scene 000000 objects, vs -0.45% / 0.996 here.
    big = cv2.resize(m8, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    outer, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in outer:
        if cv2.contourArea(c) < 4 * min_piece_px:
            continue
        c = ((c.reshape(-1, 2) + 0.5) / 2.0).astype(np.float32).reshape(-1, 1, 2)
        c = cv2.approxPolyDP(c, 0.5, True).reshape(-1, 2)
        if len(c) >= 3:
            polys.append(c.astype(float).ravel().tolist())
    if polys and not has_hole:
        h, w = mask.shape
        back = mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(polys, h, w))) > 0
        iou = (back & mask).sum() / max((back | mask).sum(), 1)
        perimeter = sum(cv2.arcLength(c, True) for c in cnts)
        if (back ^ mask).sum() <= poly_max_px * perimeter:
            return polys, 0, float(iou)
    # uncompressed RLE: column-major run lengths starting with a zero-run
    flat = mask.flatten(order="F").astype(np.uint8)
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate([[0], edges, [flat.size]])).tolist()
    if flat[0]:
        counts = [0] + counts
    return dict(counts=[int(c) for c in counts], size=list(mask.shape)), 1, 1.0


def bbox_of(mask):
    ys, xs = np.where(mask)
    return [float(xs.min()), float(ys.min()),
            float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True, help="<stem>_masks.npz from --save_masks")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--classes", default="config/FMD_material_classes.json",
                    help="material vocabulary = the CVAT label set")
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--poly_max_px", type=float, default=1.0,
                    help="use polygons only if mismatched pixels <= this x boundary length, "
                         "i.e. the outline is off by at most ~this many px on average")
    args = ap.parse_args()

    z = np.load(args.masks)
    meta = json.loads(str(z["meta"]))
    names = json.load(open(args.classes))["names"]
    cat_id = {n: i + 1 for i, n in enumerate(names)}

    rgb, file_name = source_rgb(meta, args.data_root)
    W, H = rgb.size
    if z["object_masks"].shape[1:] != (H, W):
        raise SystemExit(f"image is {W}x{H} but masks are {z['object_masks'].shape[1:]}")
    os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "annotations"), exist_ok=True)
    rgb.save(os.path.join(args.out_dir, "images", file_name))

    obj_idx = {n: i for i, n in enumerate(meta["objects"])}
    labels = meta.get("object_labels") or [""] * len(obj_idx)
    rest = {p["name"]: p for p in meta["parts"] if p.get("rest")}
    anns, manifest, n_rle, ious = [], {}, 0, []

    # Smoothed masks (utils/smooth_masks.py) carry their fitted B-spline curves. Export
    # those directly as sub-pixel polygons: re-tracing the rasterised mask would hand
    # CVAT a pixel staircase again and undo the smoothing.
    curves = meta.get("polygons")
    n_curve = 0

    def add(uid, mask, material, conf, kind, oi, part_name, curve=None):
        nonlocal n_rle, n_curve
        if curve and not any(c["hole"] for c in curve):
            seg = [np.asarray(c["points"], float).ravel().tolist() for c in curve if len(c["points"]) >= 3]
            back = mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(seg, H, W))) > 0
            seg, crowd, iou = seg, 0, float((back & mask).sum() / max((back | mask).sum(), 1))
            n_curve += 1
        else:
            seg, crowd, iou = encode(mask, args.poly_max_px)
        n_rle += crowd
        ious.append(iou)
        if material not in cat_id:
            raise SystemExit(f"material {material!r} not in {args.classes}")
        anns.append(dict(
            id=len(anns) + 1, image_id=1, category_id=cat_id[material],
            segmentation=seg, iscrowd=crowd, area=float(mask.sum()), bbox=bbox_of(mask),
            attributes=dict(uid=uid, kind=kind, object_id=oi, object_name=labels[oi],
                            part_name=part_name, confidence_pct=int(round(100 * conf)),
                            reviewed=False, occluded=False)))
        manifest[uid] = dict(kind=kind, object=meta["objects"][oi], object_id=oi,
                             object_name=labels[oi], part_name=part_name,
                             material=material, confidence=conf)

    for oi, (name, om) in enumerate(zip(meta["objects"], z["object_masks"])):
        r = rest.get(name)
        if r is None:
            raise SystemExit(f"{name} has no rest region -- rerun the 2D script with --fill_rest")
        add(f"o{oi}", om, r["material"], r["confidence"], "object", oi, "",
            curve=curves["objects"][oi] if curves else None)
    k = {}
    for ri, (p, pm) in enumerate(zip(meta["parts"], z["part_masks"])):
        if p.get("rest"):
            continue
        oi = obj_idx[p["name"]]
        k[oi] = k.get(oi, 0) + 1
        add(f"p{oi}_{k[oi]}", pm, p["material"], p["confidence"], "part", oi, p["concept"],
            curve=curves["parts"][ri] if curves else None)

    coco = dict(
        # info keeps exactly the keys of the exports already imported into CVAT
        info=dict(description="SegObjectMaterial part+material predictions "
                              f"(parts: {meta.get('part_source', 'unknown')})",
                  source=os.path.abspath(args.masks)),
        licenses=[],
        categories=[dict(id=cat_id[n], name=n, supercategory="") for n in names],
        images=[dict(id=1, file_name=file_name, width=W, height=H)],
        annotations=anns)
    out = os.path.join(args.out_dir, "annotations", "instances_default.json")
    json.dump(coco, open(out, "w"))

    colors = meta.get("colors", {})
    cvat_labels = [dict(name=n, color="#%02x%02x%02x" % tuple(colors.get(n, [128, 128, 128])),
                        type="any", attributes=ATTRS) for n in names]
    json.dump(cvat_labels, open(os.path.join(args.out_dir, "cvat_labels.json"), "w"), indent=1)
    json.dump(dict(source=os.path.abspath(args.masks), file_name=file_name, size=[H, W],
                   classes=names, annotations=manifest),
              open(os.path.join(args.out_dir, "export_manifest.json"), "w"), indent=1)

    # The upload: same layout as the zips already imported successfully
    # (results/cvat/*_cvat.zip): images/, annotations/instances_default.json, cvat_labels.json.
    import zipfile
    zip_path = os.path.join(args.out_dir, f"{os.path.splitext(file_name)[0]}_cvat.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in (f"images/{file_name}", "annotations/instances_default.json", "cvat_labels.json"):
            zf.write(os.path.join(args.out_dir, rel), rel)

    n_obj = sum(a["attributes"]["kind"] == "object" for a in anns)
    if curves:
        print(f"  {n_curve} shapes exported from fitted B-spline curves (sub-pixel)")
    print(f"{file_name}: {n_obj} objects + {len(anns) - n_obj} parts "
          f"(parts from {meta.get('part_source', 'unknown')}) -> {out}\n"
          f"  {len(anns) - n_rle} polygons (min IoU {min(ious):.3f}), {n_rle} RLE masks "
          f"(real holes, or outline off by > {args.poly_max_px:g} px)\n"
          f"  CVAT: create task with labels from cvat_labels.json (Raw), upload images/{file_name}, "
          f"then Actions -> Upload annotations -> COCO 1.0 -> {os.path.basename(zip_path)}")


if __name__ == "__main__":
    main()
