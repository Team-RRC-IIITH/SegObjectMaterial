"""
Import a CVAT-corrected COCO 1.0 file back into the pipeline.

Inverse of export_annotations.py. Takes the COCO 1.0 file CVAT exports after
correction, and writes:

    <out>_masks.npz       same schema as part_material_image.py --save_masks, so
                          part_material_pointcloud.py --masks back-projects the
                          CORRECTED labels
    <out>_review.json     what changed vs the prediction: per-annotation material /
                          name / mask edits, deletions, additions, and accuracy

Annotations are matched to the prediction by their `uid` attribute, never by
COCO id (CVAT renumbers ids on export). Things drawn fresh in CVAT have an empty
uid and are treated as additions:
  * a new object gets a new object id;
  * a new part is attached to the object it overlaps most.
Rest regions (object minus its parts) are recomputed here, with the object's
material -- they are never edited directly.

    pixi run python utils/import_annotations.py \\
        --coco ~/Downloads/annotations/instances_default.json \\
        --export_dir results/cvat/000000_000001 \\
        --out results/cvat/000000_000001/corrected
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
from pycocotools import mask as mask_utils


def decode(seg, h, w):
    if isinstance(seg, dict):                       # RLE, CVAT brush masks
        rle = mask_utils.frPyObjects(seg, h, w) if isinstance(seg["counts"], list) else seg
        return mask_utils.decode(rle) > 0
    if not seg:
        return np.zeros((h, w), bool)
    return mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(seg, h, w))) > 0


def original_masks(npz):
    """uid -> mask, rebuilt exactly as export_annotations.py numbered them."""
    z = np.load(npz)
    meta = json.loads(str(z["meta"]))
    out = {f"o{i}": m for i, m in enumerate(z["object_masks"])}
    obj_idx = {n: i for i, n in enumerate(meta["objects"])}
    k = {}
    for p, pm in zip(meta["parts"], z["part_masks"]):
        if p.get("rest"):
            continue
        oi = obj_idx[p["name"]]
        k[oi] = k.get(oi, 0) + 1
        out[f"p{oi}_{k[oi]}"] = pm
    return out, meta


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True, help="instances_default.json exported by CVAT")
    ap.add_argument("--export_dir", required=True, help="the export_annotations.py --out_dir")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.export_dir, "export_manifest.json")))
    H, W = man["size"]
    names = man["classes"]
    orig, ometa = original_masks(man["source"])
    # What the annotator was shown: the exported shapes. Edits are measured against
    # these, so polygon simplification is not mistaken for a correction.
    shown = {a["attributes"]["uid"]: decode(a["segmentation"], H, W) for a in json.load(
        open(os.path.join(args.export_dir, "annotations", "instances_default.json")))["annotations"]}
    coco = json.load(open(args.coco))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    unknown = sorted({n for n in cat.values() if n not in names})
    if unknown:
        raise SystemExit(f"labels {unknown} are not in the material vocabulary {names}")
    imgs = [im for im in coco["images"] if im["file_name"] == man["file_name"]]
    if not imgs:
        raise SystemExit(f"{man['file_name']} not in {args.coco}")
    img_id = imgs[0]["id"]

    objects, parts = {}, []          # object_id -> dict ; list of part dicts
    next_new = 1 + max((int(a["object_id"]) for a in man["annotations"].values()), default=-1)
    for a in coco["annotations"]:
        if a["image_id"] != img_id:
            continue
        at = a.get("attributes", {})
        uid = str(at.get("uid", "") or "")
        m = decode(a["segmentation"], H, W)
        if not m.any():
            continue
        rec = dict(uid=uid, mask=m, material=cat[a["category_id"]],
                   conf=float(at.get("confidence_pct", 0) or 0) / 100.0,
                   reviewed=str(at.get("reviewed", "false")).lower() == "true",
                   object_name=str(at.get("object_name", "") or ""),
                   part_name=str(at.get("part_name", "") or ""))
        kind = man["annotations"][uid]["kind"] if uid in man["annotations"] else at.get("kind", "object")
        if kind == "object":
            oid = man["annotations"][uid]["object_id"] if uid in man["annotations"] else next_new
            if uid not in man["annotations"]:
                next_new += 1
            if oid in objects:      # an object split into two shapes: union them
                objects[oid]["mask"] |= m
            else:
                objects[oid] = rec
        else:
            rec["object_id"] = (man["annotations"][uid]["object_id"]
                                if uid in man["annotations"] else None)
            parts.append(rec)

    if not objects:
        raise SystemExit("no object annotations found")
    for p in parts:                  # new parts: attach to the most-overlapping object
        if p["object_id"] not in objects:
            p["object_id"] = max(objects, key=lambda o: (objects[o]["mask"] & p["mask"]).sum())
            if not p["part_name"]:
                p["part_name"] = "part"

    # ---------- npz in part_material_image.py --save_masks schema ----------
    oids = sorted(objects)
    obj_name = {o: (man["annotations"].get(f"o{o}", {}).get("object") or f"new_{o}")
                for o in oids}
    entries, masks = [], []
    for p in parts:
        o = p["object_id"]
        entries.append(dict(name=obj_name[o], concept=p["part_name"], score=1.0,
                            frac=float(p["mask"].sum() / objects[o]["mask"].sum()),
                            material=p["material"], material_idx=names.index(p["material"]),
                            confidence=p["conf"], reviewed=p["reviewed"], uid=p["uid"]))
        masks.append(p["mask"])
    for o in oids:
        ob = objects[o]
        covered = np.zeros((H, W), bool)
        for p in parts:
            if p["object_id"] == o:
                covered |= p["mask"]
        rest = ob["mask"] & ~covered
        entries.append(dict(name=obj_name[o], concept="rest", score=1.0, rest=True,
                            frac=float(rest.sum() / ob["mask"].sum()),
                            material=ob["material"], material_idx=names.index(ob["material"]),
                            confidence=ob["conf"], reviewed=ob["reviewed"], uid=ob["uid"]))
        masks.append(rest)
    colors = dict(ometa.get("colors", {}))
    for n in {e["material"] for e in entries} - set(colors):
        colors[n] = [int(round(c * 255)) for c in plt.get_cmap("tab10")(names.index(n) % 10)[:3]]
    meta = {k: ometa.get(k) for k in ("scene", "frame_id", "image", "roi", "upscale")}
    meta.update(objects=[obj_name[o] for o in oids],
                object_labels=[objects[o]["object_name"] for o in oids],
                parts=entries, colors=colors, corrected_from=os.path.abspath(args.coco))
    npz = args.out + "_masks.npz"
    os.makedirs(os.path.dirname(os.path.abspath(npz)), exist_ok=True)
    np.savez_compressed(npz, object_masks=np.stack([objects[o]["mask"] for o in oids]),
                        part_masks=np.stack(masks), meta=json.dumps(meta, default=float))

    # ---------- review report ----------
    now = {o["uid"]: o for o in objects.values() if o["uid"]}
    now.update({p["uid"]: p for p in parts if p["uid"]})
    rows = []
    for uid, pred in man["annotations"].items():
        if uid not in now:
            rows.append(dict(uid=uid, kind=pred["kind"], status="deleted",
                             object_name=pred["object_name"], part_name=pred["part_name"],
                             material_pred=pred["material"]))
            continue
        c = now[uid]
        rows.append(dict(
            uid=uid, kind=pred["kind"], status="kept", reviewed=c["reviewed"],
            object_name_pred=pred["object_name"], object_name=c["object_name"],
            part_name_pred=pred["part_name"], part_name=c["part_name"],
            material_pred=pred["material"], material=c["material"],
            material_ok=pred["material"] == c["material"],
            confidence=pred["confidence"], mask_iou=iou(shown[uid], c["mask"]),
            mask_iou_vs_prediction=iou(orig[uid], c["mask"])))
    added = [dict(kind="object", material=o["material"], object_name=o["object_name"])
             for o in objects.values() if not o["uid"]]
    added += [dict(kind="part", material=p["material"], part_name=p["part_name"])
              for p in parts if not p["uid"]]

    def acc(sel):
        k = [r for r in rows if r["status"] == "kept" and sel(r)]
        return dict(n=len(k), material_acc=(sum(r["material_ok"] for r in k) / len(k)) if k else None)

    summary = dict(
        objects=acc(lambda r: r["kind"] == "object"),
        parts=acc(lambda r: r["kind"] == "part"),
        reviewed_only=acc(lambda r: r["reviewed"]),
        object_names_changed=sum(r["status"] == "kept" and r["kind"] == "object"
                                 and r["object_name"] != r["object_name_pred"] for r in rows),
        masks_edited=sum(r["status"] == "kept" and r["mask_iou"] < 0.99 for r in rows),
        deleted=sum(r["status"] == "deleted" for r in rows), added=len(added),
        confusions={})
    for r in rows:
        if r["status"] == "kept" and not r["material_ok"]:
            key = f"{r['material_pred']} -> {r['material']}"
            summary["confusions"][key] = summary["confusions"].get(key, 0) + 1
    rep = args.out + "_review.json"
    json.dump(dict(summary=summary, annotations=rows, added=added), open(rep, "w"), indent=1)

    fmt = lambda a: "-" if a["material_acc"] is None else f"{a['material_acc']:.2f} (n={a['n']})"
    print(f"objects {len(oids)}, parts {len(parts)}  ->  {npz}\n"
          f"prediction accuracy vs corrected labels:\n"
          f"  object material {fmt(summary['objects'])}   part material {fmt(summary['parts'])}"
          f"   reviewed-only {fmt(summary['reviewed_only'])}\n"
          f"  object names changed {summary['object_names_changed']}, masks edited "
          f"{summary['masks_edited']}, deleted {summary['deleted']}, added {summary['added']}\n"
          f"  confusions {summary['confusions'] or '{}'}\nwrote {rep}")


if __name__ == "__main__":
    main()
