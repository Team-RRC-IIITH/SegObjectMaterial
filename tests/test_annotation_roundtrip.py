"""
CVAT round trip: export_annotations.py -> (CVAT) -> import_annotations.py.

Built from a synthetic image so no dataset is needed. A ring-shaped object
checks that masks with real holes go out as RLE, not as a hole-filling polygon.
"""

import json
import os

import numpy as np
from PIL import Image

from tests.helpers import run

H, W = 120, 160


def rect(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def make_masks_npz(tmp):
    img = os.path.join(tmp, "photo.png")
    Image.fromarray((np.random.default_rng(0).random((H, W, 3)) * 255).astype(np.uint8)).save(img)

    box = rect(10, 60, 10, 70)                       # object 0, one part (a "label")
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot(yy - 85, xx - 115)
    ring = (r < 28) & (r > 14)                       # object 1, a hole in the middle
    label = rect(20, 40, 20, 50)
    rim = ring & (r > 24)                            # outer band of the ring

    def rest(obj, *parts):
        m = obj.copy()
        for p in parts:
            m &= ~p
        return m

    parts = [
        dict(name="obj0", concept="label", score=0.9, frac=0.2, material="paper",
             material_idx=5, confidence=0.6),
        dict(name="obj1", concept="rim", score=0.8, frac=0.3, material="metal",
             material_idx=4, confidence=0.4),
        dict(name="obj0", concept="rest", score=1.0, frac=0.8, rest=True, material="plastic",
             material_idx=6, confidence=0.9),
        dict(name="obj1", concept="rest", score=1.0, frac=0.7, rest=True, material="metal",
             material_idx=4, confidence=0.5),
    ]
    masks = [label, rim, rest(box, label), rest(ring, rim)]
    meta = dict(scene=None, frame_id=None, image=img, roi=None, upscale=1.0,
                objects=["obj0", "obj1"], object_labels=["box", "tape roll"], parts=parts,
                colors={"paper": [0, 128, 0], "metal": [255, 128, 0], "plastic": [128, 0, 255]})
    path = os.path.join(tmp, "x_masks.npz")
    np.savez_compressed(path, object_masks=np.stack([box, ring]), part_masks=np.stack(masks),
                        meta=json.dumps(meta))
    return path, box, ring


def export(tmp):
    npz, box, ring = make_masks_npz(tmp)
    out = os.path.join(tmp, "cvat")
    run(["utils/export_annotations.py", "--masks", npz, "--out_dir", out,
         "--classes", "config/FMD_material_classes.json"])
    return out, box, ring


def test_export_layout_and_encoding(tmp_path):
    out, _, _ = export(str(tmp_path))
    for f in ("cvat_labels.json", "export_manifest.json", "images/photo.png",
              "annotations/instances_default.json"):
        assert os.path.exists(os.path.join(out, f)), f
    coco = json.load(open(os.path.join(out, "annotations/instances_default.json")))
    by_uid = {a["attributes"]["uid"]: a for a in coco["annotations"]}
    assert set(by_uid) == {"o0", "o1", "p0_1", "p1_1"}, "objects + parts, never rest regions"
    assert by_uid["o1"]["iscrowd"] == 1, "a ring must go out as RLE so its hole survives"
    assert by_uid["o0"]["iscrowd"] == 0, "a plain box should be an editable polygon"
    labels = json.load(open(os.path.join(out, "cvat_labels.json")))
    assert len(labels) == 10 and all(a["name"] != "" for a in labels[0]["attributes"])


def test_unedited_round_trip_is_lossless(tmp_path):
    out, box, ring = export(str(tmp_path))
    corr = os.path.join(str(tmp_path), "corr")
    log = run(["utils/import_annotations.py", "--coco",
               os.path.join(out, "annotations/instances_default.json"),
               "--export_dir", out, "--out", corr])
    rep = json.load(open(corr + "_review.json"))["summary"]
    assert rep["objects"]["material_acc"] == 1.0 and rep["parts"]["material_acc"] == 1.0
    assert rep["masks_edited"] == rep["deleted"] == rep["added"] == 0, log
    z = np.load(corr + "_masks.npz")
    iou = lambda a, b: (a & b).sum() / (a | b).sum()
    assert iou(z["object_masks"][0], box) > 0.97
    assert iou(z["object_masks"][1], ring) > 0.99 and not z["object_masks"][1][85, 115], \
        "the ring's hole must stay empty"


def test_cvat_style_edits_are_imported(tmp_path):
    out, _, _ = export(str(tmp_path))
    coco = json.load(open(os.path.join(out, "annotations/instances_default.json")))
    # CVAT renumbers category and annotation ids, and returns attributes as strings
    names = {c["id"]: c["name"] for c in coco["categories"]}
    new_id = {n: 100 + i for i, n in enumerate(reversed(list(names.values())))}
    coco["categories"] = [dict(id=new_id[n], name=n, supercategory="") for n in names.values()]
    for a in coco["annotations"]:
        a["category_id"] = new_id[names[a["category_id"]]]
        a["id"] += 500
        a["attributes"]["object_id"] = str(a["attributes"]["object_id"])
    by_uid = {a["attributes"]["uid"]: a for a in coco["annotations"]}
    by_uid["o0"]["category_id"] = new_id["paper"]                 # plastic -> paper
    by_uid["o1"]["attributes"]["object_name"] = "tape"            # rename
    coco["annotations"].remove(by_uid["p1_1"])                    # delete the rim
    coco["annotations"].append(dict(                              # draw a new part
        id=9999, image_id=1, category_id=new_id["wood"], iscrowd=0, area=0, bbox=[0, 0, 0, 0],
        segmentation=[[45, 15, 65, 15, 65, 30, 45, 30]],
        attributes=dict(uid="", kind="part", object_id="0", object_name="", part_name="cap",
                        confidence_pct=0, reviewed=True, occluded=False)))
    edited = os.path.join(str(tmp_path), "edited.json")
    json.dump(coco, open(edited, "w"))

    corr = os.path.join(str(tmp_path), "corr")
    run(["utils/import_annotations.py", "--coco", edited, "--export_dir", out, "--out", corr])
    rep = json.load(open(corr + "_review.json"))
    s = rep["summary"]
    assert s["confusions"] == {"plastic -> paper": 1}
    assert s["object_names_changed"] == 1 and s["deleted"] == 1 and s["added"] == 1
    meta = json.loads(str(np.load(corr + "_masks.npz")["meta"]))
    new = [p for p in meta["parts"] if p["concept"] == "cap"]
    assert len(new) == 1 and new[0]["name"] == "obj0", "a new part joins the object it overlaps"
    assert meta["object_labels"][1] == "tape"
