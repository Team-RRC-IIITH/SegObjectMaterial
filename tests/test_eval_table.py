"""export_eval_table.py: the spreadsheet must reproduce evaluate.py's numbers."""

import csv
import json
import os
import zipfile
import xml.dom.minidom

from tests.helpers import run


def metrics(path, miou_classes, acc, iou, support):
    names = [f"m{i}" for i in range(len(acc))]
    present = [s > 0 for s in support]
    d = dict(dataset="X", config="config/x.toml", checkpoint="/ckpt/x.pth", fusion_type="mlp",
             num_eval_samples=sum(support),
             mAcc=sum(a for a, p in zip(acc, present) if p) / sum(present),
             mIoU=sum(iou) / miou_classes,
             per_class={n: dict(accuracy=a, iou=i, support=s)
                        for n, a, i, s in zip(names, acc, iou, support)})
    json.dump(d, open(path, "w"))
    return d


def test_workbook_and_csvs(tmp_path):
    d = str(tmp_path)
    # class 3 absent but predicted -> counts in mIoU (4 classes), not in mAcc (3)
    base = metrics(f"{d}/DMS__dinov2_clip_mlp_metrics.json", 4,
                   [0.9, 0.5, 0.25, 0.0], [0.8, 0.4, 0.2, 0.0], [10, 4, 4, 0])
    other = metrics(f"{d}/DMS__dinov3_siglip2_gated_metrics.json", 3,
                    [1.0, 0.75, 0.5, 0.0], [0.9, 0.6, 0.3, 0.0], [10, 4, 4, 0])
    for stem in ("FMD__dinov2_clip_mlp", "FMD__dinov3_siglip2_gated"):
        metrics(f"{d}/{stem}_metrics.json", 2, [1.0, 0.5], [1.0, 0.5], [2, 2])

    log = run(["utils/export_eval_table.py", "--dir", d])

    z = zipfile.ZipFile(f"{d}/eval_results.xlsx")
    assert z.testzip() is None
    for name in z.namelist():
        xml.dom.minidom.parseString(z.read(name))          # every part well-formed
    assert b"Summary" in z.read("xl/workbook.xml")

    rows = {(r["Dataset"], r["Run"]): r for r in csv.DictReader(open(f"{d}/summary.csv"))}
    b = rows[("DMS", "DINOv2-CLIP MLP (paper)")]
    o = rows[("DMS", "DINOv3-SigLIP2 gated")]
    assert float(b["mIoU"]) == round(base["mIoU"], 4) and float(o["mAcc"]) == round(other["mAcc"], 4)
    assert float(o[next(k for k in o if k.startswith("Δ mIoU"))]) == round(
        other["mIoU"] - base["mIoU"], 4), "deltas are vs the paper MLP baseline"
    assert "deltas relative to" in log
