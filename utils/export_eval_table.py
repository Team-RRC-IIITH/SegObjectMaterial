"""
Collect evaluate.py metrics JSONs into one spreadsheet (+ CSVs) for reporting.

    python3 utils/export_eval_table.py            # reads results/eval_table/*_metrics.json
    -> results/eval_table/eval_results.xlsx
       results/eval_table/{summary,DMS_per_class,FMD_per_class}.csv

Sheets:
  Summary          one row per run: mIoU, mAcc, overall accuracy, change vs the
                   DINOv2-CLIP baseline, eval samples, checkpoint, config
  DMS per class    Acc / IoU / support per class, one column group per run
  FMD per class    same, FMD
  Notes            protocol and caveats

Every summary number is a FORMULA over the per-class sheets, so it recalculates
if a value is edited, and each one equals what evaluate.py printed in the
terminal (checked on export). Cached values are written alongside the formulas,
so previewers that do not calculate still show the numbers.

Pure standard library on purpose: neither this repo's env nor the system Python
has openpyxl, and the shared pixi env should not get packages without approval.
An .xlsx is a zip of XML parts, written here directly.
"""

import argparse
import csv
import json
import os
import re
import zipfile
from xml.sax.saxutils import escape

# (file stem in results/eval_table, dataset, short name, encoders, head, recipe)
RUNS = [
    ("FMD__dinov2_clip_mlp", "FMD", "DINOv2-CLIP MLP (paper)", "DINOv2 ViT-B/14 + CLIP text (Qwen2.5-VL captions)", "Concat + MLP", "baseline"),
    ("FMD__dinov2_clip_gated", "FMD", "DINOv2-CLIP gated", "DINOv2 ViT-B/14 + CLIP text (Qwen2.5-VL captions)", "Gated (GMU)", "baseline"),
    ("FMD__dinov3_siglip2_mlp", "FMD", "DINOv3-SigLIP2 MLP", "DINOv3 ViT-L/16 + SigLIP2 text (Qwen3-VL captions)", "Concat + MLP", "baseline"),
    ("FMD__dinov3_siglip2_gated", "FMD", "DINOv3-SigLIP2 gated", "DINOv3 ViT-L/16 + SigLIP2 text (Qwen3-VL captions)", "Gated (GMU)", "baseline"),
    ("FMD__dinov3_siglip2_lmf", "FMD", "DINOv3-SigLIP2 LMF", "DINOv3 ViT-L/16 + SigLIP2 text (Qwen3-VL captions)", "LMF (rank 4)", "baseline"),
    ("DMS__dinov2_clip_mlp", "DMS", "DINOv2-CLIP MLP (paper)", "DINOv2 ViT-B/14 + CLIP text (Qwen2.5-VL captions)", "Concat + MLP", "baseline"),
    ("DMS__dinov2_clip_gated", "DMS", "DINOv2-CLIP gated", "DINOv2 ViT-B/14 + CLIP text (Qwen2.5-VL captions)", "Gated (GMU)", "baseline"),
    ("DMS__dinov3_siglip2_mlp", "DMS", "DINOv3-SigLIP2 MLP", "DINOv3 ViT-L/16 + SigLIP2 text (Qwen3-VL captions)", "Concat + MLP", "baseline"),
    ("DMS__dinov3_siglip2_gated", "DMS", "DINOv3-SigLIP2 gated", "DINOv3 ViT-L/16 + SigLIP2 text (Qwen3-VL captions)", "Gated (GMU)", "baseline"),
    ("DMS__dinov3_siglip2_lmf", "DMS", "DINOv3-SigLIP2 LMF", "DINOv3 ViT-L/16 + SigLIP2 text (Qwen3-VL captions)", "LMF (rank 4)", "baseline"),
    ("DMS__dinov3_siglip2_gated_reg", "DMS", "DINOv3-SigLIP2 gated (reg)", "DINOv3 ViT-L/16 + SigLIP2 text (Qwen3-VL captions)", "Gated (GMU)", "regularised"),
    ("DMS__dinov3_siglip2_lmf_reg", "DMS", "DINOv3-SigLIP2 LMF (reg)", "DINOv3 ViT-L/16 + SigLIP2 text (Qwen3-VL captions)", "LMF (rank 4)", "regularised"),
]
# Delta columns are relative to the first of these that exists: the original-paper
# DINOv2-CLIP + MLP, else DINOv2-CLIP gated.
BASELINE_PRIORITY = {"FMD": ["FMD__dinov2_clip_mlp", "FMD__dinov2_clip_gated"],
                     "DMS": ["DMS__dinov2_clip_mlp", "DMS__dinov2_clip_gated"]}

RECIPES = {
    "baseline": "AdamW lr 5e-5, wd 1e-4, constant LR, 50 epochs, best-val-loss checkpoint",
    "regularised": "AdamW lr 5e-5, wd 1e-2, cosine LR, early stopping (patience 8); "
                   "LMF also modality dropout 0.2",
}

NOTES = [
    "What this is",
    "Material classification evaluation of every trained fusion head, produced by evaluate.py "
    "(same metric code for every row). FMD runs and DMS DINOv2-CLIP were evaluated on 2026-10-08; "
    "the DMS DINOv3-SigLIP2 runs on 2026-10-07 (a re-run of the gated one reproduced its numbers "
    "to 4 decimals, so they were not repeated).",
    "",
    "Metrics (identical to evaluate.py's terminal output)",
    "Per-class Acc = TP / (TP + FN) = recall for that class.",
    "Per-class IoU = TP / (TP + FP + FN).",
    "mAcc = mean per-class Acc over classes present in the eval split (support > 0).",
    "mIoU = mean per-class IoU over classes present OR predicted. A class absent from the eval "
    "split that the model still predicts counts with IoU 0; that count is the blue "
    "'absent but predicted' input row on each per-class sheet.",
    "Overall acc = support-weighted Acc = fraction of all eval samples classified correctly.",
    "",
    "Evaluation split",
    "Each checkpoint is scored on the exact held-out images recorded in its <checkpoint>.split.json "
    "(stratified, grouped by source image, 20%), so no training image is ever evaluated.",
    "Every run on a dataset is scored on the SAME held-out images (verified: the split files are "
    "identical sets) -- DMS 8,262 images -> 186,231 object samples; FMD 200 images. DINOv2-CLIP and "
    "DINOv3-SigLIP2 read different feature caches, but over the same images and the same split.",
    "FMD: 200 held-out images (one object each), so ONE image = 0.5% accuracy.",
    "",
    "Caveats for interpretation",
    "Every row is a single training run (one seed). The gated head trained with two recipes "
    "differed by 0.24 mIoU points, so treat differences under ~0.5 point as noise until seeds "
    "are repeated.",
    "Rare DMS classes have 7-109 eval samples; their per-class values swing by ~0.1 between runs.",
    "FMD is saturated (vision alone scores 97.6% in a linear probe): it cannot rank the heads.",
    "DINOv2-CLIP + MLP is the original paper's fusion, RETRAINED on the current DINOv2-CLIP cache "
    "with the baseline recipe. The original MLP checkpoints (best_model.pth, best_model_v2.pth, "
    "July-Aug 2026) were trained on a cache that no longer exists and recorded no held-out split, so "
    "they cannot be scored without train/test leakage and are not in this table.",
    "Fusion heads: Gated = Gated Multimodal Unit; MLP = concatenation + 2-layer MLP; "
    "LMF = Low-rank Multimodal Fusion (rank 4, 256-d). All train on frozen, cached features.",
]


def col(n):
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


# ---------------------------------------------------------------- xlsx writer
STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<numFmts count="3"><numFmt numFmtId="164" formatCode="0.0000"/><numFmt numFmtId="165" formatCode="+0.0000;-0.0000;0.0000"/><numFmt numFmtId="166" formatCode="0.00"/></numFmts>
<fonts count="5">
<font><sz val="10"/><name val="Arial"/><family val="2"/></font>
<font><b/><sz val="10"/><name val="Arial"/><family val="2"/></font>
<font><b/><sz val="14"/><name val="Arial"/><family val="2"/></font>
<font><sz val="10"/><color rgb="FF0000FF"/><name val="Arial"/><family val="2"/></font>
<font><i/><sz val="9"/><color rgb="FF595959"/><name val="Arial"/><family val="2"/></font>
</fonts>
<fills count="4">
<fill><patternFill patternType="none"/></fill>
<fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFD9E1F2"/><bgColor indexed="64"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFF2F2F2"/><bgColor indexed="64"/></patternFill></fill>
</fills>
<borders count="2">
<border><left/><right/><top/><bottom/><diagonal/></border>
<border><left/><right/><top/><bottom style="thin"><color rgb="FF808080"/></bottom><diagonal/></border>
</borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="13">
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
<xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
<xf numFmtId="3" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
<xf numFmtId="164" fontId="1" fillId="3" borderId="0" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1"/>
<xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1"/>
<xf numFmtId="165" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
<xf numFmtId="166" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
<xf numFmtId="3" fontId="3" fillId="3" borderId="0" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1"/>
<xf numFmtId="0" fontId="4" fillId="0" borderId="0" xfId="0" applyFont="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
<xf numFmtId="0" fontId="1" fillId="3" borderId="0" xfId="0" applyFont="1" applyFill="1"/>
<xf numFmtId="3" fontId="1" fillId="3" borderId="0" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1"/>
</cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""
S_DEF, S_HEAD, S_NUM4, S_INT, S_BOLDNUM, S_TITLE, S_DELTA, S_WRAP, S_NUM2, S_INPUT, S_NOTE, S_BOLDTXT, S_BOLDINT = range(13)


class Sheet:
    def __init__(self, name):
        self.name, self.cells, self.widths, self.merges, self.freeze = name, {}, {}, [], None

    def set(self, r, c, value=None, formula=None, style=S_DEF):
        self.cells[(r, c)] = (value, formula, style)

    def xml(self):
        out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
               'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">']
        if self.freeze:
            fr, fc = self.freeze
            out.append(f'<sheetViews><sheetView workbookViewId="0"><pane xSplit="{fc}" ySplit="{fr}" '
                       f'topLeftCell="{col(fc + 1)}{fr + 1}" activePane="bottomRight" state="frozen"/>'
                       '</sheetView></sheetViews>')
        else:
            out.append('<sheetViews><sheetView workbookViewId="0"/></sheetViews>')
        out.append('<sheetFormatPr defaultRowHeight="13"/>')
        if self.widths:
            out.append("<cols>" + "".join(f'<col min="{c}" max="{c}" width="{w}" customWidth="1"/>'
                                          for c, w in sorted(self.widths.items())) + "</cols>")
        out.append("<sheetData>")
        for r in sorted({r for r, _ in self.cells}):
            out.append(f'<row r="{r}">')
            for c in sorted(c for rr, c in self.cells if rr == r):
                v, f, s = self.cells[(r, c)]
                ref = f"{col(c)}{r}"
                if f is not None:
                    cached = "" if v is None else f"<v>{v!r}</v>" if isinstance(v, float) else f"<v>{v}</v>"
                    out.append(f'<c r="{ref}" s="{s}"><f>{escape(f)}</f>{cached}</c>')
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    out.append(f'<c r="{ref}" s="{s}"><v>{v!r}</v></c>')
                elif v is not None:
                    out.append(f'<c r="{ref}" s="{s}" t="inlineStr"><is><t xml:space="preserve">'
                               f'{escape(str(v))}</t></is></c>')
                else:
                    out.append(f'<c r="{ref}" s="{s}"/>')
            out.append("</row>")
        out.append("</sheetData>")
        if self.merges:
            out.append(f'<mergeCells count="{len(self.merges)}">' +
                       "".join(f'<mergeCell ref="{m}"/>' for m in self.merges) + "</mergeCells>")
        out.append('<pageMargins left="0.7" right="0.7" top="0.75" bottom="0.75" header="0.3" footer="0.3"/>')
        out.append("</worksheet>")
        return "".join(out)


def write_xlsx(path, sheets):
    ns = "http://schemas.openxmlformats.org"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<Types xmlns="{ns}/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/'
                             'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                             for i in range(1, len(sheets) + 1)) + "</Types>")
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<Relationships xmlns="{ns}/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{ns}/officeDocument/2006/relationships/officeDocument" '
                   'Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<workbook xmlns="{ns}/spreadsheetml/2006/main" xmlns:r="{ns}/officeDocument/2006/relationships">'
                   "<sheets>" + "".join(f'<sheet name="{escape(s.name)}" sheetId="{i}" r:id="rId{i}"/>'
                                        for i, s in enumerate(sheets, 1)) + "</sheets>"
                   '<calcPr calcId="191029" fullCalcOnLoad="1"/></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<Relationships xmlns="{ns}/package/2006/relationships">'
                   + "".join(f'<Relationship Id="rId{i}" Type="{ns}/officeDocument/2006/relationships/worksheet" '
                             f'Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets) + 1))
                   + f'<Relationship Id="rId{len(sheets) + 1}" Type="{ns}/officeDocument/2006/relationships/styles" '
                     'Target="styles.xml"/></Relationships>')
        z.writestr("xl/styles.xml", STYLES)
        for i, s in enumerate(sheets, 1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", s.xml())


# ---------------------------------------------------------------- content
def per_class_sheet(ds, runs, data):
    """Returns the sheet and, per run, the cell refs of its summary rows."""
    sh = Sheet(f"{ds} per class")
    names = list(data[runs[0][0]]["per_class"].keys())
    n = len(names)
    first, last = 5, 4 + n
    sh.set(1, 1, f"{ds}: per-class accuracy and IoU (evaluate.py, held-out split)", style=S_TITLE)
    sh.set(2, 1, "Acc = TP/(TP+FN) per class; IoU = TP/(TP+FP+FN). Summary rows are formulas "
                 "and equal evaluate.py's terminal output.", style=S_NOTE)
    sh.set(4, 1, "Material class", style=S_HEAD)
    sh.widths[1] = 26
    for i, nm in enumerate(names):
        sh.set(first + i, 1, nm)
    rows = dict(miou=last + 2, macc=last + 3, oacc=last + 4, present=last + 5, extra=last + 6, samples=last + 7)
    labels = {"miou": "mIoU", "macc": "mAcc", "oacc": "Overall acc (support-weighted)",
              "present": "Classes present (support > 0)",
              "extra": "Absent but predicted (IoU 0, in mIoU denominator)",
              "samples": "Eval samples"}
    for k, r in rows.items():
        sh.set(r, 1, labels[k], style=S_BOLDTXT)
    refs = {}
    for j, (stem, *_rest) in enumerate(runs):
        d = data[stem]
        c_acc, c_iou, c_sup = 2 + 3 * j, 3 + 3 * j, 4 + 3 * j
        short = _rest[1]
        sh.set(3, c_acc, short, style=S_HEAD)
        sh.merges.append(f"{col(c_acc)}3:{col(c_sup)}3")
        for c in (c_iou, c_sup):
            sh.set(3, c, None, style=S_HEAD)
        for c, h in ((c_acc, "Acc"), (c_iou, "IoU"), (c_sup, "Support")):
            sh.set(4, c, h, style=S_HEAD)
            sh.widths[c] = 9 if h != "Support" else 10
        if list(d["per_class"].keys()) != names:
            raise SystemExit(f"{stem}: class list differs from {runs[0][0]}")
        pcs = list(d["per_class"].values())
        for i, v in enumerate(pcs):
            sh.set(first + i, c_acc, v["accuracy"], style=S_NUM2)
            sh.set(first + i, c_iou, v["iou"], style=S_NUM2)
            sh.set(first + i, c_sup, v["support"], style=S_INT)
        A, I, Sp = (f"{col(c)}{first}:{col(c)}{last}" for c in (c_acc, c_iou, c_sup))
        present = sum(v["support"] > 0 for v in pcs)
        n_valid = round(sum(v["iou"] for v in pcs) / d["mIoU"]) if d["mIoU"] else present
        extra = n_valid - present
        samples = sum(v["support"] for v in pcs)
        oacc = sum(v["accuracy"] * v["support"] for v in pcs) / samples
        sh.set(rows["present"], c_iou, present, f'COUNTIF({Sp},">0")', S_BOLDINT)
        sh.set(rows["extra"], c_iou, extra, style=S_INPUT)
        sh.set(rows["miou"], c_iou, d["mIoU"],
               f"SUM({I})/({col(c_iou)}{rows['present']}+{col(c_iou)}{rows['extra']})", S_BOLDNUM)
        sh.set(rows["macc"], c_acc, d["mAcc"], f'AVERAGEIFS({A},{Sp},">0")', S_BOLDNUM)
        sh.set(rows["oacc"], c_acc, oacc, f"SUMPRODUCT({A},{Sp})/SUM({Sp})", S_BOLDNUM)
        sh.set(rows["samples"], c_sup, samples, f"SUM({Sp})", S_BOLDINT)
        refs[stem] = dict(miou=f"{col(c_iou)}{rows['miou']}", macc=f"{col(c_acc)}{rows['macc']}",
                          oacc=f"{col(c_acc)}{rows['oacc']}", samples=f"{col(c_sup)}{rows['samples']}",
                          v=dict(miou=d["mIoU"], macc=d["mAcc"], oacc=oacc, samples=samples))
        # self-check: the formulas' arithmetic must reproduce evaluate.py
        assert abs(sum(v["iou"] for v in pcs) / (present + extra) - d["mIoU"]) < 1e-9, stem
        assert abs(sum(v["accuracy"] for v in pcs if v["support"] > 0) / present - d["mAcc"]) < 1e-9, stem
    sh.set(rows["samples"] + 2, 1, "Blue cells are inputs: classes absent from the eval split that the "
           "model still predicted (they enter mIoU with IoU 0, as in evaluate.py).", style=S_NOTE)
    sh.freeze = (4, 1)
    return sh, refs, names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/eval_table")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data, runs_all = {}, []
    for spec in RUNS:
        p = os.path.join(args.dir, f"{spec[0]}_metrics.json")
        if not os.path.exists(p):
            print(f"[skip] {spec[0]}: no {p} yet")
            continue
        data[spec[0]] = json.load(open(p))
        runs_all.append(spec)
    BASELINE = {ds: next(s for s in pri if s in data) for ds, pri in BASELINE_PRIORITY.items()}
    names = {s[0]: s[2] for s in RUNS}
    print("deltas relative to:", {ds: names[b] for ds, b in BASELINE.items()})

    summary = Sheet("Summary")
    summary.set(1, 1, "Material classification: evaluation results (evaluate.py)", style=S_TITLE)
    summary.set(2, 1, "mIoU / mAcc / overall acc link to the per-class sheets; deltas are vs. the "
                      "first row of each dataset (the DINOv2-CLIP baseline). Single run per row -- "
                      "see Notes.",
                style=S_NOTE)
    head = ["Dataset", "Run", "Vision + language encoders", "Fusion head", "Training recipe",
            "mIoU", "mAcc", "Overall acc", "Δ mIoU vs DINOv2-CLIP baseline",
            "Δ mAcc vs DINOv2-CLIP baseline",
            "Eval samples", "Checkpoint", "Config"]
    widths = [8, 26, 44, 14, 13, 9, 9, 10, 12, 12, 12, 36, 42]
    for c, (h, w) in enumerate(zip(head, widths), 1):
        summary.set(4, c, h, style=S_HEAD)
        summary.widths[c] = w
    sheets, csv_rows, r = [summary], [], 5
    for ds in ("DMS", "FMD"):
        runs = [x for x in runs_all if x[1] == ds]
        runs.sort(key=lambda x: x[0] != BASELINE[ds])      # baseline row first
        sh, refs, names = per_class_sheet(ds, runs, data)
        sheets.append(sh)
        q = f"'{sh.name}'!"
        base_row = None
        for stem, _, short, enc, headname, recipe in runs:
            d, ref = data[stem], refs[stem]
            summary.set(r, 1, ds)
            summary.set(r, 2, short)
            summary.set(r, 3, enc)
            summary.set(r, 4, headname)
            summary.set(r, 5, recipe)
            summary.set(r, 6, ref["v"]["miou"], q + ref["miou"], S_NUM4)
            summary.set(r, 7, ref["v"]["macc"], q + ref["macc"], S_NUM4)
            summary.set(r, 8, ref["v"]["oacc"], q + ref["oacc"], S_NUM4)
            if stem == BASELINE[ds]:
                base_row = r
            bv = refs[BASELINE[ds]]["v"]
            summary.set(r, 9, ref["v"]["miou"] - bv["miou"], f"F{r}-F${base_row}", S_DELTA)
            summary.set(r, 10, ref["v"]["macc"] - bv["macc"], f"G{r}-G${base_row}", S_DELTA)
            summary.set(r, 11, ref["v"]["samples"], q + ref["samples"], S_INT)
            summary.set(r, 12, os.path.basename(d["checkpoint"]))
            summary.set(r, 13, d.get("config", ""))
            csv_rows.append([ds, short, enc, headname, recipe, f"{d['mIoU']:.4f}", f"{d['mAcc']:.4f}",
                             f"{ref['v']['oacc']:.4f}", f"{d['mIoU'] - bv['miou']:+.4f}",
                             f"{d['mAcc'] - bv['macc']:+.4f}", ref["v"]["samples"],
                             os.path.basename(d["checkpoint"]), d.get("config", "")])
            r += 1
        r += 1
        with open(os.path.join(args.dir, f"{ds}_per_class.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class"] + [f"{x[2]} {m}" for x in runs for m in ("Acc", "IoU", "Support")])
            for i, nm in enumerate(names):
                row = [nm]
                for stem, *_ in runs:
                    v = list(data[stem]["per_class"].values())[i]
                    row += [f"{v['accuracy']:.4f}", f"{v['iou']:.4f}", v["support"]]
                w.writerow(row)
            w.writerow([])
            w.writerow(["mIoU"] + sum([["", f"{data[s]['mIoU']:.4f}", ""] for s, *_ in runs], []))
            w.writerow(["mAcc"] + sum([[f"{data[s]['mAcc']:.4f}", "", ""] for s, *_ in runs], []))
    r += 1
    summary.set(r, 1, "Recipes:", style=S_BOLDTXT)
    for k, v in RECIPES.items():
        r += 1
        summary.set(r, 1, k, style=S_NOTE)
        summary.set(r, 3, v, style=S_NOTE)
    summary.freeze = (4, 2)

    notes = Sheet("Notes")
    notes.widths[1] = 120
    for i, line in enumerate(NOTES, 1):
        bold = line and not line.endswith(".") and len(line) < 60 and not line.startswith("DMS") \
            and not line.startswith("FMD")
        notes.set(i, 1, line, style=S_BOLDTXT if bold else S_WRAP)
    sheets.append(notes)

    out = args.out or os.path.join(args.dir, "eval_results.xlsx")
    write_xlsx(out, sheets)
    with open(os.path.join(args.dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(csv_rows)
    print(f"wrote {out}")
    print(f"wrote {args.dir}/summary.csv, DMS_per_class.csv, FMD_per_class.csv")
    for row in csv_rows:
        print("  " + " | ".join(str(x) for x in row[:2] + row[5:11]))


if __name__ == "__main__":
    main()
