"""
PartCATSeg part masks for the part+material pipeline (--part_source partcatseg).

PartCATSeg (CVPR 2025) lives in /scratch2/ennovatex.Soumo/part-catseg with its own
pixi env: Python 3.8, torch 2.2.2, detectron2 compiled against that torch. This
repo is Python 3.10 + transformers 5. The two cannot share a process, so
PartCATSeg runs as a SUBPROCESS through its own `infer_image.py --obj-masks` --
the documented entry point its run_part_seg.sh uses -- and masks travel as files:

    this repo                          part-catseg env (subprocess)
    <work>/frame.png + obj_masks/*.png --> infer_image.py --obj-masks
                                            per object: square crop -> 384^2, pick the
                                            object class it scores highest, label every
                                            mask pixel with one of THAT object's parts
    part dicts  <------------------------ <work>/frame_<model>_obj_masks_labels.png
                                          (uint16, 65535 = no part) + _parts.json

The output is the same list of dicts extract_part_masks() returns, so
classify_parts, the rest regions, --save_masks and export_annotations.py are
unchanged downstream.

How it differs from the SAM 3 part stage:
  * PartCATSeg TILES each object with parts (a plate becomes inner wall 79 %,
    bottom 13 %, rim 8 %), where SAM 3 finds a few slivers. So no 70 % upper cap
    is applied, and the rest region is usually empty or a few dropped specks.
  * The vocabulary is the model's ("<object>'s <part>"; PACO tabletop has 197
    classes), or a zero-shot --partcatseg_vocab_file. The object class it picks
    is returned too, and becomes the object's name in the npz / CVAT export.
  * No per-part confidence: the CLI writes labels, not scores, so score is None.
    Thresholding is --partcatseg_min_score, applied per pixel inside PartCATSeg.
  * Its object choice is the weak link (scores often 0.06-0.2, boxes sometimes
    called book/carton/mug), not the masks. Part names follow the object class,
    so a wrongly named object gets that wrong object's parts.

GPU: PartCATSeg needs ~5 GB and a GPU (its CLIP text encoder is hard-wired to
.cuda()). It runs in its own process, so its memory is returned when it exits;
drop any SAM 3 reference before calling this so the two never overlap.
"""

import json
import os
import shutil
import subprocess

import numpy as np
from PIL import Image

from utils.part_common import PART_FRAC_MIN

PARTCATSEG_REPO = "/scratch2/ennovatex.Soumo/part-catseg"
NO_PART = np.iinfo(np.uint16).max      # infer_image.py's "no part" label value
MASK_DIR = "obj_masks"                 # also becomes infer_image's output-name tag
FRAME_STEM = "frame"


def add_partcatseg_args(ap):
    """The --partcatseg_* flags, shared by the 2D and 3D scripts so they cannot drift."""
    g = ap.add_argument_group("PartCATSeg (--part_source partcatseg)")
    g.add_argument("--partcatseg_dir", default=None,
                   help="where PartCATSeg's inputs and its own overlays go "
                        "(default: <output_dir>/partcatseg/<scene>_<frame>)")
    g.add_argument("--partcatseg_repo", default=PARTCATSEG_REPO,
                   help="part-catseg checkout; its own pixi env runs the model")
    g.add_argument("--partcatseg_model", default="paco", choices=["paco", "voc", "ade"],
                   help="config to build; paco = the PACO tabletop fine-tune")
    g.add_argument("--partcatseg_weights", default=None,
                   help="checkpoint, relative to --partcatseg_repo or absolute "
                        "(default: the model's own, e.g. output/partcatseg_paco_tabletop/model_final.pth)")
    g.add_argument("--partcatseg_vocab_file", default=None,
                   help="zero-shot vocabulary, one \"<object>'s <part>\" per line")
    g.add_argument("--partcatseg_objects", nargs="+", default=None,
                   help="only consider these object classes, e.g. mug bottle can")
    g.add_argument("--partcatseg_min_score", type=float, default=0.0,
                   help="pixels whose best part score is below this get no part (become rest)")
    g.add_argument("--partcatseg_min_part_frac", type=float, default=PART_FRAC_MIN,
                   help="drop parts smaller than this fraction of their object; the "
                        "pixels fall into the rest region (argmax leaves specks)")
    return g


def partcatseg_kwargs(args):
    """extract_part_masks_partcatseg keywords from parsed --partcatseg_* flags."""
    return dict(repo=args.partcatseg_repo, model=args.partcatseg_model,
                weights=args.partcatseg_weights, vocab_file=args.partcatseg_vocab_file,
                objects=args.partcatseg_objects, min_score=args.partcatseg_min_score,
                min_part_frac=args.partcatseg_min_part_frac)


def _child_env():
    """
    Environment for part-catseg's `pixi run`, scrubbed of THIS repo's env.

    Run from inside this repo's env, os.environ carries its PATH, CONDA_PREFIX and
    PIXI_* variables. Left in, the child can resolve the wrong manifest or put
    this env's Python 3.10 libs ahead of part-catseg's; its detectron2 _C is
    compiled against its own torch and breaks on anything else.
    """
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ours = os.path.join(here, ".pixi")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PIXI_", "CONDA_", "PYTHON", "_CE_"))
           and k not in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "HF_HOME", "TORCH_HOME")}
    for var in ("PATH", "LD_LIBRARY_PATH"):
        if var in env:
            env[var] = os.pathsep.join(p for p in env[var].split(os.pathsep)
                                       if p and not p.startswith(ours))
    return env


def run_partcatseg(rgb, object_masks, work_dir, repo=PARTCATSEG_REPO, model="paco",
                   weights=None, vocab_file=None, objects=None, min_score=0.0,
                   verbose=True):
    """
    Run part-catseg's infer_image.py --obj-masks on `rgb`. Returns
    (labels uint16 HxW, parts.json dict, {mask path: object name}).

    `rgb` is written out as-is, so a --roi/--upscale image is segmented exactly as
    this repo sees it and the label map lines up with the object masks pixel for pixel.
    """
    if not os.path.isfile(os.path.join(repo, "infer_image.py")):
        raise SystemExit(f"--partcatseg_repo {repo} has no infer_image.py")
    if shutil.which("pixi") is None:
        raise SystemExit("pixi not on PATH; part-catseg's env is run with `pixi run`")
    work_dir = os.path.abspath(work_dir)
    mask_dir = os.path.join(work_dir, MASK_DIR)
    os.makedirs(mask_dir, exist_ok=True)

    # Stale files from an earlier run would be read back as this run's result.
    for f in os.listdir(mask_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(mask_dir, f))
    tag = f"_{MASK_DIR}" + (f"_ms{min_score:g}" if min_score else "")
    prefix = os.path.join(work_dir, f"{FRAME_STEM}_{model}{tag}")
    for suffix in ("_labels.png", "_parts.json"):
        if os.path.exists(prefix + suffix):
            os.remove(prefix + suffix)

    image_path = os.path.join(work_dir, f"{FRAME_STEM}.png")
    rgb.save(image_path)
    name_of = {}
    for i, (name, m) in enumerate(object_masks):
        p = os.path.join(mask_dir, f"obj_{i:03d}.png")
        Image.fromarray(m.astype(np.uint8) * 255).save(p)
        name_of[p] = name

    cmd = ["python", "infer_image.py", image_path, "--models", model,
           "--obj-masks", *name_of, "--output-dir", os.path.dirname(work_dir),
           "--scene-name", os.path.basename(work_dir)]
    if weights:
        cmd += ["--weights", weights if os.path.isabs(weights) else os.path.join(repo, weights)]
    if vocab_file:
        cmd += ["--vocab-file", os.path.abspath(vocab_file)]
    if objects:
        cmd += ["--objects", *objects]
    if min_score:
        cmd += ["--min-score", str(min_score)]

    # pixi_setup.sh keeps pixi's package cache off the ~full root filesystem;
    # --frozen forbids any re-solve/install of part-catseg's fragile env.
    shell = 'cd "$1" && shift && source ./pixi_setup.sh && exec pixi run --frozen "$@"'
    if verbose:
        print(f"[partcatseg] {len(object_masks)} objects -> {repo} ({model})", flush=True)
    rc = subprocess.run(["bash", "-c", shell, "partcatseg", repo, *cmd],
                        env=_child_env()).returncode
    if rc != 0:
        raise SystemExit(f"PartCATSeg failed (exit {rc}); its output is above. "
                         f"Inputs kept in {work_dir}")
    if not os.path.exists(prefix + "_parts.json"):
        raise SystemExit(f"PartCATSeg exited 0 but wrote no {prefix}_parts.json")

    labels = np.array(Image.open(prefix + "_labels.png"))
    with open(prefix + "_parts.json") as f:
        result = json.load(f)
    return labels, result, name_of


def parts_from_labels(labels, result, name_of, object_masks, max_parts_per_object=5,
                      min_part_frac=PART_FRAC_MIN, verbose=True):
    """
    PartCATSeg's label map -> per-object part dicts, in full-frame coordinates.

    A part is accepted only if it belongs to the class PartCATSeg chose for THAT
    object. infer_image paints larger masks first and smaller ones over them, so
    where object masks overlap (GT `mask/` is amodal; SAM 3 masks can overlap
    too) one object's pixels can carry another object's part labels -- those go
    to the rest region instead of being attributed to the wrong object.
    Returns (parts, vocab) with vocab = {name: {"object", "parts", "object_top3"}}.
    """
    class_names = result["class_names"]
    owner = [c.split("'s", 1)[0].strip() for c in class_names]
    part_of = [c.split("'s", 1)[1].strip() for c in class_names]
    masks = dict(object_masks)
    parts, vocab = [], {}

    for rec in result["objects"]:
        name = name_of[rec["mask"]]
        om = masks[name]
        obj = rec.get("object", "")
        found = []
        if "skipped" not in rec:
            ks, counts = np.unique(labels[om], return_counts=True)
            for k, c in zip(ks.tolist(), counts.tolist()):
                if k == NO_PART or owner[k] != obj:
                    continue
                frac = c / om.sum()
                if frac >= min_part_frac:
                    found.append(dict(name=name, concept=part_of[k], score=None, frac=float(frac),
                                      mask=om & (labels == k), partcatseg_class=class_names[k]))
        found.sort(key=lambda d: -d["frac"])
        kept = found[:max_parts_per_object]
        parts += kept
        vocab[name] = dict(object=obj, parts=[d["concept"] for d in kept],
                           object_top3=rec.get("object_top3", []))
        if verbose:
            why = f" ({rec['skipped']})" if "skipped" in rec else ""
            print(f"  {name}: {obj or '?':<14} -> "
                  f"{[(d['concept'], round(d['frac'], 2)) for d in kept]}{why}", flush=True)
    return parts, vocab


def extract_part_masks_partcatseg(rgb, object_masks, work_dir, max_parts_per_object=5,
                                  min_part_frac=PART_FRAC_MIN, verbose=True, **run_kw):
    """PartCATSeg counterpart of part_common.extract_part_masks. Returns (parts, vocab)."""
    object_masks = [(n, m) for n, m in object_masks if m.any()]
    labels, result, name_of = run_partcatseg(rgb, object_masks, work_dir, verbose=verbose,
                                             **run_kw)
    return parts_from_labels(labels, result, name_of, object_masks,
                             max_parts_per_object=max_parts_per_object,
                             min_part_frac=min_part_frac, verbose=verbose)
