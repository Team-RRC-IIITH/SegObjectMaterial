"""
Part-level material POINT CLOUD from a single GraspClutter6D camera.

Same pipeline as utils/part_material_image.py, but each part mask is
back-projected through that frame's depth into world coordinates and coloured
by predicted material. One frame only -- no multi-view fusion, so no smearing
from stacking 52 views on top of each other.

    pixi run python utils/part_material_pointcloud.py --scene 000000

Or back-project masks a 2D run already produced (no models, CPU only):

    pixi run python utils/part_material_image.py ... --fill_rest --save_masks
    pixi run python utils/part_material_pointcloud.py --scene 000000 \
        --masks results/<dir>/000000_000001_part_material_masks.npz

GC6D conventions this relies on (all verified in the sibling project):
  * cam_R_w2c / cam_t_w2c are camera-TO-world despite the name -- used directly
    as c2w, no inversion (--invert_extrinsics is there only to test that claim).
  * depth is 16-bit PNG; metres = png * depth_scale / 1000, and depth_scale
    VARIES per frame (1.0 on slots 1/2, 0.1 on slots 3/0).
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import tomli
from PIL import Image

from utils.part_common import (DEFAULT_CONCEPTS, classify_parts,
                               detect_objects_sam3, extract_part_masks,
                               load_frame_objects, load_sam3,
                               release_cuda_memory)
from utils.part_partcatseg import (add_partcatseg_args, extract_part_masks_partcatseg,
                                   partcatseg_kwargs)
from utils.scene_paths import resolve_scene_path


def load_depth_meters(path, depth_scale):
    return (np.array(Image.open(path)).astype(np.float64) * depth_scale) / 1000.0


def backproject(depth_m, cam_K, cam_R, cam_t, invert=False):
    H, W = depth_m.shape
    K = np.asarray(cam_K, float).reshape(3, 3)
    R = np.asarray(cam_R, float).reshape(3, 3)
    t = np.asarray(cam_t, float).reshape(3) / 1000.0
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    pts = np.stack([(us - K[0, 2]) / K[0, 0] * depth_m,
                    (vs - K[1, 2]) / K[1, 1] * depth_m, depth_m], -1)
    if invert:                      # world-to-camera reading; wrong for GC6D
        return np.einsum("ij,hwj->hwi", R.T, pts - t[None, None, :]).astype(np.float32)
    return (np.einsum("ij,hwj->hwi", R, pts) + t[None, None, :]).astype(np.float32)


def write_ply(path, points, colors):
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v = np.empty(len(points), dtype=dt)
    v["x"], v["y"], v["z"] = points[:, 0], points[:, 1], points[:, 2]
    v["red"], v["green"], v["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {len(points)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 "end_header\n").encode("ascii"))
        f.write(v.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--scene", default="000000")
    ap.add_argument("--frame_id", default="000001")
    ap.add_argument("--depth_folder", default="depth")
    ap.add_argument("--camera_json", default="scene_camera.json")
    ap.add_argument("--config", default="config/fmd_config_latest_models.toml")
    ap.add_argument("--classes", default="config/FMD_material_classes.json")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--concepts", nargs="+", default=DEFAULT_CONCEPTS)
    ap.add_argument("--score_threshold", type=float, default=0.50)
    ap.add_argument("--max_parts", type=int, default=5)
    ap.add_argument("--min_depth", type=float, default=0.05)
    ap.add_argument("--max_depth", type=float, default=2.0)
    ap.add_argument("--voxel_size", type=float, default=0.0, help="metres; 0 disables")
    ap.add_argument("--invert_extrinsics", action="store_true")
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
    ap.add_argument("--part_source", choices=["fixed", "partcatseg"], default="fixed",
                    help="fixed = SAM 3 with --concepts; partcatseg = PartCATSeg parts. "
                         "(For Qwen3-VL-named parts, run part_material_image.py --save_masks "
                         "and pass --masks.)")
    ap.add_argument("--include_objects", dest="include_objects", action="store_true", default=True,
                    help="also emit each object's points in grey as context (default on)")
    ap.add_argument("--no_include_objects", dest="include_objects", action="store_false")
    ap.add_argument("--masks", default=None,
                    help="<stem>_masks.npz from part_material_image.py --save_masks: "
                         "back-project exactly those masks and labels. No model runs, no GPU, "
                         "and the cloud matches the 2D figure 1:1")
    ap.add_argument("--output_dir", default="results/partmaterial")
    add_partcatseg_args(ap)
    args = ap.parse_args()

    cfg = tomli.load(open(args.config, "rb"))
    os.makedirs(args.output_dir, exist_ok=True)
    scene_dir = os.path.join(args.data_root, args.scene)

    colors_fixed = None
    if args.masks:
        z = np.load(args.masks)
        meta = json.loads(str(z["meta"]))
        if (meta["scene"], meta["frame_id"]) != (args.scene, args.frame_id):
            raise SystemExit(f"--masks is scene {meta['scene']} frame {meta['frame_id']}, "
                             f"but --scene {args.scene} --frame_id {args.frame_id}")
        objs = list(zip(meta["objects"], z["object_masks"]))
        parts = [dict(p, mask=m) for p, m in zip(meta["parts"], z["part_masks"])]
        colors_fixed = {m: tuple(c) for m, c in meta["colors"].items()}
        print(f"[masks] {args.masks}: {len(objs)} objects, "
              f"{sum(not p.get('rest') for p in parts)} parts, "
              f"{sum(bool(p.get('rest')) for p in parts)} rest regions -- no models run")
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
    if not args.masks:
        print(f"scene {args.scene} frame {args.frame_id}: {len(objs)} GT objects")

    if args.masks:
        pass                    # parts (and rest regions) came from the .npz
    elif args.level == "part" and args.part_source == "partcatseg":
        models = None           # PartCATSeg runs in its own process; drop SAM 3 first
        release_cuda_memory()
        parts, _ = extract_part_masks_partcatseg(
            rgb, objs, max_parts_per_object=args.max_parts,
            work_dir=args.partcatseg_dir or os.path.join(args.output_dir, "partcatseg",
                                                         f"{args.scene}_{args.frame_id}"),
            **partcatseg_kwargs(args))
        if not parts:
            raise SystemExit("PartCATSeg kept no parts -- lower --partcatseg_min_score "
                             "or --partcatseg_min_part_frac")
    elif args.level == "part":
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
    if not args.masks and models is not None:
        models = None          # the tuple is the last reference -- drop it
        release_cuda_memory()
        print("[parts] SAM 3 released", flush=True)
    if not args.masks:
        parts, _ = classify_parts(rgb, parts, dict(
            vision_dim=cfg["model"]["vision_dim"], language_dim=cfg["model"]["language_dim"],
            num_classes=cfg["model"]["num_classes"],
            checkpoint=args.ckpt or cfg["inference"]["checkpoint_path"],
            classes_json=args.classes))

    cam = json.load(open(resolve_scene_path(scene_dir, args.camera_json, "--camera_json")))
    entry = cam.get(args.frame_id) or cam[str(int(args.frame_id)) if args.frame_id.isdigit() else args.frame_id]
    depth_dir = resolve_scene_path(scene_dir, args.depth_folder, "--depth_folder")
    depth = load_depth_meters(os.path.join(depth_dir, f"{args.frame_id}.png"),
                              entry.get("depth_scale", 1.0))
    world = backproject(depth, entry["cam_K"], entry["cam_R_w2c"], entry["cam_t_w2c"],
                        invert=args.invert_extrinsics)
    valid_depth = (depth > args.min_depth) & (depth < args.max_depth)

    mats = sorted({p["material"] for p in parts})
    cmap = colors_fixed or {m: tuple(int(c * 255) for c in plt.get_cmap("tab10")(i % 10)[:3])
                            for i, m in enumerate(mats)}

    pts, cols, report = [], [], []
    n_obj_pts = 0

    # Object geometry in grey first, so the cloud shows the scene the parts sit
    # in rather than five disconnected slivers floating in space.
    if args.include_objects:
        part_union = np.zeros_like(valid_depth)
        for p in parts:
            part_union |= p["mask"]
        for name, om in objs:
            sel = om & valid_depth & ~part_union
            if not sel.any():
                continue
            xyz = world[sel]
            if args.voxel_size > 0:
                keys = np.floor(xyz / args.voxel_size).astype(np.int64)
                _, idx = np.unique(keys, axis=0, return_index=True)
                xyz = xyz[idx]
            pts.append(xyz)
            cols.append(np.tile(np.array([150, 150, 150], np.uint8), (len(xyz), 1)))
            n_obj_pts += len(xyz)
        print(f"  [context] {n_obj_pts} object points in grey from {len(objs)} objects"
              + ("  (none: every object pixel has a part or rest label)" if n_obj_pts == 0 else ""))
    for p in parts:
        sel = p["mask"] & valid_depth
        n = int(sel.sum())
        if n == 0:
            print(f"  [skip] {p['name']} {p['concept']}: no valid depth"); continue
        xyz = world[sel]
        if args.voxel_size > 0:   # per part, so a voxel never merges two parts
            keys = np.floor(xyz / args.voxel_size).astype(np.int64)
            _, idx = np.unique(keys, axis=0, return_index=True)
            xyz = xyz[idx]
        pts.append(xyz)
        cols.append(np.tile(np.array(cmap[p["material"]], np.uint8), (len(xyz), 1)))
        report.append(dict(object=p["name"], part=p["concept"], material=p["material"],
                           rest=bool(p.get("rest")),
                           confidence=p["confidence"], part_score=p["score"],
                           points=int(len(xyz))))
        print(f"  {p['name']} {p['concept']:<13} -> {p['material']:<9} "
              f"({p['confidence']:.2f})  {len(xyz)} pts")

    if not pts:
        raise SystemExit("No part produced any valid-depth points.")
    points = np.concatenate(pts).astype(np.float32)
    colors = np.concatenate(cols).astype(np.uint8)

    stem = f"{args.scene}_{args.frame_id}_part_material"
    ply = os.path.join(args.output_dir, stem + ".ply")
    write_ply(ply, points, colors)
    legend = os.path.join(args.output_dir, stem + "_legend.json")
    json.dump(dict(colors={**{m: list(cmap[m]) for m in mats},
                           **({"<object context>": [150, 150, 150]}
                              if args.include_objects and n_obj_pts else {})},
                   parts=report,
                   frame=args.frame_id, scene=args.scene,
                   camera_slot=int(args.frame_id) % 4 if args.frame_id.isdigit() else None),
              open(legend, "w"), indent=1, default=float)
    print(f"\nwrote {len(points)} points to {ply}\nwrote {legend}")


if __name__ == "__main__":
    main()
