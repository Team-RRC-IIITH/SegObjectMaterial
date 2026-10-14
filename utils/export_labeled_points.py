"""
Per-point labels for a part+material point cloud, plus the frame's raw inputs.

part_material_pointcloud.py writes a .ply whose colour encodes only the
material, so a consumer cannot tell which object or part a point belongs to.
This rebuilds the same points -- same order, same depth filter -- from the
<stem>_masks.npz and writes them with integer labels, and copies the RGB, depth
and camera of that frame, so a results folder is self-contained.

    pixi run python utils/export_labeled_points.py \\
        --masks results/partmaterial_vlm_3d/000000_000001_part_material_masks.npz \\
        --ply   results/partmaterial_vlm_3d/000000_000001_part_material.ply

Writes next to the masks file:
    <stem>_points.npz   xyz, rgb, material_rgb, object_id, region_id, material_id, meta
    inputs/             rgb.png, depth.png, camera.json for that frame
and asserts that xyz matches the .ply point for point.
"""

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np
from PIL import Image

from utils.part_material_pointcloud import backproject, load_depth_meters


def read_ply_xyz(path):
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        n = int([l for l in header.split(b"\n") if l.startswith(b"element vertex")][0].split()[-1])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        v = np.frombuffer(f.read(n * dt.itemsize), dt)
    return np.stack([v["x"], v["y"], v["z"]], 1), np.stack([v["r"], v["g"], v["b"]], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--ply", default=None, help="the .ply to verify against (recommended)")
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--classes", default="config/FMD_material_classes.json")
    ap.add_argument("--min_depth", type=float, default=0.05)
    ap.add_argument("--max_depth", type=float, default=2.0)
    args = ap.parse_args()

    z = np.load(args.masks)
    meta = json.loads(str(z["meta"]))
    scene, fid = meta["scene"], meta["frame_id"]
    scene_dir = os.path.join(args.data_root, scene)
    cam = json.load(open(os.path.join(scene_dir, "scene_camera.json")))
    e = cam.get(fid) or cam[str(int(fid))]
    depth = load_depth_meters(os.path.join(scene_dir, "depth", f"{fid}.png"), e.get("depth_scale", 1.0))
    world = backproject(depth, e["cam_K"], e["cam_R_w2c"], e["cam_t_w2c"])
    rgb = np.asarray(Image.open(os.path.join(scene_dir, "rgb", f"{fid}.png")).convert("RGB"))
    valid = (depth > args.min_depth) & (depth < args.max_depth)

    classes = json.load(open(os.path.join(ROOT, args.classes)))["names"]
    obj_index = {n: k for k, n in enumerate(meta["objects"])}
    regions = meta["parts"]
    colours = {m: np.array(c, np.uint8) for m, c in meta["colors"].items()}
    xyz, col, mcol, oid, rid, mid = [], [], [], [], [], []
    # same order as part_material_pointcloud.py: every region (parts, then rest) in npz order
    for r, (reg, mask) in enumerate(zip(regions, z["part_masks"])):
        sel = mask & valid
        n = int(sel.sum())
        if n == 0:
            continue
        xyz.append(world[sel]); col.append(rgb[sel])
        mcol.append(np.tile(colours[reg["material"]], (n, 1)))
        oid.append(np.full(n, obj_index[reg["name"]], np.int16))
        rid.append(np.full(n, r, np.int16))
        mid.append(np.full(n, classes.index(reg["material"]), np.int16))
    xyz = np.concatenate(xyz).astype(np.float32)

    if args.ply:
        pxyz, pcol = read_ply_xyz(args.ply)
        assert pxyz.shape == xyz.shape, f"{len(xyz)} points vs {len(pxyz)} in the .ply"
        assert np.array_equal(pxyz, xyz), "point order/positions differ from the .ply"
        assert np.array_equal(pcol, np.concatenate(mcol)), "material colours differ from the .ply"
        print(f"[verify] {len(xyz):,} points identical to {os.path.basename(args.ply)} (xyz and colour)")

    R = np.asarray(e["cam_R_w2c"], float).reshape(3, 3)
    t = np.asarray(e["cam_t_w2c"], float) / 1000.0
    c2w = np.eye(4); c2w[:3, :3] = R; c2w[:3, 3] = t
    info = dict(
        scene=scene, frame_id=fid, units="metres", frame="GraspClutter6D world frame",
        classes=classes,
        objects=[dict(id=k, name=n, vlm_name=(meta.get("object_labels") or [""] * len(meta["objects"]))[k])
                 for k, n in enumerate(meta["objects"])],
        regions=[dict(id=r, object_id=obj_index[g["name"]], part=g["concept"], is_rest=bool(g.get("rest")),
                      material=g["material"], material_id=classes.index(g["material"]),
                      confidence=g["confidence"], part_score=g["score"])
                 for r, g in enumerate(regions)],
        camera=dict(K=np.asarray(e["cam_K"], float).reshape(3, 3).tolist(), cam_to_world=c2w.tolist(),
                    width=int(depth.shape[1]), height=int(depth.shape[0])),
    )
    stem = args.masks.replace("_masks.npz", "")
    out = stem + "_points.npz"
    np.savez_compressed(out, xyz=xyz, rgb=np.concatenate(col), material_rgb=np.concatenate(mcol),
                        object_id=np.concatenate(oid), region_id=np.concatenate(rid),
                        material_id=np.concatenate(mid), meta=json.dumps(info))

    inp = os.path.join(os.path.dirname(args.masks), "inputs")
    os.makedirs(inp, exist_ok=True)
    shutil.copyfile(os.path.join(scene_dir, "rgb", f"{fid}.png"), os.path.join(inp, "rgb.png"))
    shutil.copyfile(os.path.join(scene_dir, "depth", f"{fid}.png"), os.path.join(inp, "depth.png"))
    json.dump(dict(scene=scene, frame_id=fid, **e,
                   note="GraspClutter6D convention: cam_R_w2c / cam_t_w2c (t in mm) are used AS "
                        "camera-to-world; depth metres = png * depth_scale / 1000"),
              open(os.path.join(inp, "camera.json"), "w"), indent=1)
    print(f"wrote {out} and {inp}/ (rgb.png, depth.png, camera.json)")


if __name__ == "__main__":
    main()
