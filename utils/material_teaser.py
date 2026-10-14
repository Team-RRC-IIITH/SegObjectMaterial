"""
Part + material teaser: the fused scene point cloud coloured by predicted
material, from the SAME virtual camera and crop as utils/grasp_teaser.py, so
the two figures line up pixel for pixel.

    pixi run python utils/material_teaser.py --scene 000000 --tag _small \\
        --width 1600 --height 1600 --dist 0.95 --elev 62 --autocrop

Per point: if it is visible in the reference frame and lands on a predicted
PART, it takes that part's material (full colour); otherwise it takes its
object's BODY material (drawn lighter, so part structure stays visible).
Materials come from a part_material_image.py --save_masks run (--fill_rest),
matched to GraspClutter6D instances by mask IoU. The bin is drawn in grey.
CPU only; reads the dataset, writes results/grasps/<scene>/material_teaser*.png.
"""

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import utils.grasp_antipodal as G
import utils.grasp_teaser as T

# distinct, print-safe colours per FMD class (fixed, so every figure agrees)
MATERIAL_COLOURS = {
    "plastic": "#2f6fdc", "paper": "#f2a516", "metal": "#d7263d", "glass": "#17c3cf",
    "fabric": "#9b4dca", "water": "#1aaa6c", "wood": "#8a4b14", "stone": "#7d7468",
    "leather": "#c06a2b", "foliage": "#5cbf2a",
}
UNKNOWN = "#9a9a9a"


def rgb255(hex_):
    return np.array([int(hex_[i:i + 2], 16) for i in (1, 3, 5)], float)


def point_materials(o, info, cam, ref_fid, ref_depth):
    """(material per point, is_part per point) for one fused object."""
    n = len(o["P"])
    mats = np.array([info["material"]] * n, dtype=object)
    is_part = np.zeros(n, bool)
    if info["material"] is None or not info["parts"]:
        return mats, is_part
    uv, z = G.project(o["P"], cam, ref_fid)
    H, W = ref_depth.shape
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    vis = np.zeros(n, bool)
    vis[inside] = np.abs(ref_depth[vi[inside], ui[inside]] - z[inside]) < 0.01
    for mask, mat, _concept in info["parts"]:
        hit = vis & ~is_part
        hit[hit] = mask[vi[hit], ui[hit]]
        mats[hit] = mat
        is_part |= hit
    return mats, is_part


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--scene", default="000000")
    ap.add_argument("--ref_frame", type=int, default=1)
    ap.add_argument("--masks", default="results/partmaterial_vlm_3d/000000_000001_part_material_masks.npz")
    ap.add_argument("--body_lighten", type=float, default=0.35,
                    help="blend body (non-part) colour toward white by this much")
    # camera / framing: keep identical to the grasp teaser it pairs with
    ap.add_argument("--elev", type=float, default=58.0)
    ap.add_argument("--azim", type=float, default=-115.0)
    ap.add_argument("--dist", type=float, default=0.84)
    ap.add_argument("--width", type=int, default=2000)
    ap.add_argument("--height", type=int, default=1250)
    ap.add_argument("--autocrop", action="store_true")
    ap.add_argument("--keep_table", action="store_true")
    ap.add_argument("--bg_radius", type=float, default=0.45)
    ap.add_argument("--tag", default="")
    ap.add_argument("--output_dir", default="results/grasps")
    args = ap.parse_args()

    scene_dir = os.path.join(args.data_root, args.scene)
    out = os.path.join(args.output_dir, args.scene)
    os.makedirs(out, exist_ok=True)
    cam = json.load(open(f"{scene_dir}/scene_camera.json"))
    gt = json.load(open(f"{scene_dir}/scene_gt.json"))
    n_inst = len(gt[str(args.ref_frame)])
    frames = sorted(int(f) for f in cam if int(f) > 0 and int(f) % 4 in (1, 0))

    # identical fusion settings to grasp_teaser.py -> identical geometry and crop
    objs, bgP, bgC = G.fuse_objects(scene_dir, n_inst, frames, cam, erode=3, stride=2,
                                    voxel=0.0025, return_bg_rgb=True, bg_stride=3, bg_voxel=0.003)
    for o in objs:
        if o is not None:
            o["N"], o["curv"] = G.normals(o["P"], o["eye"])
    up = G.fit_up(bgP, np.array([G.camera(cam, f)[2] for f in frames]))
    infos = G.match_materials(scene_dir, args.ref_frame, n_inst, os.path.join(ROOT, args.masks))
    e = cam[str(args.ref_frame)]
    ref_depth = G.load_depth_meters(f"{scene_dir}/depth/{args.ref_frame:06d}.png", e.get("depth_scale", 1.0))

    colours, used, n_part = [], set(), 0
    for i, o in enumerate(objs):
        if o is None:
            continue
        mats, is_part = point_materials(o, infos[i], cam, args.ref_frame, ref_depth)
        c = np.array([rgb255(MATERIAL_COLOURS.get(m, UNKNOWN)) if m else rgb255(UNKNOWN) for m in mats])
        c[~is_part] = c[~is_part] * (1 - args.body_lighten) + 255 * args.body_lighten
        colours.append(c)
        used |= {m for m in mats if m}
        n_part += int(is_part.sum())
        parts = sorted({p[2] for p in infos[i]["parts"]})
        print(f"  object {i:2d} {infos[i]['name'][:26]:26s} body {infos[i]['material'] or '-':8s} "
              f"part points {int(is_part.sum()):5d}  parts {parts}")

    target, x, y, eye, R, fpx = T.virtual_camera(objs, up, args)
    near = T.background_mask(bgP, target, up, x, y, args)
    grey = bgC[near].astype(float).mean(1, keepdims=True)
    bg_col = np.repeat(grey * 0.55 + 255 * 0.45, 3, axis=1)          # light grey bin
    img, zb, _ = T.render_scene(objs, bgP[near], np.concatenate([bg_col] + colours), eye, target, R,
                                fpx, args)
    window = T.crop_window(zb, args)
    path = f"{out}/material_teaser{args.tag}.png"
    T.save_view(img, window, args, path)               # same canvas + window as the grasp teaser
    crop = plt.imread(path)[..., :3]
    legend_items = [Patch(color=MATERIAL_COLOURS[m], label=m) for m in sorted(used)]
    # legend as its own image, for composing a small figure
    fig = plt.figure(figsize=(len(legend_items) * 1.25, 0.45))
    fig.legend(handles=legend_items, loc="center", ncol=len(legend_items), frameon=False,
               fontsize=11, handlelength=1.2, columnspacing=1.0)
    fig.savefig(f"{out}/material_teaser{args.tag}_legend.png", dpi=300, bbox_inches="tight",
                transparent=True)
    plt.close(fig)
    # and one with the legend underneath
    h, w = crop.shape[:2]
    leg_px = int(0.06 * h)                                   # strip just tall enough for one row
    fig = plt.figure(figsize=(w / 100, (h + leg_px) / 100), dpi=100)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, leg_px / (h + leg_px), 1, h / (h + leg_px)]); ax.imshow(crop); ax.set_axis_off()
    fig.legend(handles=legend_items, loc="lower center", ncol=len(legend_items), frameon=False,
               fontsize=max(12, w // 70), handlelength=1.0, columnspacing=0.9)
    fig.savefig(f"{out}/material_teaser{args.tag}_with_legend.png", dpi=100)
    plt.close(fig)
    print(f"[material] {n_part} part points; materials shown: {sorted(used)}")
    print(f"wrote {path}, material_teaser{args.tag}_legend.png, material_teaser{args.tag}_with_legend.png")


if __name__ == "__main__":
    main()
