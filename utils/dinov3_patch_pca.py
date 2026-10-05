"""
Visualise DINOv3 patch embeddings with PCA.

    pixi run python utils/dinov3_patch_pca.py --scenes 000000 000001 000003

Each patch token (1024-d) is projected onto its top-3 principal components and
shown as RGB, so patches DINOv3 considers similar get similar colours.

PCA is fitted JOINTLY across all scenes, so a colour means the same thing in
every image -- fit per image and the same object can come out a different hue
in each, which makes cross-scene comparison meaningless.

Panels: RGB (with query marker) | PCA of all patches | PCA of foreground patches
only | cosine similarity of every patch to one query patch.

Token layout: DINOv3 ViT-L/16 emits [CLS, 4 register tokens, patches...]. Patch
tokens are taken as the LAST grid_h*grid_w tokens, which is robust to the
register count rather than hardcoding an offset.
"""

import argparse
import glob
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from torchvision.transforms import v2


def patch_features(model, img, size, device):
    W, H = size
    tf = v2.Compose([v2.ToImage(), v2.Resize((H, W), antialias=True),
                     v2.ToDtype(torch.float32, scale=True),
                     v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    x = tf(img).unsqueeze(0).to(device)
    gh, gw = H // 16, W // 16
    with torch.no_grad():
        h = model(pixel_values=x).last_hidden_state[0]
    f = h[-gh * gw:].float().cpu().numpy()          # patches are the trailing tokens
    return f.reshape(gh, gw, -1)


def mask_to_grid(mask, gh, gw):
    """A patch is foreground when most of its pixels are."""
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize((gw, gh), Image.BILINEAR)
    return np.array(m) > 127


def to_rgb(proj, lo, hi):
    return np.clip((proj - lo) / np.maximum(hi - lo, 1e-6), 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--scenes", nargs="+", default=["000000", "000001", "000003"])
    ap.add_argument("--frame_id", default="000001")
    ap.add_argument("--model", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    ap.add_argument("--width", type=int, default=1536, help="multiple of 16")
    ap.add_argument("--height", type=int, default=864, help="multiple of 16")
    ap.add_argument("--fg_dir", default="results/sam3_vs_gt/binary",
                    help="where <scene>_<frame>_sam3_fg.png live (from compare_sam3_gt.py)")
    ap.add_argument("--output_dir", default="results/dinov3_pca")
    args = ap.parse_args()
    assert args.width % 16 == 0 and args.height % 16 == 0, "size must be a multiple of 16"
    os.makedirs(args.output_dir, exist_ok=True)

    from transformers import AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(args.model).to(dev).eval()
    gh, gw = args.height // 16, args.width // 16
    print(f"DINOv3 on {dev}; input {args.width}x{args.height} -> {gw}x{gh} = {gw*gh} patches")

    data = []
    for sc in args.scenes:
        sd = os.path.join(args.data_root, sc)
        rgb = Image.open(f"{sd}/rgb/{args.frame_id}.png").convert("RGB")
        feats = patch_features(model, rgb, (args.width, args.height), dev)
        feats = feats / np.linalg.norm(feats, axis=-1, keepdims=True)

        fgp = os.path.join(args.fg_dir, f"{sc}_{args.frame_id}_sam3_fg.png")
        if os.path.exists(fgp):
            fg = np.array(Image.open(fgp)) > 127; fg_src = "SAM 3"
        else:                                   # fall back to GT visible masks
            fg = np.zeros((rgb.size[1], rgb.size[0]), bool)
            for f in glob.glob(f"{sd}/mask_visib/{args.frame_id}_*.png"):
                fg |= np.array(Image.open(f).convert("L")) > 127
            fg_src = "GT"

        # query = centroid of the largest visible GT object
        best, q = 0, None
        for f in glob.glob(f"{sd}/mask_visib/{args.frame_id}_*.png"):
            m = np.array(Image.open(f).convert("L")) > 127
            if m.sum() > best:
                best = m.sum(); ys, xs = np.where(m); q = (ys.mean(), xs.mean())
        qy = int(q[0] / rgb.size[1] * gh); qx = int(q[1] / rgb.size[0] * gw)

        data.append(dict(sc=sc, rgb=rgb, f=feats, fg=mask_to_grid(fg, gh, gw),
                         fg_src=fg_src, q=(qy, qx)))
        np.savez_compressed(os.path.join(args.output_dir, f"{sc}_{args.frame_id}_patch_feats.npz"),
                            feats=feats.astype(np.float16), fg=data[-1]["fg"])
        print(f"  {sc}: {data[-1]['fg'].sum()} / {gh*gw} foreground patches ({fg_src})")

    # ---- joint PCA over all scenes ----
    allf = np.concatenate([d["f"].reshape(-1, d["f"].shape[-1]) for d in data])
    pca_all = PCA(3).fit(allf)
    proj_all = [pca_all.transform(d["f"].reshape(-1, allf.shape[1])).reshape(gh, gw, 3) for d in data]
    lo_a = np.percentile(np.concatenate([p.reshape(-1, 3) for p in proj_all]), 1, 0)
    hi_a = np.percentile(np.concatenate([p.reshape(-1, 3) for p in proj_all]), 99, 0)

    fgf = np.concatenate([d["f"][d["fg"]] for d in data])
    pca_fg = PCA(3).fit(fgf)
    proj_fg = [pca_fg.transform(d["f"].reshape(-1, allf.shape[1])).reshape(gh, gw, 3) for d in data]
    lo_f = np.percentile(fgf @ pca_fg.components_.T - (pca_fg.mean_ @ pca_fg.components_.T), 1, 0)
    hi_f = np.percentile(fgf @ pca_fg.components_.T - (pca_fg.mean_ @ pca_fg.components_.T), 99, 0)
    print(f"  joint PCA explained variance: all {pca_all.explained_variance_ratio_.round(3)}, "
          f"fg {pca_fg.explained_variance_ratio_.round(3)}")

    ext = None
    rows = []
    for d, pa, pf in zip(data, proj_all, proj_fg):
        W, H = d["rgb"].size; ext = (0, W, H, 0)
        img_all = to_rgb(pa, lo_a, hi_a)
        img_fg = to_rgb(pf, lo_f, hi_f); img_fg[~d["fg"]] = 0
        qv = d["f"][d["q"]]
        sim = d["f"] @ qv
        rows.append((d, img_all, img_fg, sim))
        for name, im in [("pca_all", img_all), ("pca_fg", img_fg)]:
            Image.fromarray((im * 255).astype(np.uint8)).resize((W, H), Image.NEAREST).save(
                os.path.join(args.output_dir, f"{d['sc']}_{args.frame_id}_{name}.png"))

    def panel(ax, d, img_all, img_fg, sim, small=False):
        W, H = d["rgb"].size
        qy, qx = d["q"]; px, py = (qx + 0.5) / gw * W, (qy + 0.5) / gh * H
        ax[0].imshow(d["rgb"]); ax[0].plot(px, py, "*", ms=16, mec="black", mfc="yellow")
        ax[0].set_title(f"scene {d['sc']} · RGB  (★ = query patch)", fontsize=11)
        ax[1].imshow(img_all, extent=ext, interpolation="nearest")
        ax[1].set_title("PCA — all patches", fontsize=11)
        ax[2].imshow(img_fg, extent=ext, interpolation="nearest")
        ax[2].set_title(f"PCA — foreground only ({d['fg_src']} mask)", fontsize=11)
        im = ax[3].imshow(sim, extent=ext, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax[3].plot(px, py, "*", ms=16, mec="black", mfc="yellow")
        ax[3].set_title("cosine similarity to ★", fontsize=11)
        for a in ax: a.set_xticks([]); a.set_yticks([])
        return im

    for d, ia, ifg, sim in rows:
        fig, ax = plt.subplots(1, 4, figsize=(30, 5.4))
        im = panel(ax, d, ia, ifg, sim)
        fig.colorbar(im, ax=ax[3], fraction=0.025)
        fig.suptitle(f"DINOv3 ViT-L/16 patch embeddings · {gw}x{gh} patches · joint PCA across "
                     f"{len(data)} scenes (colours comparable between images)", fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f"{d['sc']}_{args.frame_id}_dinov3_pca.png"),
                    dpi=85, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(len(rows), 4, figsize=(30, 5.4 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (d, ia, ifg, sim) in enumerate(rows):
        panel(axes[r], d, ia, ifg, sim)
    fig.suptitle(f"DINOv3 ViT-L/16 patch embeddings — joint PCA across scenes · "
                 f"explained var (fg) {pca_fg.explained_variance_ratio_.sum():.2f}", fontsize=15)
    plt.tight_layout()
    out = os.path.join(args.output_dir, f"all_scenes_{args.frame_id}_dinov3_pca.png")
    plt.savefig(out, dpi=75, bbox_inches="tight")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
