"""Synthetic stand-ins for the things CI cannot have: feature caches and configs."""

import os
import subprocess
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def make_feature_cache(cache_dir, n_classes=3, images_per_class=20, crops_per_image=2,
                       vision_dim=32, language_dim=16, separation=3.0, seed=0):
    """
    Write a cache in serialize_dataset_feature's layout:
        <image>__<qualifier>_{vision,language,label}.pt
    Features are class-dependent Gaussians, so a working head can learn them.
    The "__" prefix is the source-image group, as in the real caches.
    """
    g = torch.Generator().manual_seed(seed)
    v_means = torch.randn(n_classes, vision_dim, generator=g) * separation
    l_means = torch.randn(n_classes, language_dim, generator=g) * separation
    os.makedirs(cache_dir, exist_ok=True)
    for c in range(n_classes):
        for i in range(images_per_class):
            for k in range(crops_per_image):
                sid = f"img{c:02d}{i:03d}__class{c}__inst{k}"
                v = v_means[c] + 0.5 * torch.randn(vision_dim, generator=g)
                t = l_means[c] + 0.5 * torch.randn(language_dim, generator=g)
                torch.save(v, os.path.join(cache_dir, f"{sid}_vision.pt"))
                torch.save(t, os.path.join(cache_dir, f"{sid}_language.pt"))
                torch.save(torch.tensor(c), os.path.join(cache_dir, f"{sid}_label.pt"))
    return n_classes * images_per_class * crops_per_image


def write_train_config(path, tmp, cache_dir, fusion, num_classes, vision_dim=32, language_dim=16,
                       epochs=3, extra_training="", extra_model=""):
    """A minimal config with every key train_latest_models.py / evaluate.py read."""
    tmp = str(tmp)
    with open(path, "w") as f:
        f.write(f"""[data]
dataset_type = "FMD"
tensor_cache_dir = "{cache_dir}"

[model]
fusion = "{fusion}"
vision_dim = {vision_dim}
language_dim = {language_dim}
num_classes = {num_classes}
{extra_model}

[training]
batch_size = 8
learning_rate = 1e-3
epochs = {epochs}
train_ratio = 0.8
val_ratio = 0.2
tensorboard_log_dir = "{tmp}/runs_{fusion}"
{extra_training}

[inference]
checkpoint_path = "{tmp}/ckpt_{fusion}.pth"

[logging]
wandb_project = "ci"
wandb_run_name = "ci-{fusion}"
""")
    return path


def run(args, cwd=ROOT, timeout=900):
    """Run a repo script as CI would; return stdout+stderr, fail loudly on error."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled",
               HF_HUB_OFFLINE="1", MPLBACKEND="Agg", PYTHONPATH=ROOT)
    p = subprocess.run([sys.executable, *args], cwd=cwd, env=env, timeout=timeout,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise AssertionError(f"{' '.join(args)} exited {p.returncode}:\n{p.stdout[-4000:]}")
    return p.stdout
