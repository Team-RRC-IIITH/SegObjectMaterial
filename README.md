# SegObjectMaterial
Material segmentation using foundation models, for robotic grasping.
The end goal is a **part and material-segmented point cloud of cluttered tabletop scenes**.

## Architecture
![image](./assests/arch_v5.png)

*Full pipeline — data, serialization, training, inference. For the inference-only
part+material flow, see [section 6](#6-part-level-material-sam-3).*

A frozen **vision stream** and a frozen **language stream** each embed an object,
and a small trainable **fusion head** classifies the material:

```
image + object mask
        │
        ├── vision stream ── crop to object bbox → mask background → DINO ── f_vis
        │
        └── language stream ─ bbox-grounded prompt → VLM caption → text encoder ── f_txt
                                             │
                                    fusion head (trainable) → material class
```

Only the fusion head is trained. Both backbones are frozen, so their embeddings are
**pre-computed once to disk** ("serialization") and training just reads tensors.

> [!WARNING]
> Set these before anything downloads a checkpoint — `/` on this server is full,
> and a stray download to `~/.cache` breaks every user on the box.
> ```
> export TORCH_HOME=/scratch2/soumo_roy/.cache/torch
> export PIXI_CACHE_DIR=/scratch2/soumo_roy/.cache/pixi
> export HF_HOME=/scratch2/soumo_roy/.cache/huggingface
> export TMPDIR=/scratch2/soumo_roy/tmp
> ```

---

## Which pipeline / which config

There are **two** model generations, and they are not interchangeable — their feature
dimensions differ, so mixing them raises a dimension-mismatch error in the fusion head.

| | **base pipeline** (works today) | **latest-models pipeline** |
|---|---|---|
| vision | DINOv2 ViT-B/14 → **768** | DINOv3 ViT-L/16 → **1024** |
| language | Qwen2.5-VL → CLIP text → **768** | Qwen3-VL → SigLIP2 → **768** |
| streams | `src/vision_stream.py`, `src/language_stream.py` | `src/*_latest_models.py` |
| serialize | `run_serialization.py` (DMS), `run_serialization_FMD.py` (FMD) | `run_serialization_latest_models.py` (DMS), `run_serialization_FMD_latest_models.py` (FMD) |
| train | `train.py` (raw/original) or `train_latest_models.py` | `train_latest_models.py` |
| config | `config/config_dinov2_clip.toml` (DMS), `config/fmd_config.toml` (FMD) | `config/config.toml` (DMS), `config/fmd_config_latest_models.toml` (FMD) |

**One config per (dataset, encoders, fusion head, recipe).** Each config names its own
checkpoint, TensorBoard dir and W&B run, so training one head can never overwrite
another. The head is chosen by `[model] fusion` in the config.

| dataset | encoders | head | recipe | config | checkpoint |
|---|---|---|---|---|---|
| DMS | DINOv2-CLIP | MLP (paper) | baseline | `config_dinov2_clip_mlp.toml` | `best_model_dms_dinov2_clip_mlp.pth` |
| DMS | DINOv2-CLIP | gated | baseline | `config_dinov2_clip.toml` | `best_model_dinov2_clip.pth` |
| DMS | DINOv3-SigLIP2 | MLP | baseline | `config_latest_models_mlp.toml` | `best_model_dms_latest_mlp.pth` |
| DMS | DINOv3-SigLIP2 | gated | baseline | `config.toml` | `best_model_SigLIP_DINOv3.pth` |
| DMS | DINOv3-SigLIP2 | LMF | baseline | `config_latest_models_lmf.toml` | `best_model_dms_latest_lmf.pth` |
| DMS | DINOv3-SigLIP2 | gated | regularised | `config_latest_models_gated_reg.toml` | `best_model_dms_latest_gated_reg.pth` |
| DMS | DINOv3-SigLIP2 | LMF | regularised | `config_latest_models_lmf_reg.toml` | `best_model_dms_latest_lmf_reg.pth` |
| FMD | DINOv2-CLIP | MLP (paper) | baseline | `fmd_config_dinov2_clip_mlp.toml` | `best_model_fmd_dinov2_clip_mlp.pth` |
| FMD | DINOv2-CLIP | gated | baseline | `fmd_config.toml` | `best_model_fmd.pth` |
| FMD | DINOv3-SigLIP2 | MLP | baseline | `fmd_config_latest_models_mlp.toml` | `best_model_fmd_latest_mlp.pth` |
| FMD | DINOv3-SigLIP2 | gated | baseline | `fmd_config_latest_models.toml` | `best_model_fmd_latest.pth` |
| FMD | DINOv3-SigLIP2 | LMF | baseline | `fmd_config_latest_models_lmf.toml` | `best_model_fmd_latest_lmf.pth` |

All configs of one encoder pair share one feature cache — the head does not change
the cached features, so a new head never needs re-serialization.

> [!NOTE]
> The **original-paper DINOv2-CLIP + MLP** checkpoints (`best_model.pth`,
> `best_model_v2.pth`, July–Aug 2026) were trained on a cache that no longer exists,
> with no held-out split recorded, so they cannot be evaluated without train/test
> leakage. The `*_dinov2_clip_mlp` configs retrain the same MLP head on the current
> cache — use those for the paper baseline.

> [!NOTE]
> `transformers` was upgraded **4.49.0 → 5.16.1** (`pixi.toml` now says `>=4.57`)
> because Qwen3-VL, DINOv3 and SigLIP2 do not exist in 4.49. `torch` was unaffected
> (still 2.5.1 / cu12.1) and the base pipeline still works. Pre-upgrade backups are
> in `scratchpad/pixi.{toml,lock}.bak-preTransformers-*` — to roll back, copy them
> back and run `pixi install`.
>
> Always `export PIXI_CACHE_DIR=/scratch2/soumo_roy/.cache/pixi` before any pixi
> command: `/` is 100% full with ~5 GB free, and pixi's default cache lives there.
> Never use bare `pip` in this env.

---

## 1. Serialization (pre-compute features)

Required before training — the fusion head cannot train on raw images.
Caches the language embeddings too, so it takes a while. Run it in `tmux`.

All four scripts are thin wrappers over `utils/serialization_job.py`; each one
just declares its dataset class, its stream pair, and the dims those streams
emit. **The declared dims are checked against the config before any model
loads**, so pointing a script at the wrong config fails in a second rather than
after hours of caching at the wrong width:

```
Config declares vision_dim=768, but src.vision_stream_latest_models emits 1024.
The cache would be written at 1024-d and training would then fail its dimension check.
```

Each (dataset x pipeline) pair writes to its **own** cache directory — a 768-d
and a 1024-d cache are not interchangeable.

```bash
# cloning along with the PartCatSeg portion
git clone --recurse-submodules https://github.com/Team-RRC-IIITH/SegObjectMaterial.git

tmux new -s Segmaterial

# Apple DMS, base pipeline
pixi run python run_serialization.py --config config/config_dinov2_clip.toml

# FMD, base pipeline
pixi run python run_serialization_FMD.py --config config/fmd_config.toml

# Apple DMS, latest-models pipeline
pixi run python run_serialization_latest_models.py --config config/config.toml

# FMD, latest-models pipeline
pixi run python run_serialization_FMD_latest_models.py --config config/fmd_config_latest_models.toml

# detach: Ctrl+b then d      reattach: tmux attach -t Segmaterial      scroll: Ctrl+b then [
```

Writes one `<sample_id>_{vision,language,label}.pt` triplet per object instance into
`tensor_cache_dir`. It **skips triplets that already exist**, so a killed job resumes
where it stopped — just rerun the same command. Writes go through a temp file +
atomic rename, so an interrupted run cannot leave a half-written tensor that would
later be skipped as "done" and then fail training as a corrupt feature.

**Sample ids** are `<source-image>__class<label>__inst<component>`. Everything before
the first `__` names the source image, which is what the train/val split groups on.

### How big will the cache be? (measured on 400 real DMS masks)

DMS is a *dense* annotation, so one material class in one image shatters into many
fragments — **7.5 components per (image, class) on average, up to 202**, and **69% of
them are under 0.1% of the frame**. Keeping all of them is the difference between a
manageable job and a week-long one, so the floor is configurable in `[data]`:

| `min_instance_area` | DMS samples | disk | vs. old per-(image,class) scheme |
|---|---|---|---|
| 30 (keep nearly all) | 2,451,000 | 47 GB | 7.5× |
| 500 | 1,172,000 | 22 GB | 3.6× |
| **1000 (default)** | **874,000** | **17 GB** | **2.7×** |
| 2000 | 626,000 | 12 GB | 1.9× |
| 5000 | 390,000 | 7 GB | 1.2× |
| *(old scheme, for reference)* | *325,000* | *6 GB* | *1.0×* |

Adding `max_instances_per_class = 3` caps the long tail: with `min_instance_area = 1000`
that gives ~552,000 samples / 10.5 GB.

Disk is **~20 KiB per sample** (three files, each rounded up to a 4 KiB block — the
tensors themselves are only ~10 KB). Note the file *count*: 874k samples is 2.6M files.

**Time, not disk, is the real cost** — every sample is one VLM generation. Watch the
`it/s` on the tqdm bar for the first few hundred samples and multiply; at ~20 samples/s
the default setting is a few hours, at ~5 samples/s it is closer to two days. Lower
`min_instance_area` multiplies that directly. FMD is unaffected (one object per image,
~1000 samples, ~20 MB).

### Multi-GPU serialization

```bash
tmux new -s Segmaterial_caching
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 \
    run_serialization_multi_gpu.py --config config/config_dinov2_clip.toml
```
Check free GPUs with `nvitop` first. `--nproc_per_node` must match the GPU count;
`CUDA_VISIBLE_DEVICES=0,1,2` remaps physical GPUs to local ranks 0/1/2.

To move a dataset to another server: `rsync -avz /path/to/dataset user@host:/path/`

---

## 2. Train

```bash
tmux new -s Segmaterial_train

# the head comes from the config's [model] fusion -- pick the config, not a flag
pixi run python train_latest_models.py --config config/config.toml                     # gated
pixi run python train_latest_models.py --config config/config_latest_models_mlp.toml   # concat+MLP
pixi run python train_latest_models.py --config config/config_latest_models_lmf.toml   # LMF

# plain CE instead of symmetric CE, for ablations
pixi run python train_latest_models.py --config config/config.toml --loss ce
```

| flag | options | default |
|---|---|---|
| `--fusion` | `gated`, `mlp`, `lmf` — optional; must agree with the config's `[model] fusion` or the run stops (so a checkpoint can never hold the wrong head) | from config |
| `--loss` | `sce` (symmetric CE + class weights), `weighted_ce`, `ce` | `sce` |
| `--seed` | split / reproducibility seed | `42` |
| `--resume` | continue an interrupted run | off |

Three files are written next to `inference.checkpoint_path`:

* `best_model_*.pth` — best-val-loss weights (what inference/eval load)
* `*.resume.pth` — rolling state written **every** epoch: weights, **optimizer state**,
  epoch, step, best-so-far. `--resume` picks it up. Restoring the optimizer matters —
  reloading weights alone resets AdamW's moments and visibly disturbs the loss curve.
* `*.split.json` — which source images were held out, so `evaluate.py` scores exactly
  the held-out set rather than re-deriving a split that might not match

```bash
# killed at epoch 12 of 50? just add --resume
pixi run python train_latest_models.py --config config/config_dinov2_clip.toml --resume
```

Startup also prints the trainable parameter count and its memory cost. Expect a small
number (~0.2–2 M params, a few MiB): the trainable part is an MLP over cached
embeddings. **Training is not the VRAM-hungry stage — serialization is**, because that
is where the 7B VLM runs.

`train.py` is kept as the **original untouched script** (plain CE, `random_split`,
concat+MLP) for reference. New work should use `train_latest_models.py`.

Model hyperparameters live in the config's `[training]` block:
```toml
batch_size = 32
learning_rate = 5e-5
epochs = 50
train_ratio = 0.8
val_ratio = 0.2
```

### Fusion heads

All three train on the same cached embeddings and are selected with `[model] fusion`.
Every evaluation/inference script detects the head from the checkpoint itself.

| `fusion` | head | params (DMS, DINOv3-SigLIP2) |
|---|---|---|
| `mlp` | concatenate both embeddings → 2-layer MLP (the original paper's head) | 1.07 M |
| `gated` | Gated Multimodal Unit: per-dimension gate decides how much of each stream to keep | 1.99 M |
| `lmf` | Low-rank Multimodal Fusion (Liu et al. 2018): low-rank factorisation of the vision ⊗ language outer product, so it models multiplicative cross-modal interactions | 1.92 M |

LMF is sized to match the gated head, so comparing the two compares the fusion
operator rather than model size. Its options, in `[model]`:

```toml
fusion = "lmf"
lmf_rank = 4             # low-rank factors
lmf_hidden = 256         # fused dimension
modality_dropout = 0.0   # fraction of training samples with one stream zeroed (try 0.2)
```

### Regularisation, LR schedule, early stopping

Optional `[training]` keys. Leaving them out reproduces the original recipe exactly.

| key | meaning | default |
|---|---|---|
| `weight_decay` | AdamW weight decay | `1e-4` |
| `lr_schedule` | `"constant"` or `"cosine"` (stepped per epoch over `epochs`) | `"constant"` |
| `min_lr` | cosine floor | `0` |
| `early_stopping_patience` | stop after N epochs without val-loss improvement; `0` = off | `0` |

The `*_reg.toml` configs use `weight_decay = 1e-2`, cosine LR, `min_lr = 1e-6` and
patience 8 (LMF also `modality_dropout = 0.2`). On DMS the baseline recipe overfits —
validation loss bottoms out at epoch 13–15 and then rises while training accuracy
keeps climbing — and the regularised recipe removes that, stopping at ~26 epochs:

![training curves](./assests/training_curves_dms.png)

It does **not** raise the evaluation numbers, because the best-val-loss checkpoint is
already saved before overfitting sets in; the practical gain is half the training
time. `--resume` restores the schedule and the early-stopping counter, and continues
correctly even if `epochs` was increased in between.

Plot any set of runs side by side (train vs val loss/accuracy, best epoch marked):
```bash
pixi run python utils/plot_training_curves.py --title DMS \
    --runs gated=runs/dms_dinov3_siglip2 lmf=runs/dms_dinov3_siglip2_lmf \
    --out results/training_curves/DMS.png
```

---

## 3. Evaluate

```bash
pixi run python evaluate.py \
    --config config/fmd_config.toml \
    --cache_dir /scratch2/soumo_roy/SegObjectMaterial/fmd_cache_dir_grounded \
    --classes config/FMD_material_classes.json
```

The checkpoint is the one named by the config, and its head type is **read from the
checkpoint** — no `--fusion` needed (`--fusion mlp|gated|lmf` only to assert it).

Outputs to `--output_dir` (default `results/`), named after the **config** so
evaluating one head never overwrites another's results:
* per-class accuracy / IoU table, with classes absent from the split marked `(absent)`
  rather than reported as a real 0.00
* `<dataset>_<config>_confusion_matrix.png` — row-normalised heatmap showing which
  materials get confused for which
* `<dataset>_<config>_metrics.json` — e.g. `DMS_config_latest_models_lmf_metrics.json`

`--dataset_name` defaults to the config's dataset (DMS / FMD); `--output_name`
overrides the file stem.

Metric definitions (what the terminal prints):
* per-class **Acc** = TP / (TP + FN); per-class **IoU** = TP / (TP + FP + FN)
* **mAcc** = mean Acc over classes present in the eval split
* **mIoU** = mean IoU over classes present **or predicted** — a class absent from the
  split that the model still predicts counts as IoU 0

```
==================================================
Evaluation Results on FMD
==================================================
Overall mIoU: 0.9704
Overall mAcc: 0.9842
Formatted Output (mIoU|mAcc): 0.97|0.98
```

`--split_mode` selects how the eval set is chosen: `auto` (default — prefer the
checkpoint's split manifest), `stratified_group`, or `random` (reproduces the raw
`train.py` split, for checkpoints trained by it).

### Results

All heads on each dataset are scored on the **same held-out images** (the split files
are identical): DMS 8,262 images → 186,231 object samples, FMD 200 images.

| dataset | encoders | head | recipe | mIoU | mAcc | overall acc |
|---|---|---|---|---|---|---|
| DMS | DINOv2-CLIP | MLP (paper) | baseline | **0.4744** | **0.6672** | 74.9% |
| DMS | DINOv2-CLIP | gated | baseline | 0.4543 | 0.6373 | 74.7% |
| DMS | DINOv3-SigLIP2 | MLP | baseline | 0.4592 | 0.6453 | 75.3% |
| DMS | DINOv3-SigLIP2 | gated | baseline | 0.4630 | 0.6386 | **76.0%** |
| DMS | DINOv3-SigLIP2 | LMF | baseline | 0.4407 | 0.6181 | 74.9% |
| DMS | DINOv3-SigLIP2 | gated | regularised | 0.4606 | 0.6403 | 75.9% |
| DMS | DINOv3-SigLIP2 | LMF | regularised | 0.4453 | 0.6135 | 74.6% |
| FMD | DINOv2-CLIP | MLP (paper) | baseline | 0.9612 | 0.9802 | 98.0% |
| FMD | DINOv2-CLIP | gated | baseline | 0.9234 | 0.9599 | 96.0% |
| FMD | DINOv3-SigLIP2 | MLP | baseline | 0.9519 | 0.9747 | 97.5% |
| FMD | DINOv3-SigLIP2 | gated | baseline | 0.9707 | 0.9850 | 98.5% |
| FMD | DINOv3-SigLIP2 | LMF | baseline | **0.9805** | **0.9900** | **99.0%** |

How to read it:
* **Every row is one training run** (no repeated seeds yet). The gated head trained
  with the two recipes differs by 0.24 mIoU points, so treat gaps under ~0.5 points
  as noise until seeds are repeated.
* **FMD is saturated**: one image is 0.5% accuracy, and the whole FMD spread is a
  handful of images (DINOv2-CLIP MLP vs DINOv3-SigLIP2 MLP is 196 vs 195 correct of 200).
* **DMS mIoU/mAcc are dominated by rare classes.** The DINOv2-CLIP MLP's lead comes
  entirely from 14 classes with < 100 test samples (0.3% of the data); on the
  classes that make up 99.7% of samples DINOv3-SigLIP2 is equal or slightly better,
  hence its higher overall accuracy. One test sample of *Pearl* alone is ~63% of the
  MLP-vs-MLP mIoU gap.
* **LMF is consistently 1.5–2.2 mIoU points behind** the gated and MLP heads on DMS
  under both recipes: multiplicative fusion does not help on these frozen embeddings.

Collect every `*_metrics.json` into one spreadsheet — Summary, per-class sheets for
DMS and FMD, and Notes; the summary cells are formulas over the per-class sheets and
reproduce the terminal numbers exactly:
```bash
python3 utils/export_eval_table.py      # reads results/eval_table/<DATASET>__<run>_metrics.json
# -> results/eval_table/eval_results.xlsx  (+ summary.csv, DMS_per_class.csv, FMD_per_class.csv)
```
Evaluate into that folder with `--output_dir results/eval_table --output_name DMS__dinov3_siglip2_lmf`
(the run names are listed at the top of `utils/export_eval_table.py`).

---

## 4. Inference

Single image + mask:
```bash
pixi run python inference.py --config config/fmd_config.toml \
    --image test_samples/sample_001.jpg \
    --mask test_samples/sample_001.png \
    --classes config/FMD_material_classes.json
```
![image](./demo/bottle.png)
```
=== Inference Result ===
Predicted Material Class: plastic (Index: 6)
Confidence Score: 95.74%
```

Whole scene (GroundingDINO + SAM detect, then classify each object):
```bash
bash utils/scene_inference.sh     # edit the paths inside first
```
![scene](./assests/output_image_v2.png)

VRAM budget when running the full live stack: Qwen2.5-VL-7B ~7–14 GB, SAM ViT-H
~2.5 GB static (plus large 1024×1024 activations), GroundingDINO ~1.5 GB,
DINOv2 ~1 GB, CLIP text ~1.5 GB. **The GPU is shared — check `nvitop` first.**

---

## 5. Material point clouds  ← main deliverable

### Multi-view (recommended)

```bash
bash utils/multi_view_gt_pcd.sh      # edit paths inside, or call the .py directly
```

GraspClutter6D names GT masks `<frame>_<inst>.png`, where `inst` is the **same physical
object in every frame**. This script groups all views of an object, mean-pools their
embeddings, and makes **one material decision per object** — then paints that object's
points in *every* frame with that single label.

Why it matters: the older per-frame scripts classify each `(frame, object)` mask
independently, so one object seen from 13 views can come out **multi-coloured**.

| flag | meaning | default |
|---|---|---|
| `--max_views_per_instance` | views fused per object, largest visible area first (`0` = all) | `5` |
| `--view_weighting` | `area` (bigger views count more) or `uniform` | `area` |
| `--min_mask_area` | ignore views with fewer visible pixels than this | `200` |
| `--confidence_threshold` | below this, an object is painted **grey `unknown`** instead of guessing | `0.35` |
| `--voxel_size` | optional downsample in metres (`0` disables) | `0` |
| `--fusion` | head type; `auto` reads it from the checkpoint | `auto` |

Writes `<scene>_multiview_material_pcd.ply` plus a legend JSON that also contains a
**per-instance report** (fused material, confidence, views available/fused) — useful
for spotting which objects the model is unsure about.

> [!NOTE]
> Extrinsics: despite the `cam_R_w2c` / `cam_t_w2c` naming, GraspClutter6D's values are
> camera-**to**-world and are used directly. Inverting them scatters the same object to
> different world positions per frame and destroys the fusion. `--invert_extrinsics`
> exists for datasets that genuinely store world-to-camera.

Scope: **GT masks only.** Detector masks (`gsam_mask/`) are numbered per frame and carry
no cross-frame identity, so they would need a tracking/association step first.

### Single frame

```bash
bash utils/single_frame_gt_pcd.sh    # GT masks
bash utils/single_frame_pcd.sh       # GroundingDINO + SAM detected masks
bash utils/scene_material_pointcloud.sh
```
![image](./assests/material_aware_pcd.png)

Colour↔material mapping is written to a legend file such as
`000000_frame_000001_GT_legend.json`.

---

## 6. Part-level material (SAM 3)

Instead of one material per object, decompose each object into **named parts** and
classify each part — "handle: wood, head: metal" rather than "hammer: wood".

```bash
# 1. 2D run on GPU: also classifies each object's remaining area and saves the masks
pixi run python utils/part_material_image.py --scene 000000 --object_source sam3 \
    --part_source vlm --part_crop mask --label_objects --object_alpha 0.65 --part_alpha 0.90 \
    --fill_rest --save_masks --output_dir results/partmaterial_vlm_3d

# 2. Backproject exactly those masks: no models, CPU only, ~10 s
pixi run python utils/part_material_pointcloud.py --scene 000000 \
    --masks results/partmaterial_vlm_3d/000000_000001_part_material_masks.npz \
    --output_dir results/partmaterial_vlm_3d
```

Both are thin wrappers over `utils/part_common.py`, which owns object detection, part
extraction and classification so the two cannot drift apart.

| flag | meaning | default |
|---|---|---|
| `--object_source` | `gt` = GraspClutter6D masks; **`sam3` = detect objects, no annotations needed** | `gt` |
| `--object_prompt` | SAM 3 concept for objects | `item` |
| `--level` | `part` = parts inside each object; `object` = classify whole objects | `part` |
| `--concepts` | part vocabulary (yours to choose) | handle, cap, lid, spout, blade, button, metal part, plastic part |
| `--max_object_area_frac` | drop masks larger than this (the bin) | `0.15` |
| `--object_alpha`, `--part_alpha`, `--label_objects` | object tint opacity / part mask opacity / number the masks | `0.40`, `0.60`, off |
| `--include_objects` | 3D only: emit object points in grey as context | on |
| `--part_source` | 2D only: `fixed` = `--concepts` for every object; **`vlm` = Qwen3-VL names each object's own parts** (see below) | `fixed` |
| `--part_crop` | 2D only: `mask` = object crop, background greyed out; `bbox` = plain padded box | `mask` |
| `--max_vlm_parts` | 2D only: cap on parts Qwen3-VL may name per object | `5` |
| `--fill_rest` | 2D only: also classify each object's area outside its parts, so every object pixel gets a material; adds `<stem>_full.png` | off |
| `--save_masks` | 2D only: write `<stem>_masks.npz` (object + part masks, labels, colours) | off |
| `--masks` | 3D only: back-project a saved `_masks.npz` instead of running any model (CPU, matches the 2D figure 1:1) | — |
| `--image`, `--roi`, `--upscale` | 2D only: run on any photo — see [section 7](#7-custom-dataset-collection-and-annotation) | — |

### Inference pipeline

![part+material inference](./assests/arch_v3.png)

Four stages, all inference-time — the only trained component is the fusion head.
Source: `assests/arch_v3.dot` (`dot -Tpng -Gdpi=150 assests/arch_v3.dot -o assests/arch_v3.png`).

### What you get

![part+material](./assests/part_material_example.png)

Scene 000000, frame 000001. Objects 0–15 detected by SAM 3 `item`, each in its own light
tint with a white outline; part masks solid on top, coloured by predicted material.

| file | contents |
|---|---|
| `<scene>_<frame>_part_material.png` | the figure above |
| `<scene>_<frame>_part_material.json` | one record per part: object, concept, part score, area fraction, material, confidence |
| `<scene>_<frame>_part_material.ply` | object geometry in grey + part points coloured by material |
| `<scene>_<frame>_part_material_legend.json` | colour↔material map, `<object context>` grey entry, and a per-part report |

Scene 000000 yields **5 parts on 5 of 16 objects** — the other 11 are flat granola/cookie
cartons with no parts to find, which is a property of the bin rather than a detector
failure. Scene **000012** (power drill) gives 4 parts on a single object and is a much
better showcase: `--scene 000012`.

The 3D output pairs each part with its object: grey points give the scene the parts sit
in, so a coloured handle is visibly attached to a jug rather than floating alone. Points
are written once (objects are masked by the part union), and voxel downsampling — if you
enable `--voxel_size` — runs **per part**, so a voxel can never merge two adjacent parts.

### VLM-named parts: Qwen3-VL proposes, SAM 3 segments

A fixed part list asks every object about every concept, so flat cartons get asked
for blades and spouts. With `--part_source vlm`, **Qwen3-VL looks at each object and
names its own parts**, and only those names are sent to SAM 3 as part prompts.

```bash
pixi run python utils/part_material_image.py --scene 000000 --object_source sam3 \
    --part_source vlm --part_crop mask --label_objects \
    --object_alpha 0.65 --part_alpha 0.90 --output_dir results/partmaterial_vlm
```

The two alpha flags only make the masks easier to see in the figure; they do not change
any detection or label.

![VLM-named part+material](./assests/part_material_vlm_example.png)

1. SAM 3 `item` detects the objects (16 on scene 000000).
2. Each object is cropped with `--part_crop mask`: padded bounding box, every pixel
   outside the object's mask set to neutral grey, so the model sees only the target.
3. Qwen3-VL-8B is asked for `Object: <name>` / `Parts: a, b, c` (2–5 short names, the
   whole object excluded) and the reply is parsed.
4. SAM 3 segments **that object's own part names** on the **same masked crop**; the usual
   `>=70%` inside / 3–70% of object filter applies, then the fusion head classifies each part.

Qwen3-VL (~17.5 GB) and SAM 3 (~3.2 GB) do not fit on a 24 GB card together, so they run
one after the other: SAM 3 is released, the VLM names all parts and is released, then
SAM 3 is reloaded.

An extra output, `<scene>_<frame>_part_vocab.json`, records the object name, parts and
raw reply that Qwen3-VL gave for every object. Objects in the figure are labelled with
the VLM's name.

**Scene 000000, frame 000001, fixed list vs VLM-named:**

| | fixed vocabulary (8 concepts) | **VLM-named** |
|---|---|---|
| SAM 3 part calls | 128 (16 × 8) | **48** (16 × 3) |
| parts kept | 5 on 5 objects | **14 on 11 objects** |
| hit rate (parts / calls) | 4 % | **29 %** |
| mean material confidence | 0.32 | 0.37 |

Parts the VLM names are materially coherent regions — a printed label is one material — so
labels classify far better than the vague `plastic part` of the fixed list:
`printed label → paper 0.53 / 0.40` on granola box 9, `label → paper 0.59` on a can,
`handle → plastic 0.33` on a pitcher.

What still goes wrong:

* **Qwen3-VL misnamed 5 of 16 objects** on masked crops: a tipped jug became `megaphone`,
  a cylinder `inhaler`, the paper under a pitcher `mirror fragment`, and two mostly
  occluded slivers `paintbrush` and `knife`. With the background removed, an occluded
  object seen at an odd angle has nothing to be recognised by.
* **Naming errors propagate.** `mirror fragment` led SAM 3 to segment `reflective
  surface` on what is actually a sheet of paper, a part that does not exist.
* Caps, one handle and some labels land on wrong materials (`cap → metal 0.23`,
  `cap → paper 0.32`, `handle → water 0.43`, box 11 `printed label → metal 0.30`):
  the FMD-vocabulary problem below is unchanged.
* **Materials change between identical runs.** Rerunning the same command gave the
  same 16 objects, the same VLM names and parts and the same 14 part masks, but 4 of the
  14 parts switched material (`green body` foliage → glass, a `cap` water → metal,
  box 11 `printed label` paper → metal, `reflective surface` metal → paper). At
  confidences of 0.2–0.4 the top label flips on tiny differences, so treat any single
  part's label as unstable and report repeated runs.

Context crops were tried for the naming step only: a plain bbox crop is worse (the VLM
names the neighbouring granola box for 4 objects), while fading the background and
outlining the target in red fixed 3 of the 5 names but broke one (`can → bar of soap`).
Neither is in the code; masked crops remain the setting.

`--part_source` / `--part_crop` exist in `part_material_image.py` only;
`part_material_pointcloud.py` still uses the fixed vocabulary.

### SAM 3 replaces the ground-truth masks

`--object_source sam3` means the pipeline **no longer needs annotations** and can run on
any scene. Measured on frame `000001` (camera slot 1):

| scene | GT objects | SAM 3 `item` |
|---|---|---|
| 000000 | 16 | **16** (17 masks, 1 dropped as too large) |
| 000001 | 17 | 18 |
| 000003 | 11 | **11** |

### !! The prompt matters enormously !!

Scene 000000 at threshold 0.5, against 16 GT objects:

| prompt | masks | best score |
|---|---|---|
| `objects` | **0** | 0.490 — *just* under the threshold |
| `object` | 4 | 0.569 |
| **`item`** | **17** | **0.930** |
| `grocery item` | 16 | 0.952 |

Abstract plurals score ~0.49 and silently return nothing. **Use a concrete singular
noun.** `grocery item` degrades on non-grocery bins (8/11 on scene 000003), so match the
prompt to the scene.

Two further SAM 3 behaviours, both of which cost a debugging cycle to find:

* **One concept per call.** The dot-separated multi-concept string GroundingDINO accepts
  (`"handle. cap. lid."`) returns **zero** detections.
* **It segments the whole image, not your object.** Ask for `cap` in a cluttered bin and
  it fires on every neighbouring item too, so part masks are intersected with the target
  object's mask (`>=70%` inside) and kept only if they cover 3–70% of it. Without that
  filter, parts get attributed to the wrong object.

### Honest state: geometry works, the classifier does not

On scene 000000 the object and part geometry is good and reproducible — 16 objects every
run, tight boundaries, part scores 0.51–0.97. The **material labels are not usable yet**:

* ~1 of 5 parts correct, mean confidence **0.32** against a 0.10 chance baseline
* `water` predicted repeatedly on a dry tabletop — FMD has no `cardboard`, and
  `water`/`foliage` are impossible-but-available answers
* **predictions are not reproducible**: the same part flipped `plastic → glass` between
  two identical runs, and a legend written four minutes apart swapped `plastic → fabric`.
  Near-chance confidence makes the argmax flip on sub-pixel mask differences.

Report repeated runs, not a single value. The fix is not a better part detector — it is
training on **DMS** (56 classes including `cardboard`, `plastic non-clear`, `metal`;
cache already built; minutes to train) instead of FMD's 10 Flickr classes.

> [!WARNING]
> **GroundingDINO is broken under `transformers 5.x`.** `groundingdino 0.1.0` calls
> `BertModel.get_head_mask`, which 5.x removed, so `load_model()` fails outright — this
> affects `utils/preprocess_masks.py`, `utils/scene_inference.py` and
> `utils/single_frame_pcd.py`. Its compiled `_C` extension is separately ABI-broken.
> Use the transformers-native `AutoModelForZeroShotObjectDetection`
> (`IDEA-Research/grounding-dino-base`) or SAM 3 instead — both are maintained and need
> no compiled extension.

> [!NOTE]
> `facebook/sam3` is a **gated** HuggingFace repo: request access on its model page with
> your HF account first. SAM 2 (`facebook/sam2.1-hiera-large`) is open if you need a
> fallback, but it has no text-promptable concept segmentation.

---

## 7. Custom dataset collection and annotation

The pipeline is not tied to GraspClutter6D: SAM 3 finds the objects, so any photo
works. This section covers capturing your own scenes, running the pipeline on them,
and correcting the predictions in **CVAT** so they become ground truth.

```
capture (RGB or RGB-D)  ->  part_material_image.py  ->  export_annotations.py  ->  CVAT
                                                                                    |
point cloud  <-  part_material_pointcloud.py --masks  <-  import_annotations.py  <--+
                                                          (+ accuracy report)
```

### 7.1 Capturing scenes

* **Frame the workspace.** Objects should fill the image. In a wide shot the tray is
  ~10 % of the frame and small items (a battery, a pen) fall under SAM 3's minimum
  area. Either shoot closer or crop with `--roi` (below).
* **Top-down or ~45°, diffuse light.** Specular glare on a glossy tray or a metal
  spoon is read as surface texture by the material classifier.
* **Keep objects apart where you can.** Touching objects of the same colour can merge
  into one SAM 3 mask.
* **Want a point cloud? Capture RGB-D, not just RGB.** Back-projection needs metric
  depth registered to the colour image plus the camera intrinsics (e.g. a RealSense
  with depth aligned to colour). A phone photo gives 2D results only.

### 7.2 Running the pipeline on a photo (2D)

```bash
pixi run python utils/part_material_image.py --image demo/image.png \
    --roi 500 290 960 660 --upscale 3 \
    --object_source sam3 --part_source vlm --part_crop mask --label_objects \
    --object_alpha 0.65 --part_alpha 0.90 --fill_rest --save_masks \
    --output_dir results/partmaterial_demo_tray
```

| flag | meaning |
|---|---|
| `--image` | any RGB photo; replaces `--scene`/`--frame_id`. Requires `--object_source sam3` (there are no GT masks) |
| `--roi X0 Y0 X1 Y1` | crop to this pixel box first (e.g. the tray), so the table and room are not segmented |
| `--upscale` | resize the crop, so small objects clear SAM 3's 2000 px minimum and part crops are readable |

![tray example](./assests/part_material_tray_example.png)

A phone photo of a tray (`demo/image.png`), cropped to the tray and upscaled 3×. SAM 3
found **all 12 objects**; with `--fill_rest` every object pixel carries a material.
Object-level material was right for ~9 of 12 — spoon `metal 0.99`, both cups
`plastic`, eraser `plastic 1.00`, screwdriver `plastic 0.89`, battery `metal`, and the
pliers split correctly into plastic handles and metal jaws. Wrong: the tape roll
(`metal`), the white bottle (`fabric`), the pen (`metal`); small parts such as mug rims
are weaker still. Real household objects of genuinely different materials work much
better than the GraspClutter6D cartons.

### 7.3 Scenes with depth (3D)

Lay a capture out like a GraspClutter6D scene and use the normal `--scene` path, so
both scripts find RGB, depth and camera:

```
<data_root>/<scene>/
    rgb/000001.png          colour image
    depth/000001.png        16-bit depth, aligned to rgb
    scene_camera.json       {"1": {"cam_K": [fx,0,cx, 0,fy,cy, 0,0,1],
                                   "depth_scale": 1.0,
                                   "cam_R_w2c": [1,0,0, 0,1,0, 0,0,1],
                                   "cam_t_w2c": [0,0,0]}}
```

* `depth_scale`: metres = `png × depth_scale / 1000`, so a millimetre PNG uses `1.0`.
* `cam_R_w2c` / `cam_t_w2c` are used **as camera-to-world** (the GraspClutter6D
  convention, `t` in mm). For a single camera, identity / zero puts the cloud in the
  camera frame.

```bash
pixi run python utils/part_material_image.py --data_root <data_root> --scene <scene> \
    --frame_id 000001 --object_source sam3 --part_source vlm --label_objects \
    --fill_rest --save_masks --output_dir results/<scene>
pixi run python utils/part_material_pointcloud.py --data_root <data_root> --scene <scene> \
    --frame_id 000001 --masks results/<scene>/<scene>_000001_part_material_masks.npz \
    --output_dir results/<scene>
```

An `--image` run has no depth, so its `_masks.npz` cannot be back-projected.

### 7.4 Correcting predictions in CVAT

`--save_masks` output can be exported to **COCO 1.0** for CVAT, fixed by hand, and
imported back.

**Export**

```bash
pixi run python utils/export_annotations.py \
    --masks results/partmaterial_vlm_3d/000000_000001_part_material_masks.npz \
    --out_dir results/cvat/000000_000001
```

> [!TIP]
> SAM 3 mask edges are jagged, and CVAT shows every zig-zag as a polygon point to drag.
> Smooth them first ([7.5](#75-smoothing-mask-boundaries-fastsmoothsam)) and export the
> `_smoothed_masks.npz` instead: same command, smooth polygons with ~3× fewer points.

| file | use |
|---|---|
| `cvat_labels.json` | the label set — paste into CVAT's label constructor (**Raw** tab) |
| `images/<name>.png` | the exact image the masks were computed on (crop/upscale included) |
| `annotations/instances_default.json` | the predictions, COCO 1.0 |
| `export_manifest.json` | original predictions by `uid`; `import_annotations.py` compares against it |

How predictions map onto CVAT:

* **label = material** (the 10 FMD classes), so fixing a material is one dropdown.
* **attributes**: `kind` (object/part), `object_id`, `object_name` (the VLM's name —
  fix "megaphone" → "jug" here), `part_name`, `confidence_pct` (filter on it to review
  uncertain shapes first), `reviewed` (checkbox), and `uid`.
* **`uid` is the match key — do not edit it.** CVAT renumbers annotation ids on export.
* **one shape per object, one per part; no "rest" shapes.** Rest = object minus its
  parts, recomputed on import, so relabelling an object relabels its rest.
* **polygons**, except masks with real holes (tape roll, mug rims), which come in as
  brush masks so a polygon cannot fill the hole. Polygons are traced on pixel corners;
  the round trip changes mask area by only −0.11 %.

**In CVAT** (app.cvat.ai — note this uploads the image to CVAT's cloud — or self-hosted
via `docker compose up -d` from the [CVAT repo](https://github.com/cvat-ai/cvat); do not
host it on the shared server):

1. **Tasks → + → Create a new task.** Under **Labels → Raw**, paste all of
   `cvat_labels.json` → **Done**. Do this **before** uploading annotations, or the
   attributes are dropped.
2. **Select files**: `images/<name>.png` → **Submit & Open**.
3. **Actions → Upload annotations → COCO 1.0** → `annotations/instances_default.json`.
4. **Check**: open the job, click any shape — `uid` must be filled (`o3`, `p1_2`, …).
5. **Correct**: change labels in the sidebar; drag polygon points or use the brush;
   redraw with **AI Tools → Interactors → Segment Anything**; for a missed part draw it,
   set `kind = part` and `part_name`, leave `uid` empty (it attaches to the object it
   overlaps most); tick `reviewed`. Save with Ctrl+S.
6. **Actions → Export task dataset → COCO 1.0** (untick "Save images").

**Import**

```bash
pixi run python utils/import_annotations.py --coco <cvat_export>/annotations/instances_default.json \
    --export_dir results/cvat/000000_000001 --out results/cvat/000000_000001/corrected
CUDA_VISIBLE_DEVICES="" pixi run python utils/part_material_pointcloud.py --scene 000000 \
    --masks results/cvat/000000_000001/corrected_masks.npz --output_dir results/cvat/000000_000001
```

* `corrected_masks.npz` — same schema as `--save_masks`, so the point cloud now carries
  the corrected labels.
* `corrected_review.json` — the **prediction scored against your corrections**: material
  accuracy for objects and parts (and for `reviewed` shapes only), the confusion pairs
  (`water -> paper`, …), object names changed, masks edited, shapes deleted and added.
  This is the honest accuracy number for the classifier on your own data.

Ready-made exports: `results/cvat/000000_000001_cvat.zip` (scene 000000),
`results/cvat/000000_000001_smoothed_cvat.zip` (scene 000000, boundaries smoothed —
see 7.5) and `results/cvat/demo_tray_cvat.zip` (the tray), each holding the image,
annotations and labels.

> [!WARNING]
> Material labels change between identical runs: the language stream's Qwen3-VL caption
> step (`src/language_stream_latest_models.py`) samples at temperature 0.7. Masks and
> part names are reproducible; materials at 0.2–0.4 confidence are not. Correct one
> saved run rather than comparing two.

### 7.5 Smoothing mask boundaries (FastSmoothSAM)

SAM 3 masks have jagged, staircase edges; ground-truth masks are smooth. `utils/smooth_masks.py`
implements the **Four-Stage-Edge-Curve-Fitting Method** of FastSmoothSAM
([Xu et al., arXiv:2507.15008](https://arxiv.org/abs/2507.15008), Sec. 4.2, Alg. 1–4) as a
post-processing step on any `--save_masks` output — about 18 ms per mask on CPU, no GPU.

```bash
pixi run python utils/smooth_masks.py \
    --masks results/partmaterial_vlm_3d/000000_000001_part_material_masks.npz
# -> results/smoothing/000000_000001/000000_000001_part_material_smoothed_masks.npz (+ figures, metrics.json)

pixi run python utils/export_annotations.py \
    --masks results/smoothing/000000_000001/000000_000001_part_material_smoothed_masks.npz \
    --out_dir results/cvat/000000_000001_smoothed
```

![smoothing before / after](./assests/smoothing_before_after.png)

The four stages, per contour (outer boundaries and holes alike):

| stage | what it does |
|---|---|
| 1. coarse fit | closed **cubic** B-spline, least squares on the ordered contour (Alg. 1) |
| 2. dilated-edge Canny | Canny edges of the image inside a band around that curve |
| 3. adaptive sampling | dense samples where the curve bends (Alg. 2); each sample pulled to nearby Canny edges, and flat stretches thinned out (Alg. 3) |
| 4. fine fit | closed **quadratic** B-spline through the adaptive samples |

![the four stages](./assests/smoothing_stages.png)

Scene 000000, 16 objects, against GraspClutter6D's ground-truth visible masks (the paper's
own smoothness metrics are mean curvature and curvature variance):

| | mean curvature | curvature variance | IoU vs GT | boundary F (2 px) | CVAT points / shape |
|---|---|---|---|---|---|
| SAM 3 | 0.0836 | 0.0068 | 0.9230 | 0.662 | 173 |
| **smoothed** (default) | **0.0588** | **0.0045** | **0.9226** | 0.651 | **54** |
| smoothed, `--no_preserve_area` (as in the paper) | 0.0594 | 0.0048 | 0.9191 | 0.641 | 54 |
| ground truth | 0.0595 | 0.0047 | — | — | — |

Boundaries become as smooth as the ground truth's at unchanged accuracy. Smoothing does
not fix **shape** errors — where SAM 3 missed part of an object, that still needs a
manual edit in CVAT.

What differs from the paper:

* **Parameters are this implementation's choices.** The paper publishes none, and its code
  release does not include the smoothing: Canny σ `--sigma 2`, band `--band 6` px,
  curvature threshold `--theta 0.06` /px, search radius `--radius 5` px, one control point
  per `--coarse_spacing 14` px of contour.
* **Canny** is OpenCV (Gaussian σ, then `cv2.Canny`) rather than scikit-image, which is not
  in this environment.
* **Area preservation** (on by default, not in the paper): least-squares B-splines cut
  corners and shrink masks ~2.4%, costing 0.4 IoU points. A final offset along the curve
  normal restores the original area without bringing the jaggedness back.
  `--no_preserve_area` gives the paper's exact behaviour.
* Contours are traced on **pixel corners** and masks rasterised with **pycocotools**, the
  rasteriser CVAT's COCO import uses — so the saved mask and the polygon CVAT shows are the
  same shape (agreement IoU ≥ 0.996).

The smoothed `.npz` keeps the `--save_masks` schema (rest regions recomputed from the
smoothed object and part masks), so `part_material_pointcloud.py --masks`,
`export_annotations.py` and the teaser scripts accept it unchanged. It also stores the
fitted curves; `export_annotations.py` exports those **directly as sub-pixel polygons**
when present, instead of re-tracing the rasterised mask, which would hand CVAT a pixel
staircase again.

---

## 8. Trained heads on the Hugging Face Hub

All 12 trained heads are published at
**[huggingface.co/s0um0r0y/SegObjectMaterial](https://huggingface.co/s0um0r0y/SegObjectMaterial)**
(currently private). One folder per head, named by what it is —
`DMS/dinov3_siglip2_lmf`, `FMD/dinov2_clip_mlp`, `DMS/dinov3_siglip2_gated_reg`, …:

| file | contents |
|---|---|
| `model.safetensors`, `model.pth` | weights (`.pth` for `load_fusion_head`) |
| `head.json` | head type, dims, class names, encoders, training recipe, sha256, git commit |
| `config.toml` | training config (server paths redacted) |
| `split.json` | the held-out source images it was evaluated on |
| `metrics.json` | `evaluate.py` output |
| `README.md` | model card |

Only the **head** is published; features must come from the same frozen encoders,
captioner and prompts as training.

Load one:
```python
from utils.hub import load_head_from_hub
head, info = load_head_from_hub("s0um0r0y/SegObjectMaterial", "DMS/dinov3_siglip2_lmf")
logits = head(vision_features, language_features)    # sha256 is checked on download
```

Publish new or retrained heads (dry run unless `--push`; new repos are private
unless `--public`; an existing repo's license and other files are kept):
```bash
pixi run python utils/hub.py push --repo_id s0um0r0y/SegObjectMaterial \
    --config config/config_latest_models_lmf.toml            # stage + verify only
pixi run python utils/hub.py push --repo_id s0um0r0y/SegObjectMaterial \
    --config config/config_latest_models_lmf.toml --push     # upload
```

Each head is verified before upload (both weight files must reproduce the checkpoint's
outputs exactly; a config whose `fusion` disagrees with its checkpoint is refused).

> [!WARNING]
> The `ennovatex` account is shared, so the Hub token cached in `HF_HOME` may not be
> yours. `--push` prints the account it authenticates as and refuses a repo outside
> that account's namespaces — check it, or `pixi run hf auth login` with your own
> token first.

---

## 9. Grasping on top of part + material labels

### 9.1 Labelled point cloud (hand-off format)

The `.ply` from `part_material_pointcloud.py` colours points by material only, so a
consumer cannot tell which object or part a point belongs to. This writes the same points
— same order, verified identical to the `.ply` — with integer labels, plus the frame's
RGB, depth and camera, so a results folder is self-contained:

```bash
pixi run python utils/export_labeled_points.py \
    --masks results/partmaterial_vlm_3d/000000_000001_part_material_masks.npz \
    --ply   results/partmaterial_vlm_3d/000000_000001_part_material.ply
# -> <stem>_points.npz: xyz, rgb, material_rgb, object_id, region_id, material_id, meta
#    inputs/: rgb.png, depth.png, camera.json
```

Coordinates are **metres in GraspClutter6D's world frame (+z up)**. Its camera pose
`cam_R_w2c` / `cam_t_w2c` is used **as camera-to-world** despite the name; the ready-made
4×4 is in `meta["camera"]["cam_to_world"]`. `results/partmaterial_vlm_3d/` (zipped as
`results/partmaterial_vlm_3d.zip`) is a complete example with its own README for whoever
builds grasping on it.

### 9.2 Material-aware antipodal grasps (demo)

`utils/grasp_antipodal.py` plans parallel-jaw grasps on a GraspClutter6D scene, with the
**friction at each contact taken from the predicted material** — slippery materials get
narrower friction cones:

1. fuse each object's cloud from 26 calibrated views (camera slots 1 and 0, the
   best-registered) — one view never sees the far side a two-finger grasp needs;
2. normals by PCA over neighbours, oriented toward the camera that saw each point;
3. **antipodal sampling**: from a seed contact, find the opposite surface along the inward
   normal within the gripper's opening;
4. **force closure** for two frictional contacts (Nguyen 1988): the grasp axis must lie in
   both friction cones, `angle(axis, inward normal_i) <= atan(mu_i)`, with `mu_i` from the
   material at that contact (part material if the contact lands on a predicted part,
   else the object's body material);
5. collision check of a Franka-sized gripper (8 cm opening) against the whole scene, over
   approach directions and finger insertion depths.

```bash
pixi run python utils/grasp_antipodal.py --scene 000000                   # material-aware
pixi run python utils/grasp_antipodal.py --scene 000000 --uniform_mu 0.5  # material-blind baseline
# -> results/grasps/000000/grasps_2d.png, grasps_3d.png, grasps.json, grasps.ply
```

Friction coefficients (`FRICTION` in the script) are coarse literature-order values —
glass 0.3, metal 0.35, plastic 0.4, paper 0.45, wood/stone 0.5, fabric/leather 0.6.
On scene 000000 the material model changes which grasps pass force closure:

| object (predicted material) | force-closure pairs, one μ = 0.5 | with per-material μ |
|---|---|---|
| inhaler (glass, μ 0.30) | 89 | 53 |
| cup lid (mis-predicted water, μ 0.20) | 182 | 56 |
| can (plastic / metal) | 53 | 42 |
| knife (fabric, μ 0.60) | 6 | 10 |

So material errors propagate into grasping — the cup lid loses most of its grasps for being
called `water`. With the 8 cm gripper and the full collision check, 4 of the 16 objects
get an executable grasp; the rest are wider than the gripper (flat boxes, pitchers) or
boxed in by neighbours. Limits: two point contacts with Coulomb friction (no wrench-space
quality or gravity), a static collision check (the approach path is not swept), and
CPU-only, ~35 s per scene.

### 9.3 Teaser figures

Two figures rendered from the **same virtual camera and crop**, so they line up pixel for
pixel: antipodal force-closure grasps (left), and the part + material point cloud (right;
parts in full colour, object bodies lighter, bin in grey).

<table><tr>
<td><img src="./assests/teaser_grasps.png" width="420"></td>
<td><img src="./assests/teaser_materials.png" width="420"></td>
</tr></table>

```bash
CAM="--width 1600 --height 1600 --dist 0.95 --elev 62 --autocrop"
pixi run python utils/grasp_teaser.py --scene 000000 --tag _small $CAM \
    --per_object 3 --max_tilt 30 --line_width 12 --max_grasp_width 0.11
pixi run python utils/material_teaser.py --scene 000000 --tag _small $CAM
# -> results/grasps/000000/teaser_small{,_single,_by_object}.png,
#    material_teaser_small{,_with_legend,_legend}.png
```

* The real cameras are all within ~24° of vertical, where a top-down gripper collapses to
  two dots, so the fused RGB cloud is re-rendered from a virtual oblique camera
  (z-buffered point splatting) and each grasp drawn as a parallel-jaw "U".
* Keep the camera flags identical between the two commands or the figures will not align.
* `grasp_teaser.py` uses **one friction coefficient** (`--mu 0.5`) and a **Robotiq 2F-140**
  (`--gripper robotiq140`, 14 cm opening; `franka` for 8 cm). Its grasps pass antipodal
  sampling + force closure but are **not collision-checked** unless `--collision_free`
  is given (in this dense bin that leaves 19 grasps on 7 objects) — caption accordingly.
* For small printed figures: `--line_width` (rod thickness), `--per_object`,
  `--colour` (single-colour variant), `--max_grasp_width` and `--max_tilt` (drop
  odd-looking grasps), `--keep_table`.
* `material_teaser.py --masks <...corrected_masks.npz>` renders CVAT-corrected labels
  instead of the raw predictions.

---

## Preprocessing masks with Grounded-SAM

For image directories with no ground-truth masks:
```bash
pixi run python utils/preprocess_masks.py \
    --image_dir /path/to/dms_apple/images --output_dir ./masks --prompt "objects"
```
Weights: [SAM](https://huggingface.co/HCMUE-Research/SAM-vit-h/blob/main/sam_vit_h_4b8939.pth)
and [GroundingDINO](https://huggingface.co/ShilongLiu/GroundingDINO/blob/main/groundingdino_swint_ogc.pth)
— put them in `weights/` and update the paths in the `.sh` wrappers.

---

## Datasets and classes

* [DMS (Dense Material Segmentation)](https://github.com/apple/ml-dms-dataset) — 57 classes
* [FMD (Flickr Material Database)](https://people.csail.mit.edu/lavanya/fmd.html) — 10 classes

Follow each repo's setup instructions. Label↔index mappings are in `config/`
(`material_classes.json`, `FMD_material_classes.json`).

DMS masks are dense and multi-class, so each material class in an image is split into
its **connected components** — two separate plastic objects in one image become two
samples, not one mask spanning both.

Class distribution check:
```bash
pixi run python utils/analyse_dataset.py \
    --labels path/to/labels.json --classes path/to/material_classes.json --output plots/
```
![plots](./utils/plots/dms_distribution.png)

---

## WandB

```bash
pixi run wandb login
```
Project/run name come from the config's `[logging]` block. Metrics logged per epoch:
`train/loss`, `train/accuracy`, `val/loss`, `val/accuracy`.
![curves](./assests/loss_curves.png)

---

## Cache maintenance

```bash
pixi run python utils/check_cache.py      # count non-finite cached tensors
pixi run python utils/purge_corrupted.py  # delete their full triplets
```
Both hardcode a cache path near the top — **edit it to your `tensor_cache_dir`**.
Serialization now skips empty masks (the usual source of NaN features) before they
are ever written, so these should mostly be historical.

> [!WARNING]
> The old DMS cache (`tensor_cache_dir/`, 6.3 GB, 980k files) **has been deleted** —
> its features predate object grounding and its sample ids predate connected-component
> splitting. `fmd_cache_dir/` (20 MB) is stale for the same reason and can be removed
> whenever convenient. Configs point at fresh directories
> (`tensor_cache_dir_grounded/`, `fmd_cache_dir_grounded/`,
> `tensor_cache_dir_latest_models/`), so re-running serialization starts clean.
>
> Any pre-existing `labels.json` is also stale (it lacks `component_id`); the loader
> refuses it with instructions rather than silently mismatching. Configs now point at
> `labels_instances.json`, which is rebuilt automatically.

---

## Citation
```
@inproceedings{lin2026harnessing,
  title={Harnessing the power of foundation models for accurate material classification},
  author={Lin, Qingran and Yang, Fengwei and Zhu, Chaolun},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={3636--3645},
  year={2026}
}
```
