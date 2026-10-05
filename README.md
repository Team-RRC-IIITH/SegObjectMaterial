# SegObjectMaterial
Material segmentation using foundation models, for robotic grasping.
The end goal is a **part and material-segmented point cloud of cluttered tabletop scenes**.

## Architecture
![image](./assests/teaser_v1.png)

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

# recommended: gated fusion + symmetric cross entropy (Apple DMS protocol)
pixi run python train_latest_models.py --config config/config_dinov2_clip.toml

# original concat+MLP head and/or plain CE, for ablations
pixi run python train_latest_models.py --config config/config_dinov2_clip.toml \
    --fusion mlp --loss ce
```

| flag | options | default |
|---|---|---|
| `--fusion` | `gated` (cross-modal gating), `mlp` (original concat+MLP) | `gated` |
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

---

## 3. Evaluate

```bash
pixi run python evaluate.py \
    --config config/fmd_config.toml \
    --cache_dir /scratch2/soumo_roy/SegObjectMaterial/fmd_cache_dir_grounded \
    --dataset_name FMD \
    --classes config/FMD_material_classes.json \
    --fusion gated
```

`--fusion` **must match the head the checkpoint was trained with**, or loading fails.

Outputs to `--output_dir` (default `results/`):
* per-class accuracy / IoU table, with classes absent from the split marked `(absent)`
  rather than reported as a real 0.00
* `<dataset>_confusion_matrix.png` — row-normalised heatmap showing which materials
  get confused for which
* `<dataset>_metrics.json`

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
| `--fusion` | must match the checkpoint's head | `mlp` |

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
