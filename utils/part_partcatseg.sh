#!/bin/bash
# Part + material segmentation with PartCATSeg parts, then CVAT export and (for a
# GraspClutter6D frame) the material point cloud -- for ONE frame.
# The steps and the output layout (final/ cvat/ work/, one folder per frame) are in
# utils/part_frame_pipeline.sh, shared with utils/part_samsung.sh.
#
# Edit the block below, then from the repo root:   bash utils/part_partcatseg.sh
#
# GPU: never more than one model stack at a time -- SAM 3 (~3.4 GB, sam3 objects only),
# then PartCATSeg (~5 GB, separate process), then DINOv3 + Qwen3-VL + SigLIP2 (~18 GB).
# Check `nvidia-smi` first: the card is shared.
set -euo pipefail

# ------------------------------------------------------------------ edit here
DATA_ROOT=/scratch2/ennovatex.Rath/dataset/GraspClutter6D-2/scenes   # read only
SCENE=000000
FRAME=000001                    # GC6D: camera slot = frame % 4; slot 1 is the standard one
IMAGE=                          # set to any RGB photo to use it instead of SCENE/FRAME
OBJECT_SOURCE=gt                # gt (GC6D masks) | sam3 (no annotations needed; forced for IMAGE)
IMAGE_ARGS=()                   # IMAGE only, e.g. (--roi 500 290 960 660 --upscale 3)

PARTCATSEG_ARGS=()              # e.g. (--partcatseg_min_score 0.1 --partcatseg_objects mug bottle can)
                                #      (--partcatseg_vocab_file my_parts.txt)   zero-shot vocabulary
OUT=results/partcatseg_material
SMOOTH=1                        # 1 = also smooth the part boundaries (FastSmoothSAM), 0 = raw only
SMOOTH_ARGS=()                  # e.g. (--sigma 1.5 --band 4); see utils/smooth_masks.py --help
RUN_MODELS=1                    # 0 = reuse $OUT/work/<scene>_<frame>/ from an earlier run: no GPU
# ----------------------------------------------------------------------------

cd "$(dirname "$0")/.."
source utils/part_frame_pipeline.sh
run_part_frame
