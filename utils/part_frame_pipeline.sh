# Per-frame part + material pipeline, SOURCED by utils/part_partcatseg.sh (GraspClutter6D /
# any photo) and utils/part_samsung.sh (Samsung_dataset). Not run on its own. Keeping one copy
# means a fix to these steps reaches every dataset.
#
#   1. part_material_image.py --part_source partcatseg   objects (GT or SAM 3) -> PartCATSeg
#                                                       parts (part-catseg's env, subprocess)
#                                                       -> material per part       [GPU]
#   2. smooth_masks.py --parts_only  (SMOOTH=1)        FastSmoothSAM on the part boundaries;
#                                                       objects untouched          [CPU]
#   3. export_annotations.py                            -> COCO 1.0 for CVAT       [CPU]
#   4. part_material_pointcloud.py --masks              -> coloured .ply           [CPU, not IMAGE]
#
# Output, one sub-folder per frame so scenes never pile up in one directory
# (<sub> = $SUBDIR if set, e.g. scene001/cam1 for Samsung; else <scene>_<frame>):
#   $OUT/final/<sub>/   the result: figures, parts json, vocab, .ply, masks npz
#                       (smoothed when SMOOTH=1, under the same plain names)
#   $OUT/cvat/<sub>/    CVAT export of exactly those final masks
#   $OUT/work/<sub>/    intermediates: raw (unsmoothed) figures + npz, PartCATSeg's
#                       overlays, smoothing before/after figure + metrics.json
# File names always carry the full <scene>_<frame> prefix, whatever the folder.
#
# The caller sets, then calls run_part_frame (once per frame):
#   DATA_ROOT SCENE FRAME OBJECT_SOURCE OUT SMOOTH RUN_MODELS      scalars
#   IMAGE (empty = SCENE/FRAME), SUBDIR (empty = <scene>_<frame>)   scalars
#   IMAGE_ARGS OBJECT_ARGS PARTCATSEG_ARGS SMOOTH_ARGS              arrays (may be empty)
# Must be sourced from the repo root.

# This repo's pixi.toml still points HF_HOME/TORCH_HOME and the config's checkpoint at
# /scratch2/soumo_roy/..., which no longer exists, so `pixi run` would try to re-download
# every model. Call the env's python directly with the real caches instead.
SOM=$PWD
PY=$SOM/.pixi/envs/default/bin/python
export HF_HOME=/scratch2/ennovatex.Soumo/.cache/huggingface
export TORCH_HOME=/scratch2/ennovatex.Soumo/.cache/torch
export HF_HUB_OFFLINE=1
export SSL_CERT_FILE=$SOM/.pixi/envs/default/ssl/cert.pem
export MPLBACKEND=Agg
COMMON=(--config config/fmd_config_latest_models.toml --classes config/FMD_material_classes.json
        --ckpt checkpoints/best_model_fmd_latest.pth)
for _a in IMAGE_ARGS OBJECT_ARGS PARTCATSEG_ARGS SMOOTH_ARGS; do
    declare -p "$_a" &>/dev/null || eval "$_a=()"
done
IMAGE=${IMAGE:-}
SUBDIR=${SUBDIR:-}

[ -x "$PY" ] || { echo "run from the SegObjectMaterial repo root ($PY missing)"; exit 1; }
command -v pixi >/dev/null || { echo "pixi not on PATH (part-catseg's env runs through it)"; exit 1; }
[ -f checkpoints/best_model_fmd_latest.pth ] || { echo "missing checkpoints/best_model_fmd_latest.pth"; exit 1; }

# Every step ends in `|| return 1`: bash switches `set -e` off inside a function called as
# `run_part_frame || ...` (how part_samsung.sh keeps going past one failed camera), so
# without it a failed step would fall through to the next one.
run_part_frame() {
    local SRC STEM WORK FINAL CVAT NPZ SM_NPZ FINAL_NPZ
    if [ -n "$IMAGE" ]; then
        [ -f "$IMAGE" ] || { echo "image not found: $IMAGE"; return 1; }
        SRC=(--image "$IMAGE" --object_source sam3 "${IMAGE_ARGS[@]}")
        STEM=$(basename "${IMAGE%.*}")
    else
        [ -f "$DATA_ROOT/$SCENE/rgb/$FRAME.png" ] || { echo "no frame $DATA_ROOT/$SCENE/rgb/$FRAME.png"; return 1; }
        SRC=(--data_root "$DATA_ROOT" --scene "$SCENE" --frame_id "$FRAME" --object_source "$OBJECT_SOURCE")
        STEM=${SCENE}_${FRAME}
    fi
    local SUB=${SUBDIR:-$STEM}
    WORK=$OUT/work/$SUB
    FINAL=$OUT/final/$SUB
    CVAT=$OUT/cvat/$SUB
    NPZ=$WORK/${STEM}_part_material_masks.npz                   # raw, straight from the models
    SM_NPZ=$WORK/${STEM}_part_material_smoothed_masks.npz       # written by smooth_masks.py
    FINAL_NPZ=$FINAL/${STEM}_part_material_masks.npz
    mkdir -p "$WORK" "$FINAL" || return 1

    if [ "$RUN_MODELS" = 1 ]; then
        echo "=== [$STEM] 1/4 part + material (objects: ${IMAGE:+sam3}${IMAGE:-$OBJECT_SOURCE}, parts: PartCATSeg)"
        "$PY" utils/part_material_image.py "${SRC[@]}" "${COMMON[@]}" "${OBJECT_ARGS[@]}" \
            --part_source partcatseg --label_objects --fill_rest --save_masks \
            --output_dir "$WORK" --partcatseg_dir "$WORK/partcatseg" "${PARTCATSEG_ARGS[@]}" || return 1
    else
        [ -f "$NPZ" ] || { echo "RUN_MODELS=0 but no $NPZ yet: run once with RUN_MODELS=1"; return 1; }
        echo "=== [$STEM] 1/4 skipped (RUN_MODELS=0): reusing $NPZ"
    fi

    if [ "$SMOOTH" = 1 ]; then
        echo "=== [$STEM] 2/4 smooth part boundaries (FastSmoothSAM, objects untouched)"
        CUDA_VISIBLE_DEVICES="" "$PY" utils/smooth_masks.py --masks "$NPZ" --parts_only \
            --data_root "$DATA_ROOT" --run_dir "$WORK" "${SMOOTH_ARGS[@]}" || return 1
        cp "$SM_NPZ" "$FINAL_NPZ" || return 1
    else
        echo "=== [$STEM] 2/4 skipped (SMOOTH=0): final = raw masks"
        cp "$NPZ" "$FINAL_NPZ" || return 1
    fi
    if [ -f "$WORK/${STEM}_part_vocab.json" ]; then cp "$WORK/${STEM}_part_vocab.json" "$FINAL/"; fi
    # figures + parts json from the final masks, under plain names
    "$PY" utils/part_material_image.py --from_masks "$FINAL_NPZ" --data_root "$DATA_ROOT" \
        --label_objects --output_dir "$FINAL" || return 1

    echo "=== [$STEM] 3/4 CVAT export"
    "$PY" utils/export_annotations.py --masks "$FINAL_NPZ" --out_dir "$CVAT" \
        --classes config/FMD_material_classes.json --data_root "$DATA_ROOT" || return 1

    if [ -z "$IMAGE" ]; then
        echo "=== [$STEM] 4/4 point cloud (CPU, same masks)"
        CUDA_VISIBLE_DEVICES="" "$PY" utils/part_material_pointcloud.py "${COMMON[@]}" \
            --data_root "$DATA_ROOT" --scene "$SCENE" --frame_id "$FRAME" \
            --masks "$FINAL_NPZ" --output_dir "$FINAL" || return 1
    fi

    echo "=== [$STEM] done (parts $( [ "$SMOOTH" = 1 ] && echo smoothed || echo raw ))"
    echo "  $FINAL/"
    echo "      ${STEM}_part_material.png        parts + material (objects tinted)"
    echo "      ${STEM}_part_material_full.png   every object pixel coloured by material"
    echo "      ${STEM}_part_material.json       one record per part / rest region"
    echo "      ${STEM}_part_vocab.json          PartCATSeg's object class + parts per object"
    if [ -z "$IMAGE" ]; then
        echo "      ${STEM}_part_material.ply        material point cloud (+ _legend.json)"
    fi
    echo "  $CVAT/   ${STEM}_cvat.zip  <- upload this (COCO 1.0); also the unzipped files"
    echo "  $WORK/   raw figures, PartCATSeg overlays (partcatseg/)"
    if [ "$SMOOTH" = 1 ]; then
        echo "      ${STEM}_part_material_parts_before_after.png   raw (red) vs smoothed (green) parts"
    fi
}
