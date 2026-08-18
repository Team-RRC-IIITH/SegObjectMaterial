#!/bin/bash

python3 scene_inference.py \
    --config /scratch2/SegObjectMaterial/config/fmd_config.toml \
    --image /scratch2/GraspClutter6D-2/scenes/000000/rgb/000001.png \
    --output /scratch2/SegObjectMaterial/results/output_image_v2.png \
    --classes /scratch2/SegObjectMaterial/config/FMD_material_classes.json \
    --ckpt /scratch2/SegObjectMaterial/checkpoints/best_model_fmd.pth \
    --gdino_config /scratch2/Rath/clutt3r-seg/Grounded-Segment-Anything/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --gdino_weights /scratch2/SegObjectMaterial/weights/groundingdino_swint_ogc.pth \
    --sam_weights /scratch2/SegObjectMaterial/weights/sam_vit_b_01ec64.pth \
    --sam_type vit_b \
    --prompt "all physical objects"