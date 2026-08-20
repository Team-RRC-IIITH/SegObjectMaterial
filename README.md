# SegObjectMaterial
Material Segmentation using foundational models for robotic grasping

## Architecture
![image](./assests/arch_v2.png)


> [!WARNING]  
> Please ensure you set the paths so that big checkpoints are downloaded in scratch.
```
export TORCH_HOME=/scratch2/soumo_roy/.cache/torch
export PIXI_CACHE_DIR=/scratch2/soumo_roy/.cache/pixi
export HF_HOME=/scratch2/soumo_roy/.cache/huggingface
```

## Serialization Step
- The `MaterialClassificationHead` cannot train directly on raw images; it requires the offline tensor features.
- keep in mind to run this on the server and since we cache the language embeddings, it can take some time
```
tmux new -s Segmaterial
pixi run python run_serialization.py --config configs/config.toml

# when it is already running check by changing session tag
tmux attach -t Segmaterial

# Detach from inside a session: Ctrl + b then d
# To scroll to see any errors: Ctrl + b, then [
```

## Train
```
tmux new -s Segmaterial_train
pixi run python3 train.py --config configs/configs.toml
```

## Inference
- please remeber to take the material classes from the config for seperate datasets
```
pixi run python3 infer.py --config config.toml --image test_samples/sample_001.jpg --mask test_samples/sample_001.png --classes material_classes.json
```
- This code above will give the result like

![image](./demo/bottle.png)
```
=== Inference Result ===
Predicted Material Class: plastic (Index: 6)
Confidence Score: 95.74%
```
- to visualize for the entire scene use `utils/scene_inference.py`
- keep in mind to check the vram
1. Qwen2.5-VL-7B (~7–14 GB VRAM depending on precision)
2. SAM (vit_h) (~2.5 GB static + huge 1024x1024 activation maps)
3. GroundingDINO (~1.5 GB)
4. DINOv2 (ViT-B/14) (~1 GB)
5. CLIP Text Encoder (~1.5 GB)
```
# remember to change the paths in the bash file
bash scene_inference.sh
```
![scene](./assests/output_image_v2.png)

- for the material aware pointcloud with GT masks please use the below script in `utils`
- the colour and material mapping will be in a file like `000000_frame_000001_GT_legend.json`
```
bash single_frame_gt_pcd.sh
```
![image](./assests/material_aware_pcd.png)


## Preprocessing GroundedSAM
- also do remeber to replace the paths of the weights accordingly
```
pixi run python3 preprocess_masks.py --image_dir /path/to/dms_apple/images --output_dir ./masks --prompt "objects"
```

## Model parameters
- in the `config.toml` change the parameters as you need
```
batch_size = 8
learning_rate = 5e-5
epochs = 50
train_ratio = 0.8  # 80% for training
val_ratio = 0.2    # 20% for validation
```
- Loss function was `Cross entropy loss` with `Adam` optimizer

## Classes
- This comes from the [DMS(Dense Material Segmentation Dataset)](https://github.com/apple/ml-dms-dataset) and  [FMD(Flicker Material Dataset)](https://people.csail.mit.edu/lavanya/fmd.html)
- Please download and setup the dataset after following the dataset setup instructions on the repo 
- Material labels and their number mapping are in the `config` directory 

## Download the weights from
- [SAM checkpoint](https://huggingface.co/HCMUE-Research/SAM-vit-h/blob/main/sam_vit_h_4b8939.pth) and [GroundingDINO](https://huggingface.co/ShilongLiu/GroundingDINO/blob/main/groundingdino_swint_ogc.pth)

## WandB login
```
pixi run wandb login
```
- change the wandb init
```
# Initialize the W&B run
    wandb.init(
        project="material-classification",       # Groups all your experiments together
        name="offline-baseline-vitb-clip",       # Name of this specific run
        notes="Testing baseline fusion of DINOv2 and Qwen/CLIP on cached tensors.",
        tags=["baseline", "rrc", "iiith", "offline-cache"],
        config=config                            # Automatically tracks all your hyperparameters
    )
```
- the result will look like
```
wandb: Run summary:
wandb:          epoch 49
wandb: train/accuracy 0.82297
wandb:     train/loss 0.56523
wandb:   val/accuracy 0.77531
wandb:       val/loss 0.77264
```
![curves](./assests/loss_curves.png)

## multi GPU instructions
- to transfer dataset to headless servers or SLURM servers use especially for large datasets
```
rsync -avz /path/to/dataset user@destination_server_ip:/path/to/destination/
```
- use `run_serilization_multi_GPU.py` and making sure to adjust the --nproc_per_node to match the exact number of GPUs
- before running the code below remember to check the GPU which are free using `nvitop`
- By setting `CUDA_VISIBLE_DEVICES=0,1,2` you are tricking your Python environment.
1. The physical GPU 0 becomes cuda:0 (Local Rank 0)
2. The physical GPU 1 becomes cuda:1 (Local Rank 1)
3. The physical GPU 2 becomes cuda:2 (Local Rank 2)
```
tmux new -s Segmaterial_caching
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 run_serialization_multi_gpu.py --config config/config.toml
```

## evaluation
- run `evaluate.py` on the both the dataset, you should get results like this
- keep in mind to put the right configs and the paths
```
#run this
pixi run python3 evaluate.py --config config/fmd_config.toml --cache_dir SegObjectMaterial/fmd_cache_dir --dataset_name FMD

==================================================
Evaluation Results on FMD
==================================================
Overall mIoU: 0.9704
Overall mAcc: 0.9842
Formatted Output (mIoU|mAcc): 0.97|0.98
--------------------------------------------------
Class-wise Accuracy:
    fabric: 0.91
   foliage: 1.00
     glass: 1.00
   leather: 1.00
     metal: 1.00
     paper: 0.93
   plastic: 1.00
     stone: 1.00
     water: 1.00
      wood: 1.00
==================================================

```

## Dataset analysis
- the code for checking the data distribution is in `utils`
```
python analyse_dataset.py \
    --labels path/to/your/dataset/labels.json \
    --classes path/to/your/material_classes.json \
    --output plots/
```
![plots](./utils/plots/dms_distribution.png)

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