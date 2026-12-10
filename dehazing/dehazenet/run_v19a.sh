#!/bin/bash
#SBATCH -A uppmax2026-1-266
#SBATCH -p haswell
#SBATCH --gpus=t4:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -J dehazenet_v19a
#SBATCH -o logs/%x_%j.out

#v19a: train on RESIDE OTS + O-HAZE (no Blender), then evaluate on Blender batch 6
source venv/bin/activate

python train.py --cache data/train_cache_ots_ohaze.npz --ckpt checkpoints/dehazenet_v19a.pth \
    --w_phys 0.1 --tint 0.25 --dim_min 0.3 --w_ssim 0.2
python infer.py --ckpt checkpoints/dehazenet_v19a.pth --tlb --data data/b6 --out outputs/b6/v19a
python eval.py --data data/b6 --outputs outputs/b6 --new v19a
