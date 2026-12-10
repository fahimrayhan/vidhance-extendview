#!/bin/bash
#SBATCH -A uppmax2026-1-266
#SBATCH -p haswell
#SBATCH --gpus=t4:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 3:00:00
#SBATCH -J b9
#SBATCH -o logs/%x_%j.out

#v19a on Blender batch 9, then fine-tune v19a on 6 batch 9 scenes (v20) and test on the 3 held-out scenes, batch 6 and real footage
#data/b9_all, data/b9_train, data/b9_test: hazy/ = visible_fog, GT/ = visible_no_fog_foglit, files named <scene>_<file>
#train: field, forest, town (summer + snow) | test: treeline_summer, treeline_snow, night_lights
source venv/bin/activate
mkdir -p outputs/b9 outputs/b6

python infer.py --ckpt checkpoints/dehazenet_v19a.pth --tlb --data data/b9_all --out outputs/b9/v19a_all
python quick_eval.py --data data/b9_all --outputs v19a=outputs/b9/v19a_all --csv outputs/b9/quick_eval_all.csv

python prep_pairs.py --data data/b9_train --out data/train_cache_b9.npz
python train.py --cache data/train_cache_b9.npz --init checkpoints/dehazenet_v19a.pth \
    --ckpt checkpoints/dehazenet_v20.pth --lr 1e-4 --epochs 10 \
    --w_phys 0.1 --tint 0.25 --dim_min 0.3 --w_ssim 0.2

python infer.py --ckpt checkpoints/dehazenet_v19a.pth --tlb --data data/b9_test --out outputs/b9/v19a_test
python infer.py --ckpt checkpoints/dehazenet_v20.pth --tlb --data data/b9_test --out outputs/b9/v20_test
python quick_eval.py --data data/b9_test --outputs v19a=outputs/b9/v19a_test v20=outputs/b9/v20_test --csv outputs/b9/quick_eval_test.csv

python infer.py --ckpt checkpoints/dehazenet_v20.pth --tlb --data data/b6 --out outputs/b6/v20
python quick_eval.py --data data/b6 --outputs v19a=outputs/b6/v19a v20=outputs/b6/v20 --every 4 --csv outputs/b6/quick_eval_v19a_v20.csv

python demo_video.py --video haze_test.mp4 --ckpt checkpoints/dehazenet_v20.pth --start 140 --max_frames 2600 --out outputs/real_fog_v20
