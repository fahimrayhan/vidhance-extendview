#!/bin/bash
#SBATCH -A uppmax2026-1-266
#SBATCH -p haswell
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 1:00:00
#SBATCH -J b10
#SBATCH -o logs/%x_%j.out

#DehazeNet v19a (ONNX, CPU only, 8 cores) on Blender batch 10: dehazed frames, PSNR/SSIM per clip, fps, videos
source venv/bin/activate
mkdir -p outputs/b10
python -c "from PIL import Image; import glob; f = sorted(glob.glob('data/b10_all/hazy/*'))[0]; print('resolution', Image.open(f).size)"
python dehaze_onnx.py --input data/b10_all/hazy --out outputs/b10/v19a_onnx
python quick_eval.py --data data/b10_all --outputs v19a_onnx=outputs/b10/v19a_onnx --csv outputs/b10/quick_eval.csv
python -c "
import pandas as pd
d = pd.read_csv('outputs/b10/quick_eval.csv')
d['clip'] = d['image'].str.split('__').str[0]
s = d.pivot_table(index='clip', columns='method', values=['psnr', 'ssim']).round(3)
print(s.to_string())
print(d.groupby('method')[['psnr', 'ssim']].mean().round(3).to_string())
s.to_csv('outputs/b10/summary_per_clip.csv')
"
python make_videos.py
