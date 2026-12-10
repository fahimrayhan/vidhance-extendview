import argparse, os
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

#PSNR (RGB) and SSIM (per channel, averaged) for hazy input and model outputs, all frames
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)                  #folder with hazy/ and GT/
p.add_argument("--outputs", nargs="+", required=True)    #name=folder pairs, e.g. v19a=outputs/b9/v19a
p.add_argument("--every", type=int, default=1)
p.add_argument("--csv", default=None)
args = p.parse_args()

src = {"hazy": os.path.join(args.data, "hazy"), **dict(o.split("=", 1) for o in args.outputs)}
names = sorted(os.listdir(os.path.join(args.data, "GT")))[::args.every]
rows = []
for i, n in enumerate(names):
    gt = np.asarray(Image.open(os.path.join(args.data, "GT", n)).convert("RGB"))
    for m, d in src.items():
        im = np.asarray(Image.open(os.path.join(d, n)).convert("RGB"))
        rows.append((m, n, i * 3 // len(names), psnr(gt, im), ssim(gt, im, channel_axis=2)))
d = pd.DataFrame(rows, columns=["method", "image", "part", "psnr", "ssim"])
if args.csv:
    d.to_csv(args.csv, index=False)
print(f"{len(names)} frames")
print(d.groupby("method", sort=False)[["psnr", "ssim"]].mean().round(3).to_string())
print("\nPSNR by part (0 = start, 1 = middle, 2 = end)")
print(d.pivot_table(index="part", columns="method", values="psnr").round(2).to_string())
