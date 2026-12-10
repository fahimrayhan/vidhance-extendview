import argparse, glob, os
import numpy as np
from PIL import Image

#training cache from a folder pair hazy/ + GT/ (e.g. a Blender batch), same format as the other caches
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)          #folder with hazy/ and GT/, same file names
p.add_argument("--every", type=int, default=1)   #use every n-th frame
p.add_argument("--size", type=int, nargs=2, default=[384, 512])   #h w
p.add_argument("--out", required=True)
args = p.parse_args()
H, W = args.size

load = lambda f: np.asarray(Image.open(f).convert("RGB").resize((W, H), Image.BICUBIC))
names = sorted(os.listdir(os.path.join(args.data, "GT")))[::args.every]
hz = np.stack([load(os.path.join(args.data, "hazy", n)) for n in names])
gt = np.stack([load(os.path.join(args.data, "GT", n)) for n in names])
np.savez(args.out, hazy=hz, gt=gt)
print("saved", args.out, hz.shape)
