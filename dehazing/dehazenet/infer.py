import argparse, glob, os, time
import numpy as np
import torch
from PIL import Image
from dehazenet import DehazeNet, HighPassResidual, dehaze_full, dehaze_fast

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--data", required=True)          #folder with hazy/ and GT/
p.add_argument("--out", required=True)
p.add_argument("--tmax", type=float, default=1.0)
p.add_argument("--res", default=None)            #residual checkpoint, optional
p.add_argument("--tlb", action="store_true")     #t lower bound, no black clipping
p.add_argument("--a_ckpt", default=None)         #take A from this checkpoint instead
p.add_argument("--a_grey", action="store_true")  #average A over the 3 channels
p.add_argument("--fast", action="store_true")    #all-GPU inference (final model), same as --tlb
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = DehazeNet().to(device)
net.load_state_dict(torch.load(args.ckpt, map_location=device))
net.eval()
res = None
a_net = None
if args.a_ckpt:
    a_net = DehazeNet().to(device)
    a_net.load_state_dict(torch.load(args.a_ckpt, map_location=device))
    a_net.eval()
if args.res:
    res = HighPassResidual().to(device)
    res.load_state_dict(torch.load(args.res, map_location=device))
    res.eval()

os.makedirs(args.out, exist_ok=True)
times = []
for path in sorted(glob.glob(f"{args.data}/hazy/*")):
    hazy = np.asarray(Image.open(path).convert("RGB"))
    t0 = time.time()
    if args.fast:
        pred, _ = dehaze_fast(net, hazy, device)
    else:
        pred, _ = dehaze_full(net, hazy, device, args.tmax, res, args.tlb, a_net, args.a_grey)
    times.append(time.time() - t0)
    Image.fromarray(pred).save(f"{args.out}/{os.path.basename(path)}")

h, w = hazy.shape[:2]
dt = np.mean(times[1:])                          #first image is warm-up
print(f"{args.out} | {len(times)} images | {w}x{h} | {dt:.3f}s/img | {1 / dt:.1f} fps")
