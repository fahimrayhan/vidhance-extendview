import argparse, glob
import numpy as np
import torch
from PIL import Image
from dehazenet import DehazeNet, dehaze_full

#export the network (t and A) to ONNX; resizing, guided filter and recovery stay in numpy / OpenCV (dehaze_onnx.py)
p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="checkpoints/dehazenet_v19a.pth")
p.add_argument("--out", default="checkpoints/dehazenet_v19a.onnx")
p.add_argument("--check", default=None)          #folder of hazy images: compare ONNX pipeline with PyTorch dehaze_full
args = p.parse_args()

net = DehazeNet()
net.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
net.eval()
x = torch.rand(1, 3, 384, 512)
torch.onnx.export(net, x, args.out, input_names=["image"], output_names=["t", "A"], opset_version=17,
                  dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "t": {0: "batch", 2: "height", 3: "width"}, "A": {0: "batch"}})
print("saved", args.out)

import onnxruntime as ort
from dehaze_onnx import Dehazer
sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
t_onnx, A_onnx = sess.run(None, {"image": x.numpy()})
with torch.no_grad():
    t_pt, A_pt = net(x)
print(f"network: max |t diff| {np.abs(t_onnx - t_pt.numpy()).max():.2e}, max |A diff| {np.abs(A_onnx - A_pt.numpy()).max():.2e}")

if args.check:
    dh = Dehazer(args.out, providers=["CPUExecutionProvider"])
    for f in sorted(glob.glob(f"{args.check}/*"))[:5]:
        rgb = np.asarray(Image.open(f).convert("RGB"))
        ref, _ = dehaze_full(net, rgb, torch.device("cpu"), t_lb=True)
        out = dh(rgb)
        mse = np.mean((out.astype(np.float64) - ref) ** 2)
        print(f"{f.split('/')[-1]}: ONNX vs PyTorch PSNR {10 * np.log10(255 ** 2 / max(mse, 1e-10)):.1f} dB, max diff {np.abs(out.astype(int) - ref).max()}")
