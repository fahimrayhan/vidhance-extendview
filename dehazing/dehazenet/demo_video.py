import argparse, os, time
import cv2
import numpy as np
import torch
from dehazenet import DehazeNet, dehaze_full

#real footage, no GT: side-by-side video (hazy | dehazed) + a few stills
p = argparse.ArgumentParser()
p.add_argument("--video", required=True)
p.add_argument("--ckpt", default="checkpoints/dehazenet_v19a.pth")
p.add_argument("--out", default="outputs/real")
p.add_argument("--every", type=int, default=3)        #use every n-th frame
p.add_argument("--max_frames", type=int, default=600) #frames written to the output video
p.add_argument("--start", type=float, default=0)      #start time in seconds
p.add_argument("--width", type=int, default=1280)     #resize width before dehazing
p.add_argument("--stills", type=int, default=6)
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = DehazeNet().to(device)
net.load_state_dict(torch.load(args.ckpt, map_location=device))
net.eval()

cap = cv2.VideoCapture(args.video)
fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
print(f"{args.video}: {total} frames at {fps_in:.1f} fps")

name = os.path.splitext(os.path.basename(args.video))[0]
os.makedirs(args.out, exist_ok=True)
writer, times, i, n = None, [], 0, 0
still_at = set(np.linspace(0, args.max_frames - 1, args.stills).astype(int))
while n < args.max_frames:
    ok, bgr = cap.read()
    if not ok:
        break
    i += 1
    if (i - 1) % args.every:
        continue
    h, w = bgr.shape[:2]
    bgr = cv2.resize(bgr, (args.width, round(h * args.width / w)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t0 = time.time()
    J, _ = dehaze_full(net, rgb, device, t_lb=True)
    times.append(time.time() - t0)
    side = np.concatenate([bgr, cv2.cvtColor(J, cv2.COLOR_RGB2BGR)], axis=1)
    cv2.putText(side, "input", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    cv2.putText(side, "DehazeNet v19a", (args.width + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    if writer is None:
        writer = cv2.VideoWriter(f"{args.out}/{name}_side.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps_in / args.every, (side.shape[1], side.shape[0]))
    writer.write(side)
    if n in still_at:
        cv2.imwrite(f"{args.out}/{name}_{n:04d}.jpg", side)
    n += 1
if writer is not None:
    writer.release()
print(f"{n} frames | {np.mean(times[1:]):.3f} s/frame at width {args.width} | saved {args.out}/{name}_side.mp4")
