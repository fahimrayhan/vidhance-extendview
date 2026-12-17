import argparse, glob, json, os
import cv2
import numpy as np

#one video per clip: input | DehazeNet | GT side by side (with labels), and the dehazed output alone
p = argparse.ArgumentParser()
p.add_argument("--hazy", default="data/b10_all/hazy")
p.add_argument("--gt", default="data/b10_all/GT")
p.add_argument("--pred", default="outputs/b10/v19a_onnx")
p.add_argument("--out", default="outputs/b10/videos")
p.add_argument("--raw", default="raw/batch_10")
p.add_argument("--name", default="DehazeNet v19a")
p.add_argument("--panel", type=int, default=640)     #width of each panel in the comparison video
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)


def label(img, text):
    cv2.rectangle(img, (0, 0), (16 * len(text) + 20, 40), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


clips = sorted({os.path.basename(f).split("__")[0] for f in glob.glob(f"{args.pred}/*")})
for clip in clips:
    cj = json.load(open(f"{args.raw}/{clip}/clip.json"))
    fps = float(cj.get("fps", 10))
    frames = sorted(glob.glob(f"{args.pred}/{clip}__*"))
    w_out = w_cmp = None
    for f in frames:
        name = os.path.basename(f)
        pred = cv2.imread(f)
        h, w = pred.shape[:2]
        size = (args.panel, round(h * args.panel / w))
        panels = [label(cv2.resize(cv2.imread(f"{d}/{name}"), size, interpolation=cv2.INTER_AREA), t)
                  for d, t in ((args.hazy, "input"), (args.pred, args.name), (args.gt, "ground truth"))]
        cmp = np.hstack(panels)
        if w_out is None:
            four = cv2.VideoWriter_fourcc(*"mp4v")
            w_out = cv2.VideoWriter(f"{args.out}/{clip}_dehazed.mp4", four, fps, (w, h))
            w_cmp = cv2.VideoWriter(f"{args.out}/{clip}_compare.mp4", four, fps, cmp.shape[1::-1])
        w_out.write(pred)
        w_cmp.write(cmp)
    w_out.release()
    w_cmp.release()
    print(clip, len(frames), "frames at", fps, "fps")
