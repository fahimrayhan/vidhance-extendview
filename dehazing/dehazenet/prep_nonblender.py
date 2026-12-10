import argparse, glob, io, os, random, re, zipfile
import numpy as np
from PIL import Image

#training cache without Blender data: RESIDE OTS (synthetic) + O-HAZE (real), same format as the Blender cache
p = argparse.ArgumentParser()
p.add_argument("--ots_hazy", required=True)        #folder or .zip with OTS hazy images, named <id>_<A>_<beta>.jpg
p.add_argument("--ots_clear", required=True)       #folder or .zip with OTS clear images, named <id>.jpg / .png
p.add_argument("--ohaze", default=None)            #O-HAZE folder with hazy/ and GT/ (or *_hazy / *_GT files)
p.add_argument("--n_ots", type=int, default=1500)  #max number of OTS scenes
p.add_argument("--per_scene", type=int, default=3) #hazy versions (different A, beta) per OTS scene
p.add_argument("--ohaze_repeat", type=int, default=5)
p.add_argument("--size", type=int, nargs=2, default=[384, 512])   #h w
p.add_argument("--out", default="data/train_cache_nonblender.npz")
args = p.parse_args()
random.seed(0)
H, W = args.size


zips = {}


def listing(src):
    #image paths in a folder or a zip (read in place, no extraction: keeps the file count low)
    if src.endswith(".zip"):
        z = zips.setdefault(src, zipfile.ZipFile(src))
        return [f"{src}::{n}" for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")) and "__MACOSX" not in n]
    return glob.glob(os.path.join(src, "**", "*"), recursive=True)


def load(path):
    #resize to cover H x W, then center crop
    if "::" in path:
        src, name = path.split("::", 1)
        path = io.BytesIO(zips[src].read(name))
    im = Image.open(path).convert("RGB")
    s = max(H / im.height, W / im.width)
    im = im.resize((max(W, round(im.width * s)), max(H, round(im.height * s))), Image.BICUBIC)
    l, t = (im.width - W) // 2, (im.height - H) // 2
    return np.asarray(im.crop((l, t, l + W, t + H)))


clear = {os.path.splitext(os.path.basename(f))[0]: f for f in listing(args.ots_clear)}
hazy = {}
for f in listing(args.ots_hazy):
    sid = os.path.basename(f).split("_")[0]
    if sid in clear:
        hazy.setdefault(sid, []).append(f)
ids = sorted(hazy)
print(len(clear), "OTS clear,", sum(len(v) for v in hazy.values()), "OTS hazy matched,", len(ids), "scenes")
ids = random.sample(ids, min(args.n_ots, len(ids)))

hz, gt = [], []
for sid in ids:
    g = load(clear[sid])
    for f in random.sample(hazy[sid], min(args.per_scene, len(hazy[sid]))):
        hz.append(load(f))
        gt.append(g)
print(len(hz), "OTS pairs")

if args.ohaze:
    files = sorted(glob.glob(os.path.join(args.ohaze, "**", "*"), recursive=True))
    pairs = {}
    for f in files:
        m = re.match(r"(\d+)_outdoor_(hazy|GT)\.", os.path.basename(f))
        if m:
            pairs.setdefault(m.group(1), {})[m.group(2)] = f
    pairs = [v for v in pairs.values() if len(v) == 2]
    for v in pairs:
        h, g = load(v["hazy"]), load(v["GT"])
        for _ in range(args.ohaze_repeat):
            hz.append(h)
            gt.append(g)
    print(len(pairs), "O-HAZE pairs x", args.ohaze_repeat)

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
np.savez(args.out, hazy=np.stack(hz), gt=np.stack(gt))
print("saved", args.out, np.stack(hz).shape)
