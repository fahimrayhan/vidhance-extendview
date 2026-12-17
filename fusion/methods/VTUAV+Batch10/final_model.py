"""Final model: FFA-Net dehazing + thermal post-processing (hp1 + night fill gated), one script from frames to output.

    foggy RGB ──► FFA-Net (ffa_vtuav.pt) ──► O ─┐
    thermal ───► registration to the RGB ───► T ─┼──► thermal_post.apply(hp=1, fill=.7, fc0=.015) ──► output
    foggy RGB ──► transmission t (dark channel) ─┘

RFN-Nest is not used: on VTUAV val it adds 0.2-0.3 dB and no visible thermal, on batch_10 it costs 1.5 dB (dark halos
on bright snow) and it is 28 % of the compute. The thermal in the output comes from the post-processing (see
thermal_post.py for the operators, strong_thermal.py for the presets).

Usage, from the repo root:
    # a clip in the batch layout (visible_fog/, infrared/, annotations.json): registration fitted from the boxes
    python fusion/methods/VTUAV+Batch10/final_model.py --clip <batch>/<clip> --out out/<clip> --video
    # any pair of frame folders or videos, thermal already aligned with the RGB (only resized to it)
    python fusion/methods/VTUAV+Batch10/final_model.py --rgb foggy/ --ir thermal/ --out out/ --png
Options: --size 640x512 (process at that size: 4x faster), --no_tta (4x faster, as in bench_speed.py), --preset,
--reg ax,bx,ay,by (thermal x = ax * rgb x + bx, same for y, in pixels of the original frames), --save_ffa,
--max N, --weights. The evaluated setting is the default: full size, TTA, 512 px tiles.
"""
import argparse, json, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch, torch.nn as nn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import thermal_post as tp
from strong_thermal import PRESETS

IMG = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
VID = ('.mp4', '.avi', '.mov', '.mkv')


# ---------------------------------------------------------------- FFA-Net (as in VTUAV+Batch6/combinations.ipynb)
class PALayer(nn.Module):
    def __init__(s, c):
        super().__init__(); s.pa = nn.Sequential(nn.Conv2d(c, c // 8, 1), nn.ReLU(True), nn.Conv2d(c // 8, 1, 1), nn.Sigmoid())
    def forward(s, x): return x * s.pa(x)
class CALayer(nn.Module):
    def __init__(s, c):
        super().__init__(); s.ca = nn.Sequential(nn.Conv2d(c, c // 8, 1), nn.ReLU(True), nn.Conv2d(c // 8, c, 1), nn.Sigmoid())
    def forward(s, x): return x * s.ca(x.mean((2, 3), keepdim=True))
class Block(nn.Module):
    def __init__(s, d):
        super().__init__(); s.conv1, s.conv2 = nn.Conv2d(d, d, 3, padding=1), nn.Conv2d(d, d, 3, padding=1)
        s.act1 = nn.ReLU(True); s.calayer, s.palayer = CALayer(d), PALayer(d)
    def forward(s, x): return s.palayer(s.calayer(s.conv2(s.act1(s.conv1(x)) + x))) + x
class Group(nn.Module):
    def __init__(s, d, n):
        super().__init__(); s.gp = nn.Sequential(*[Block(d) for _ in range(n)], nn.Conv2d(d, d, 3, padding=1))
    def forward(s, x): return s.gp(x) + x
class FFA(nn.Module):
    """Input RGB in [0, 1]; the official normalisation is applied inside; the fine-tuned weights output [0, 1]."""
    def __init__(s, d=64, n=19):
        super().__init__(); s.g1, s.g2, s.g3 = Group(d, n), Group(d, n), Group(d, n)
        s.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(d * 3, d // 16, 1), nn.ReLU(True), nn.Conv2d(d // 16, d * 3, 1), nn.Sigmoid())
        s.palayer = PALayer(d); s.pre = nn.Sequential(nn.Conv2d(3, d, 3, padding=1))
        s.post = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.Conv2d(d, 3, 3, padding=1))
    def forward(s, x):
        mean = x.new_tensor([.64, .6, .58]).view(1, 3, 1, 1); std = x.new_tensor([.14, .15, .152]).view(1, 3, 1, 1)
        x1 = (x - mean) / std; r1 = s.g1(s.pre(x1)); r2 = s.g2(r1); r3 = s.g3(r2)
        w = s.ca(torch.cat([r1, r2, r3], 1)).view(-1, 3, 64)[..., None, None]
        return s.post(s.palayer(w[:, 0] * r1 + w[:, 1] * r2 + w[:, 2] * r3)) + x1


@torch.no_grad()
def forward(net, I, tile=512, ov=64):
    """Full frame in tile x tile pieces with feathered overlap, as in the evaluation (FFA's channel attention pools over
    its input, so tiling changes the output slightly: keep 512 to reproduce the reported numbers; 0 = whole frame)."""
    H, W = I.shape[-2:]; cuda = I.is_cuda
    amp = lambda: torch.autocast('cuda', torch.float16, enabled=cuda)
    if not tile or max(H, W) <= tile:
        with amp(): return net(I).float()
    ph, pw = max(tile - H, 0), max(tile - W, 0)
    I = torch.nn.functional.pad(I, (0, pw, 0, ph), 'replicate'); h, w = I.shape[-2:]
    r = torch.ones(tile, device=I.device); e = torch.linspace(0, 1, ov + 2, device=I.device)[1:-1]; r[:ov], r[-ov:] = e, e.flip(0)
    win = r[:, None] * r[None]; out, ws = torch.zeros_like(I), torch.zeros(1, 1, h, w, device=I.device)
    pos = lambda n: sorted({*range(0, n - tile + 1, tile - ov), n - tile})
    for y in pos(h):
        for x in pos(w):
            with amp(): o = net(I[..., y:y + tile, x:x + tile])
            out[..., y:y + tile, x:x + tile] += o.float() * win; ws[..., y:y + tile, x:x + tile] += win
    return (out / ws)[..., :H, :W]


def dehaze(net, rgb, dev, tta=True, tile=512):
    """RGB float32 (H, W, 3) in [0, 1] -> FFA output, same shape. TTA: mean over the 4 flips."""
    I = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(dev)
    fl = [(), (3,), (2,), (2, 3)] if tta else [()]
    o = sum(forward(net, I.flip(f), tile).flip(f) for f in fl) / len(fl)
    return o.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()


# ---------------------------------------------------------------- registration (as in thermal.ipynb)
def boxes(o):
    if isinstance(o, dict):
        if 'bbox_visible' in o and 'bbox_thermal' in o: yield o['bbox_visible'], o['bbox_thermal']
        for v in o.values(): yield from boxes(v)
    elif isinstance(o, list):
        for v in o: yield from boxes(v)


def registration(ann, w, h):
    """Linear map RGB pixel -> thermal pixel, per axis, fitted on the visible / thermal box pairs of annotations.json."""
    pr = list(boxes(json.loads(Path(ann).read_text())))
    if not pr: raise ValueError('no bbox_visible / bbox_thermal pairs in %s' % ann)
    v, t = np.array([p[0] for p in pr], float), np.array([p[1] for p in pr], float); out = []
    for cols, size in (([0, 2], w), ([1, 3], h)):
        a, b = v[:, cols].ravel(), t[:, cols].ravel(); keep = (a > .5) & (a < size - .5); a, b = a[keep], b[keep]
        m, c = np.polyfit(a, b, 1); e = np.abs(m * a + c - b)
        if e.max() > 1: ok = e <= 1; assert ok.mean() >= .9, ann; m, c = np.polyfit(a[ok], b[ok], 1); e = np.abs(m * a[ok] + c - b[ok])
        assert e.max() <= 1, 'registration does not fit: %s' % ann; out += [m, c]
    return out


def register(th, reg, w, h):
    ax, bx, ay, by = reg
    mx = np.tile((ax * (np.arange(w) + .5) + bx - .5).astype(np.float32), (h, 1))
    my = np.tile((ay * (np.arange(h) + .5) + by - .5).astype(np.float32)[:, None], (1, w))
    return cv2.remap(th, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- input / output
def frames(src, gray=False):
    """Frames of a folder of images (sorted by name) or of a video, as uint8 BGR (or grey)."""
    src = Path(src)
    if src.is_dir():
        for f in sorted(p for p in src.iterdir() if p.suffix.lower() in IMG and not p.name.startswith('._')):
            im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
            if im is None: raise IOError('unreadable frame: %s' % f)
            yield f.stem, im
    elif src.suffix.lower() in VID:
        cap = cv2.VideoCapture(str(src)); i = 0
        while True:
            ok, im = cap.read()
            if not ok: break
            yield '%06d' % i, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if gray else im; i += 1
    else: raise ValueError('%s: not a folder of images or a video (%s)' % (src, ', '.join(VID)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--clip', type=Path, help='clip folder with visible_fog/, infrared/ and annotations.json')
    ap.add_argument('--rgb', type=Path, help='foggy RGB: folder of frames or video')
    ap.add_argument('--ir', type=Path, help='thermal: folder of frames or video, same number of frames')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--weights', type=Path, default=Path('~/final_model_results/ffa_vtuav.pt'),
                    help='FFA-Net fine-tuned on VTUAV (combinations.ipynb); on the cluster WORK/ffa_vtuav.pt')
    ap.add_argument('--preset', default='night_gated', help='post-processing preset of strong_thermal.py (plain = FFA only)')
    ap.add_argument('--reg', help='ax,bx,ay,by: thermal = a * rgb + b per axis, in pixels; default: from --clip '
                                  'annotations, else the thermal is only resized to the RGB')
    ap.add_argument('--size', help='WxH to process at, e.g. 640x512 (the thermal resolution); default: RGB size')
    ap.add_argument('--no_tta', action='store_true', help='no flip averaging: 4x faster, slightly less clean')
    ap.add_argument('--tile', type=int, default=512, help='FFA tile size (0 = whole frame)')
    ap.add_argument('--png', action='store_true', help='write <out>/frames/<name>.png')
    ap.add_argument('--video', action='store_true', help='write <out>/output.mp4')
    ap.add_argument('--fps', type=float, default=30)
    ap.add_argument('--save_ffa', action='store_true', help='also write the FFA output before post-processing')
    ap.add_argument('--max', type=int, default=0, help='process only the first N frames')
    a = ap.parse_args()
    if a.clip: a.rgb, a.ir = a.rgb or a.clip / 'visible_fog', a.ir or a.clip / 'infrared'
    if not (a.rgb and a.ir): ap.error('give --clip, or --rgb and --ir')
    if a.preset not in PRESETS: ap.error('unknown preset %s: %s' % (a.preset, ', '.join(PRESETS)))
    if not (a.png or a.video): a.png = True
    params = PRESETS[a.preset]

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = FFA(); net.load_state_dict(torch.load(a.weights.expanduser(), map_location='cpu', weights_only=True))
    net = net.to(dev).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.png: (a.out / 'frames').mkdir(exist_ok=True)
    if a.save_ffa: (a.out / 'ffa').mkdir(exist_ok=True)
    print('device %s, preset %s %s, TTA %s, tile %s' % (dev, a.preset, params, not a.no_tta, a.tile), flush=True)

    reg, writer, n, t_net, t_post, t0 = None, None, 0, 0., 0., time.time()
    for (name, bgr), (_, th) in zip(frames(a.rgb), frames(a.ir, gray=True)):
        h, w = bgr.shape[:2]
        if reg is None:                                         # fixed for the clip
            ann = a.clip / 'annotations.json' if a.clip else None
            reg = ([float(v) for v in a.reg.split(',')] if a.reg else
                   registration(ann, w, h) if ann and ann.exists() else
                   [th.shape[1] / w, 0., th.shape[0] / h, 0.])
            print('frames %dx%d, thermal %dx%d, registration %s' % (w, h, th.shape[1], th.shape[0], np.round(reg, 4)), flush=True)
        T8 = register(th, reg, w, h)
        if a.size:                                              # registration is done at the original size, then both are resized
            W, H = map(int, a.size.lower().split('x'))
            bgr, T8 = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.resize(T8, (W, H), interpolation=cv2.INTER_AREA)
        fog = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        T = T8.astype(np.float32) / 255

        t = time.time()
        O = dehaze(net, fog, dev, not a.no_tta, a.tile)
        if dev == 'cuda': torch.cuda.synchronize()
        t_net += time.time() - t; t = time.time()
        O = tp.u8(O).astype(np.float32) / 255                    # 8-bit, as the evaluated cache
        out = tp.apply(O, T, tp.transmission(fog), tp.local_contrast(fog), **params) if params else O
        t_post += time.time() - t

        res = cv2.cvtColor(tp.u8(out), cv2.COLOR_RGB2BGR)
        if a.png: cv2.imwrite(str(a.out / 'frames' / (name + '.png')), res)
        if a.save_ffa: cv2.imwrite(str(a.out / 'ffa' / (name + '.png')), cv2.cvtColor(tp.u8(O), cv2.COLOR_RGB2BGR))
        if a.video:
            if writer is None: writer = cv2.VideoWriter(str(a.out / 'output.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), a.fps, res.shape[1::-1])
            writer.write(res)
        n += 1
        if n % 20 == 0: print('%d frames  %.0f s' % (n, time.time() - t0), flush=True)
        if a.max and n >= a.max: break
    if writer is not None: writer.release()
    if not n: raise SystemExit('no frames read from %s and %s' % (a.rgb, a.ir))
    print('%d frames -> %s   per frame: FFA %.0f ms, post-processing %.0f ms (CPU)' % (n, a.out, t_net / n * 1000, t_post / n * 1000))


if __name__ == '__main__':
    main()
