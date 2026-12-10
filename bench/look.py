"""Runs finished models on real frames that have no haze-free reference and writes the results side by side, to look at.

    python -m bench.look out/bench/real_v1w/A_fusion/naf_none [more runs] \\
        --rgb data/public/awmm/Real/Alignment/vi --ir data/public/awmm/Real/Alignment/ir --out out/look/awmm

One image per frame: hazy input | thermal | each run. A run with a thermal input is shown twice, with the thermal
frame and with a flat one, so that what the thermal camera adds can be seen. Frames are matched by file name; the
thermal frame must already be registered to the visible one (it is resized to it). Without --ir every run gets a
flat thermal frame. Each frame also gets two numbers without a reference, printed as a mean per column:

    contrast   standard deviation of the luminance (0-1). Haze lowers it
    edges      mean gradient magnitude of the luminance. Haze lowers it, noise and halos raise it

They say how much a model changes the frame, not whether the change is right. With --ir there is a third:

    targets    share of the things that stand out in the thermal frame (edges.thermal_boxes: warm or cold against
               their surroundings) that also stand out in the panel (CNR of at least 1, edges.box_cnr), and their
               mean CNR. It asks whether a target is shown, not whether the frame is right

--classic laplacian_pyramid adds the traditional fusion of classic.py, applied to the first run's output and the thermal frame.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import classic
from .edges import box_cnr, thermal_boxes
from .engine import CL, DEV, at, predict, u8
from .models import build, uses_ir

IMG = ('.png', '.jpg', '.jpeg', '.bmp')


def stats(im):
    y = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return float(y.std()), float(np.hypot(cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1)).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='run folders holding metrics.json (+ best.pt); folder@0.5 runs it on the frame at half size')
    ap.add_argument('--rgb', required=True, help='folder of hazy frames')
    ap.add_argument('--ir', help='folder of registered thermal frames with the same file names')
    ap.add_argument('--out', required=True)
    ap.add_argument('--long-side', type=int, default=1280, help='frames are reduced to this size first')
    ap.add_argument('--limit', type=int, help='only the first n frames')
    ap.add_argument('--classic', nargs='*', default=[], help='the traditional fusion of classic.py: laplacian_pyramid')
    ap.add_argument('--tile', type=int, help='default: as each run was scored; 0 = the whole frame at once')
    a = ap.parse_args()
    nets = []
    for run in a.runs:
        tail = ''.join(run.partition('@')[1:])
        run, scale, detail = at(run)
        run = Path(run)
        m = json.loads((run / 'metrics.json').read_text())
        net = build(m['spec']).to(DEV).to(memory_format=CL).eval()
        if (run / 'best.pt').exists():
            net.load_state_dict(torch.load(run / 'best.pt', map_location=DEV))
        label = '/'.join(run.parts[-3:]) + tail
        modes = ('thermal', 'flat') if uses_ir(m['spec']) and a.ir else ('flat',)
        nets += [(label + (' + thermal' if mode == 'thermal' else ' (flat thermal)' if uses_ir(m['spec']) else ''), net, mode, m['cfg']['tile'] if a.tile is None else a.tile, scale, detail)
                 for mode in modes]
    files = sorted(f for f in Path(a.rgb).iterdir() if f.suffix.lower() in IMG)[:a.limit]
    ir = {f.stem: f for f in Path(a.ir).iterdir() if f.suffix.lower() in IMG} if a.ir else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fusers = {n: classic.load(n) for n in (classic.NAMES if a.classic == ['all'] else a.classic)}
    labels = [n[0] for n in nets] + [nets[0][0] + ' + ' + n for n in fusers]
    cols, table, cnr = ['input', 'thermal'] + labels, [], {}
    for f in files:
        rgb = cv2.cvtColor(cv2.imread(str(f), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        s = a.long_side / max(rgb.shape[:2])
        if s < 1:
            rgb = cv2.resize(rgb, (round(rgb.shape[1] * s), round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
        th = cv2.resize(cv2.imread(str(ir[f.stem]), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_LINEAR) if f.stem in ir \
            else np.full((h, w), 128, np.uint8)
        I = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(DEV)
        T = torch.from_numpy(th)[None, None].float().div(255).to(DEV)
        panels, row = [rgb, np.repeat(th[..., None], 3, 2)], [stats(rgb)]
        for label, net, mode, tile, scale, detail in nets:
            p = u8(predict(net, I, T if mode == 'thermal' else torch.full_like(T, T.mean().item()), tile, scale=scale, detail=detail))
            panels.append(p)
            row.append(stats(p))
        th3 = np.repeat(th[..., None], 3, 2)
        for n, fuse in fusers.items():
            panels.append(np.ascontiguousarray(fuse(np.ascontiguousarray(panels[2][..., ::-1]), th3)[..., ::-1]))
            row.append(stats(panels[-1]))
        table.append(row)
        boxes = thermal_boxes(th) if f.stem in ir else []
        for p, label in zip(panels, cols):
            cnr.setdefault(label, []).extend(box_cnr(p, boxes))
        for p, label in zip(panels, cols):
            cv2.putText(p, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(p, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / (f.stem + '.jpg')), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    t = np.array(table).mean(0)
    print('%d frames -> %s\n%-58s contrast   edges' % (len(files), out, ''))
    n = len(cnr['input'])
    print('%d things stand out in the thermal frames' % n)
    for label, (c, e) in zip([cols[0]] + cols[2:], t):
        v = np.array(cnr[label])
        print('%-58s %.3f      %.4f' % (label[-58:], c, e) + ('    targets %3.0f %%, mean CNR %.2f' % (100 * np.nanmean(v >= 1), np.nanmean(v)) if n else ''))
    if n:
        v = np.array(cnr['thermal'])
        print('%-58s                      targets %3.0f %%, mean CNR %.2f' % ('thermal frame', 100 * np.nanmean(v >= 1), np.nanmean(v)))


if __name__ == '__main__':
    main()
