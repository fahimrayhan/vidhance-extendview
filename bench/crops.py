"""Sheets of crops around people in dense fog, to look at what a model shows of them.

    python -m bench.crops "plain dehazer=out/bench/real_v1w/A_fusion/naf_dual" \\
        "thermal edges=out/bench/fuse_gmaxc30/A_fusion/naf_dual" \\
        --test data/batch_9 --test-list bench/splits/batch_9_subset.txt --out out/look/people.jpg

One row per person: hazy input | thermal frame | each run (label=run folder) | fog-free render. The people are picked
by rule, not by result: annotated figures with a visible transmission below --transmission that stand out in the
thermal frame (CNR of at least --cnr, edges._cnr) and are at least 16 px on the short side; one per still, then a
seeded random sample of --n of them. PSNR and SSIM do not show whether such a person is visible, and the edge scores
of edges.py do not show how: a colour cast or a filled shape in place of an outline is only seen here.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from . import data as D, edges as E
from .engine import DEV, model, u8


def people(items, transmission, cnr):
    """[(item, box, visible transmission, thermal CNR)]: the first figure of each still that fits the rule."""
    out = []
    for it in items:
        obs = [(b, tv) for kind, b, tv, tt in E.objects(it) if kind == 'figure' and tv < transmission and min(b[2] - b[0], b[3] - b[1]) >= 16]
        if not obs:
            continue
        y = E.luma(D.load(it)[1], 1, 0)[0, 0]
        for b, tv in obs:
            b = [int(round(v)) for v in b]
            w, h = b[2] - b[0], b[3] - b[1]
            c = E._cnr(y, b, [max(b[0] - w, 0), max(b[1] - h, 0), min(b[2] + w, y.shape[1]), min(b[3] + h, y.shape[0])])
            if c >= cnr:
                out.append((it, b, tv, c))
                break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='<label>=<run folder holding metrics.json and best.pt>')
    ap.add_argument('--test', required=True)
    ap.add_argument('--test-list')
    ap.add_argument('--out', required=True, help='the sheet, a .jpg')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--transmission', type=float, default=.3)
    ap.add_argument('--cnr', type=float, default=2.)
    ap.add_argument('--size', type=int, default=288, help='side of a panel in the sheet')
    ap.add_argument('--classic', nargs='*', default=[], help="the traditional fusion of classic.py (laplacian_pyramid): applied to the first "
                    "run's output and the thermal frame")
    ap.add_argument('--change', action='store_true', help='after each run a panel of what the thermal frame changed: 4 x |output - output '
                    'with a flat thermal frame|, so an outline, a filled shape and a change of the background can be told apart')
    a = ap.parse_args()
    items = D.discover(a.test)
    if a.test_list:
        want = set(Path(a.test_list).read_text().split())
        items = [i for i in items if i['hazy'].parent.parent.name + '/' + i['name'] in want]
    cands = people(items, a.transmission, a.cnr)
    print(len(cands), 'stills with a person in dense fog that stands out in the thermal frame')
    r = np.random.default_rng(a.seed)
    pick = [cands[i] for i in sorted(r.choice(len(cands), min(a.n, len(cands)), replace=False))]
    nets = []
    for arg in a.runs:
        label, run = arg.split('=', 1)
        nets.append((label, model(run)[2]))
    fusers = {}
    if a.classic:
        from . import classic
        fusers = {n: classic.load(n) for n in (classic.NAMES if a.classic == ['all'] else a.classic)}
    rows = []
    for it, b, tv, c in pick:
        hazy, ir, clear = D.load(it)
        H, W = ir.shape
        I = torch.from_numpy(hazy).permute(2, 0, 1)[None].float().div(255).to(DEV)
        T = torch.from_numpy(ir)[None, None].float().div(255).to(DEV)
        side = int(np.clip(3 * max(b[2] - b[0], b[3] - b[1]), 128, 400))
        x0 = int(np.clip((b[0] + b[2]) // 2 - side // 2, 0, W - side))
        y0 = int(np.clip((b[1] + b[3]) // 2 - side // 2, 0, H - side))
        ims = [('hazy input', hazy), ('thermal frame', np.repeat(ir[..., None], 3, 2))]
        with torch.no_grad():
            for label, fn in nets:
                o = fn(I, T)
                ims.append((label, u8(o)))
                if a.change:
                    d = (o - fn(I, torch.full_like(T, T.mean().item()))).abs().mean(1, keepdim=True)
                    ims.append(('changed by thermal (x4)', u8((4 * d).expand(-1, 3, -1, -1))))
        for n, fuse in fusers.items():                           # on the whole frame, as look.py and edges.py do
            ims.append(('+ ' + n, fuse(np.ascontiguousarray(ims[2][1][..., ::-1]), cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR))[..., ::-1]))
            if a.change:
                d = np.abs(ims[-1][1].astype(np.float32) - ims[2][1]).mean(2, keepdims=True)
                ims.append(('changed by thermal (x4)', np.clip(4 * d, 0, 255).astype(np.uint8).repeat(3, 2)))
        ims.append(('fog-free render', clear))
        tiles = []
        for label, im in ims:
            p = cv2.resize(np.ascontiguousarray(im[y0:y0 + side, x0:x0 + side, ::-1]), (a.size, a.size), interpolation=cv2.INTER_CUBIC)
            p = cv2.copyMakeBorder(p, 26, 0, 0, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            cv2.putText(p, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(p)
        rows.append(np.hstack(tiles))
        print('%s/%s  transmission %.2f, thermal CNR %.1f, crop %d px' % (it['hazy'].parent.parent.name, it['name'], tv, c, side), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('->', a.out)


if __name__ == '__main__':
    main()
