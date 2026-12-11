"""Comparison grids from the stills of strong_thermal.py.

    python make_grids.py <results folder> [--crop 320]

<results folder> has stills/ (<key>_hazy.png, <key>_thermal.png, <key>_clear_target.png, <key>_<method>.png) and
batch_per_image.csv. Writes <results folder>/grids/<key>_grid.jpg (full frames, each labelled with its PSNR / SSIM /
Q_T on that frame) and <key>_crop.jpg (the same panels zoomed on the region where the methods differ most).
"""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('results', type=Path)
ap.add_argument('--crop', type=int, default=320, help='side of the zoomed crop in pixels')
a = ap.parse_args()
R = a.results.expanduser(); S = R / 'stills'; OUT = R / 'grids'; OUT.mkdir(exist_ok=True)

per, order = {}, []
for f in ('batch_per_image.csv', 'batch_6_per_image.csv'):
    if (R / f).exists():
        for r in csv.DictReader(open(R / f)):
            per[(Path(r['image']).stem, r['method'])] = r
            if r['method'] not in order: order.append(r['method'])
        break
fname = lambda m: m.replace('+', '_').replace(' ', '_').replace('(', '').replace(')', '')


def label(img, text, sub=''):
    img = img.copy(); s = img.shape[1] / 640
    for t, y in ((text, 28), (sub, 56)):
        if t:
            cv2.putText(img, t, (8, int(y * s)), cv2.FONT_HERSHEY_SIMPLEX, .8 * s, (0, 0, 0), int(5 * s))
            cv2.putText(img, t, (8, int(y * s)), cv2.FONT_HERSHEY_SIMPLEX, .8 * s, (255, 255, 255), int(2 * s))
    return img


def sub(key, m):
    r = per.get((key, m))
    if not r: return ''
    return 'PSNR %.2f SSIM %.3f' % (float(r['PSNR']), float(r['SSIM'])) + (' Q_T %.3f' % float(r['Q_T']) if 'Q_T' in r else '')


keys = sorted(f.name[:-len('_hazy.png')] for f in S.glob('*_hazy.png'))
if not keys: raise SystemExit('no stills in %s' % S)
for key in keys:
    rd = lambda n: cv2.imread(str(S / ('%s_%s.png' % (key, n))))
    panels = [('hazy', rd('hazy')), ('thermal', rd('thermal'))]
    panels += [(m, rd(fname(m))) for m in order if (S / ('%s_%s.png' % (key, fname(m)))).exists()]
    panels += [('clear target', rd('clear_target'))]
    h, w = panels[0][1].shape[:2]; c = min(a.crop, h, w) // 2
    outs = np.stack([p.astype(np.float32).mean(2) for _, p in panels[2:-1]])     # crop where the methods disagree most
    var = cv2.blur(outs.std(0), (2 * c, 2 * c))[c:h - c, c:w - c]
    y, x = np.unravel_index(np.argmax(var), var.shape); y, x = y + c, x + c
    small = [cv2.resize(p, (w // 2, h // 2), interpolation=cv2.INTER_AREA) for _, p in panels]
    crops = [cv2.resize(p[y - c:y + c, x - c:x + c], (4 * c, 4 * c), interpolation=cv2.INTER_NEAREST) for _, p in panels]
    for name, imgs in (('grid', small), ('crop', crops)):
        tiles = [label(im, n, sub(key, n)) for (n, _), im in zip(panels, imgs)]
        cols = 4; tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(OUT / ('%s_%s.jpg' % (key, name))), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(key, 'crop at x=%d y=%d' % (x, y), [n for n, _ in panels])
print('grids in', OUT)
