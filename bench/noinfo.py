"""What a fusion model gives where the visible frame holds no information, to look at and as a count.

    python -m bench.noinfo "plain dehazer=out/bench/real_v1w/A_fusion/naf_dual" \\
        "quality model=out/bench/fuse_target_sparse/A_fusion/naf_dual" "embedded model=out/bench/fast_calm/D_fast/fast_d2_w16"

Two parts, written to --out (out/look/noinfo):

    hidden.jpg   the six objects of the batch_9 subset that the rendered fog hides most (visible transmission below 0.1),
                 one row each: hazy input | thermal frame | every run | fog-free render, cut around the object
    flat.jpg     whole frames whose visible input is replaced by a flat fog-grey frame and by a black one, with the real
                 thermal frame: the scene | the input | thermal frame | every run but the first
    noinfo.json  for each set of frames (every fourth still of the subset, every tenth LLVIP test frame, the real drone
                 fog of AWMM) and each input: the share of the thermal targets (edges.thermal_boxes) that stand out in
                 the output (CNR of at least 1), and the contrast of the output (standard deviation of its luminance)

Neither input occurs in training. On a flat frame a faint mark already stands out from its surroundings, so the shares
are not comparable with those on a real foggy frame (look.py).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import data as D
from . import edges as E
from .engine import DEV, model, u8

CASES = (('flat fog', 190), ('black', 0))                       # the grey level of the visible input
SHOWN = {'renders': (0, 7), 'people at night (LLVIP)': (2,), 'real drone fog (AWMM)': (5,)}     # the frames on the sheet


def cap(im, text, w=None):
    im = im if w is None else cv2.resize(im, (w, round(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA)
    im = cv2.copyMakeBorder(im, 24, 2, 0, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(im, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='label=folder; the first one is the reference without fusion')
    ap.add_argument('--test', default='data/batch_9')
    ap.add_argument('--test-list', default='bench/splits/batch_9_subset.txt')
    ap.add_argument('--pairs', default='data/test_pairs', help='fog-free visible + thermal pairs that no model trained on')
    ap.add_argument('--real', default='data/public/awmm/Real/Alignment', help='vi/ and ir/ of real fog with a registered thermal frame')
    ap.add_argument('--out', default='out/look/noinfo')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fns = [(label, model(folder)[2]) for label, folder in (r.split('=', 1) for r in a.runs)]
    g3 = lambda th: np.repeat(th[..., None], 3, 2)

    def run(I, T):
        I = torch.from_numpy(I).permute(2, 0, 1)[None].float().div(255).to(DEV)
        T = torch.from_numpy(T)[None, None].float().div(255).to(DEV)
        with torch.no_grad():
            return [u8(fn(I, T)) for _, fn in fns]

    want = set(Path(a.test_list).read_text().split())
    items = [i for i in D.discover(a.test) if i['hazy'].parent.parent.name + '/' + i['name'] in want]
    res = dict(hidden=[], flat=[])

    # objects hidden by the rendered fog
    cands = sorted(((tv, k, kind, b) for k, it in enumerate(items) for kind, b, tv, _ in E.objects(it)
                    if tv < .1 and min(b[2] - b[0], b[3] - b[1]) >= 14), key=lambda c: c[0])
    rows, seen = [], set()
    for tv, k, kind, b in cands:
        if k in seen or len(rows) == 6:
            continue
        seen.add(k)
        hazy, ir, clear = D.load(items[k])
        h, w = hazy.shape[:2]
        s = int(np.clip(3 * max(b[2] - b[0], b[3] - b[1]), 128, 384))
        x0, y0 = int(np.clip((b[0] + b[2] - s) / 2, 0, w - s)), int(np.clip((b[1] + b[3] - s) / 2, 0, h - s))
        cut = lambda z: cv2.resize(z[y0:y0 + s, x0:x0 + s], (256, 256), interpolation=cv2.INTER_CUBIC)
        names = ['hazy input (%.0f %% of its light)' % (100 * tv), 'thermal frame'] + [n for n, _ in fns] + ['fog-free render']
        rows.append(np.hstack([cap(cut(z), n) for z, n in zip([hazy, g3(ir)] + run(hazy, ir) + [clear], names)]))
        res['hidden'].append(dict(still=items[k]['hazy'].parent.parent.name + '/' + items[k]['name'], kind=kind, transmission=tv))
    cv2.imwrite(str(out / 'hidden.jpg'), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # no information at all in the visible frame
    def frames(kind):
        if kind == 'real drone fog (AWMM)':
            for f in sorted((Path(a.real) / 'vi').iterdir(), key=lambda p: int(p.stem)):
                rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
                yield rgb, cv2.resize(cv2.imread(str(Path(a.real) / 'ir' / f.name), cv2.IMREAD_GRAYSCALE), rgb.shape[1::-1])
        else:
            for it in (items[::4] if kind == 'renders' else D.discover(a.pairs)[::10]):
                _, ir, clear = D.load(it)
                yield clear, ir

    sheet, sets = [], {}
    for kind, show in SHOWN.items():
        cnr, con, n = {}, {}, 0
        for k, (rgb, ir) in enumerate(frames(kind)):
            boxes, n = E.thermal_boxes(ir), n + 1
            cnr.setdefault('thermal frame', []).extend(E.box_cnr(ir, boxes))
            con.setdefault('thermal frame', []).append(ir.std() / 255)
            for case, v in CASES:
                I = np.full_like(rgb, v)
                outs = run(I, ir)
                for (label, _), o in zip(fns, outs):
                    cnr.setdefault('%s | %s' % (case, label), []).extend(E.box_cnr(o, boxes))
                    con.setdefault('%s | %s' % (case, label), []).append(cv2.cvtColor(o, cv2.COLOR_RGB2GRAY).std() / 255)
                if k in show:
                    names = ['%s: the scene' % kind, 'visible input: %s' % case, 'thermal frame'] + [l for l, _ in fns[1:]]
                    sheet.append(np.hstack([cap(z, l, 384) for z, l in zip([rgb, I, g3(ir)] + outs[1:], names)]))
                    res['flat'].append(dict(set=kind, input=case, height=sheet[-1].shape[0]))
        sets[kind] = dict(frames=n, targets=len(cnr['thermal frame']),
                          shown={l: float(100 * np.nanmean(np.array(v) >= 1)) for l, v in cnr.items()},
                          contrast={l: float(np.mean(v)) for l, v in con.items()})
        print('%s: %d frames, %d thermal targets' % (kind, n, sets[kind]['targets']))
        for l in cnr:
            print('  %-34s targets %3.0f %%   contrast %.3f' % (l, sets[kind]['shown'][l], sets[kind]['contrast'][l]), flush=True)
    wide = max(r.shape[1] for r in sheet)
    sheet = [cv2.copyMakeBorder(r, 0, 0, 0, wide - r.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)) for r in sheet]
    cv2.imwrite(str(out / 'flat.jpg'), cv2.cvtColor(np.vstack(sheet), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out / 'noinfo.json').write_text(json.dumps(dict(runs=[l for l, _ in fns], sets=sets, **res), indent=1))


if __name__ == '__main__':
    main()
