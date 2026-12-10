"""Clips through the models: videos to look at side by side, and scores a still cannot give.

    D=A_fusion/naf_dual
    python -m bench.video "plain dehazer=out/bench/real_v1w/$D" "edge loss=out/bench/fuse_gmaxc30/$D" \\
        "thermal detail=out/bench/fuse_detail/$D" "target loss=out/bench/fuse_target/$D" --classic laplacian_pyramid \\
        --clips data/batch_10 --out out/video/batch_10 --json out/bench/video_batch10.json
    python -m bench.video --summary out/bench/video_batch10.json       # the tables again, no GPU

A clip is a folder with visible_fog/, infrared/, visible_no_fog_foglit/ and annotations.json (batch_10). Every frame
goes through every run. Written per clip: <out>/<clip>.mp4 with all pictures next to each other at half size, and
with --full one video per picture at full size in <out>/<clip>/.

Per frame, for the hazy input, the fog-free frame, the thermal frame alone and every output:

    psnr, ssim   against the fog-free frame with the same lighting
    er_vis       how much of the edges of the fog-free frame is shown (edges.py: edge recall where that frame has the
                 stronger edge); er_th the same for the edges of the thermal frame; ep how much of what is shown is
                 an edge of either; ef the two together
    mi_vis       mutual information between the brightness of the output and that of the fog-free frame, as a share
                 of the information of that frame (its entropy; 64 levels, at the resolution of the thermal camera).
                 mi_th the same for the thermal frame. What an output still tells about each of the two sources
    colour       mean |colour of the output - colour of the fog-free frame| (the frame less its brightness), in %
    shown        share of the annotated objects that stand out (edges.py), `hidden` for those the fog hides
    flicker      mean |change of (brightness of the output - brightness of the fog-free frame) from the frame
                 before|, in % of the range: change between two frames that the scene does not have
    flips        how often an object that stands out in one frame does not in the next, or the other way round, per
                 object and second; steady would be 0

Clips are the unit: a number of the table is the mean over the clips of the mean over their frames, and the
interval of a difference to the first run comes from resampling clips.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import data as D
from . import edges as E
from .engine import DEV, model, psnr, ssim, u8

HAZY, CLEAR, THERMAL = 'hazy input', 'fog-free frame', 'thermal frame'
FRAME = ('psnr', 'ssim', 'ef', 'ep', 'er_vis', 'er_th', 'mi_vis', 'mi_th', 'colour', 'flicker')
FPS = 10


def _mi(a, b, bins=64):
    """(mutual information of two brightness images in bits, entropy of the first, entropy of the second)."""
    q = lambda z: (z.flatten().clamp(0, 1) * (bins - 1) + .5).long()
    p = torch.bincount(q(a) * bins + q(b), minlength=bins * bins).double().view(bins, bins)
    p = p / p.sum()
    pa, pb = p.sum(1), p.sum(0)
    h = lambda x: float(-(x[x > 0] * x[x > 0].log2()).sum())
    nz = p > 0
    return float((p[nz] * (p[nz] / (pa[:, None] * pb[None])[nz]).log2()).sum()), h(pa), h(pb)


def _label(im, text):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(im, text[:60], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def _writer(path):
    import imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(str(path), fps=FPS, codec='libx264', quality=8, macro_block_size=16,
                              ffmpeg_params=['-threads', '2'])        # a writer per picture: on all cores each holds 0.5 GB


def run(a):
    models = []
    for arg in a.runs:
        label, folder = arg.split('=', 1)
        models.append((label, model(folder)[2]))
    for n in a.classic:
        from . import classic
        f = classic.load(n)
        def fused(I, T, f=f, base=models[0][1]):
            o = f(np.ascontiguousarray(u8(base(I, T))[..., ::-1]), u8(T.expand(-1, 3, -1, -1)))
            return torch.from_numpy(np.ascontiguousarray(o[..., ::-1])).permute(2, 0, 1)[None].float().div(255).to(DEV)
        models.append(('%s + %s' % (models[0][0], n), fused))
    clips = sorted(p.parent for p in Path(a.clips).rglob('visible_fog') if p.is_dir())
    clips = [c for c in clips if not a.only or any(c.name.startswith(o) for o in a.only)]
    out, recs, rows = Path(a.out) if a.out else None, [], None
    t = lambda z: torch.from_numpy(np.ascontiguousarray(z)).permute(2, 0, 1)[None].float().div(255).to(DEV)
    for clip in clips:
        items = D.discover(clip)[::a.step]
        grid, full, before = None, {}, {}
        for k, it in enumerate(items):
            hazy, ir, clear = D.load(it)
            I, T = t(hazy), torch.from_numpy(ir)[None, None].float().div(255).to(DEV)
            pics = {HAZY: hazy, CLEAR: clear, THERMAL: np.repeat(ir[..., None], 3, 2)}
            with torch.no_grad():
                for label, fn in models:
                    pics[label] = u8(fn(I, T))
            rows = list(pics)
            objs = E.objects(it, names=True) if it.get('ann') else []
            ref = E.reference(hazy, clear, ir, a.down)
            lum = {q: E.luma(z, a.down, 0) for q, z in (('cnr_target', clear), ('cnr_thermal', ir))}
            yc, yt = E.luma(clear, a.down, 1.), E.luma(ir, a.down, 1.)
            fc = torch.from_numpy(clear).to(DEV).float() / 255
            rec = dict(clip=clip.name, frame=it['name'], scores={}, objects={})
            for row, im in pics.items():
                m = E.maps(im, ref)
                fs = E.frame_scores(m)
                y = E.luma(im, a.down, 1.)
                s = dict(psnr=psnr(im, clear), ssim=ssim(im, clear), **{q: fs[q] for q in ('ef', 'ep', 'er_vis', 'er_th')})
                (mv, _, hv), (mt, _, ht) = _mi(y, yc), _mi(y, yt)
                s['mi_vis'], s['mi_th'] = mv / max(hv, 1e-9), mt / max(ht, 1e-9)
                f = torch.from_numpy(im).to(DEV).float() / 255
                s['colour'] = 100 * float(((f - f.mean(2, keepdim=True)) - (fc - fc.mean(2, keepdim=True))).abs().mean())
                if row in before:
                    s['flicker'] = 100 * float(((y - yc) - before[row]).abs().mean())
                before[row] = y - yc
                ob = E.object_scores(m, dict(lum, cnr=E.luma(im, a.down, 0)), [o[:4] for o in objs], a.down)
                rec['objects'][row] = [[o[4], o[2], int(q['cnr'] >= .5 * max(q['cnr_target'], q['cnr_thermal']))]
                                       for o, q in zip(objs, ob) if max(q['cnr_target'], q['cnr_thermal']) >= 1]
                rec['scores'][row] = s
            recs.append(rec)
            if out:
                half = [_label(cv2.resize(pics[r], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), r) for r in rows]
                half += [np.zeros_like(half[0])] * (-len(half) % a.columns)
                grid = grid or _writer(out / (clip.name + '.mp4'))
                grid.append_data(np.vstack([np.hstack(half[i:i + a.columns]) for i in range(0, len(half), a.columns)]))
                if a.full:
                    for r in rows:
                        full[r] = full.get(r) or _writer(out / clip.name / (r.replace(' ', '_').replace('+', 'and').replace(',', '') + '.mp4'))
                        full[r].append_data(pics[r])
        for w in [grid, *full.values()]:
            if w is not None:
                w.close()
        print('%s: %d frames' % (clip.name, len(items)), flush=True)
    data = dict(clips=[c.name for c in clips], rows=rows, first=models[0][0], step=a.step, frames=recs)
    data['table'] = summary(data)
    show(data, data['table'])
    if a.json:
        Path(a.json).write_text(json.dumps(data))


def _clip_values(data):
    """{row: {measure: [one value per clip]}}: the mean over the frames of a clip, object measures over its objects."""
    out = {r: {} for r in data['rows']}
    for row in data['rows']:
        per = {q: [] for q in (*FRAME, 'shown', 'hidden', 'flips')}
        for clip in data['clips']:
            fr = [f for f in data['frames'] if f['clip'] == clip]
            for q in FRAME:
                v = [f['scores'][row][q] for f in fr if q in f['scores'][row] and f['scores'][row][q] == f['scores'][row][q]]
                per[q].append(float(np.mean(v)) if v else float('nan'))
            ob = [o for f in fr for o in f['objects'][row]]
            per['shown'].append(np.mean([o[2] for o in ob]) if ob else float('nan'))
            hid = [o[2] for o in ob if o[1] < .1]
            per['hidden'].append(np.mean(hid) if hid else float('nan'))
            flips = pairs = 0
            for f0, f1 in zip(fr, fr[1:]):
                a, b = ({o[0]: o[2] for o in f['objects'][row]} for f in (f0, f1))
                same = set(a) & set(b)
                flips, pairs = flips + sum(a[n] != b[n] for n in same), pairs + len(same)
            per['flips'].append(flips / pairs * FPS / data['step'] if pairs else float('nan'))
        out[row] = per
    return out


def summary(data, resamples=4000, seed=0):
    """{row: {measure: [mean over the clips, difference to the first run, its low and high]}} and 'clips': the same per clip."""
    per = _clip_values(data)
    n = len(data['clips'])
    draws = np.random.default_rng(seed).integers(n, size=(resamples, n))
    table = {}
    for row, qs in per.items():
        table[row] = {}
        for q, v in qs.items():
            v, v0 = np.array(v, float), np.array(per[data['first']][q], float)
            d = v - v0
            ok = ~np.isnan(d)
            if not (~np.isnan(v)).any():
                continue
            lo, hi = (np.percentile([np.nanmean(d[i]) for i in draws], (2.5, 97.5)) if ok.sum() > 1 else (float('nan'),) * 2)
            table[row][q] = [float(np.nanmean(v)), float(np.nanmean(d)) if ok.any() else float('nan'), float(lo), float(hi),
                             int((d[ok] > 0).sum()), int(ok.sum())]
    table['per clip'] = {row: {q: [None if x != x else float(x) for x in v] for q, v in qs.items()} for row, qs in per.items()}
    return table


def show(data, table):
    cols = (('psnr', '%6.2f', 1), ('ssim', '%6.3f', 1), ('er_vis', '%5.1f%%', 100), ('er_th', '%5.1f%%', 100), ('ep', '%5.1f%%', 100),
            ('mi_vis', '%5.1f%%', 100), ('mi_th', '%5.1f%%', 100), ('colour', '%5.2f', 1), ('shown', '%5.1f%%', 100), ('hidden', '%5.1f%%', 100),
            ('flicker', '%5.2f', 1), ('flips', '%5.2f', 1))
    print('\n%d clips, %d frames; mean over the clips\n%-34s' % (len(data['clips']), len(data['frames']), '') + ''.join('%9s' % c[0] for c in cols))
    for row in data['rows']:
        print('%-34s' % row[:34] + ''.join('%9s' % ((f % (table[row][q][0] * k)) if q in table[row] else '') for q, f, k in cols))
    print('\ndifference to %s, 95 %% interval over the clips, and in how many clips it is higher' % data['first'])
    for row in data['rows']:
        if row in (data['first'], HAZY, CLEAR, THERMAL):
            continue
        print(row)
        for q, f, k in cols:
            if q in table[row]:
                v, d, lo, hi, up, n = table[row][q]
                print('    %-8s %+8.3f [%+8.3f, %+8.3f]   higher in %d of %d clips' % (q, d * k, lo * k, hi * k, up, n))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='*', help='label=folder, a run folder holds metrics.json and best.pt; the first one is the reference')
    ap.add_argument('--clips', default='data/batch_10')
    ap.add_argument('--only', nargs='*', help='only the clips whose folder name starts with one of these')
    ap.add_argument('--classic', nargs='*', default=[], help='traditional fusion on the first run: laplacian_pyramid')
    ap.add_argument('--step', type=int, default=1, help='every n-th frame')
    ap.add_argument('--down', type=int, default=2, help='visible pixels per thermal pixel')
    ap.add_argument('--out', help='folder for the videos')
    ap.add_argument('--columns', type=int, default=4, help='pictures per row of the side-by-side video')
    ap.add_argument('--full', action='store_true', help='also one video per picture at full size')
    ap.add_argument('--json', help='write every per-frame value and the tables to this file')
    ap.add_argument('--summary', help='print the tables of a json file written with --json')
    a = ap.parse_args()
    if a.summary:
        data = json.loads(Path(a.summary).read_text())
        return show(data, summary(data))
    run(a)


if __name__ == '__main__':
    main()
