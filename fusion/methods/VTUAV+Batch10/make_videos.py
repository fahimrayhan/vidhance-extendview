"""Full-sequence comparison videos and a temporal metric, per clip of a cached evaluation batch (cache_fused.py), CPU only.

    python make_videos.py <fused folder> [--params .../tune/tuned.json] [--show plain,hp1,...] [--solo hp1] [--fps 30]

<fused folder> is WORK/thermal/fused_dense_tgrad_batch_10 (or a local copy). Writes <fused folder>/videos/:
  <clip>_grid.mp4     3x3 grid, every frame of the clip: hazy | thermal | clear target, then the 6 methods of --show
  <clip>_<m>.mp4      full resolution, for each method of --solo
  temporal_summary.csv / temporal_by_clip.csv   tErr of every method (presets of strong_thermal.py and tuned_*)

tErr = mean |(out_t - out_t-1) - (gt_t - gt_t-1)| over consecutive frames of a clip, in 0-255 grey levels. The
clear target is a sequence too, so the motion of the scene cancels out: what is left is flicker added by the
method (lower is better; plain is the floor the post-processing starts from).

--agg: the temporal aggregation of VTUAV+Batch6/temporal.ipynb instead (causal, past frames only, reset at every clip):
the previous aggregate is warped to the current frame by optical flow on the thermal frames, dropped where the flow
is unreliable, and averaged with the current output, each frame weighted by its DCP transmission. memory 0.3 is the
value temporal.ipynb chose on VTUAV val clips (WORK/temporal*/selected.json): nothing is chosen on this batch.
Methods: plain, hp1, agg, and agg+<m> for each m of --agg_post (the thermal post-processing on the aggregate).
Writes <clip>_agg.mp4 (3x3: hazy | thermal | target, then these methods), tErr into the same tables as above, and
PSNR / SSIM / Q_T / ... per frame: agg_metrics/<clip>.csv, agg_summary.csv, agg_by_clip.csv.
"""
import argparse, csv, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import thermal_post as tp
from strong_thermal import PRESETS

SHOW = 'plain,hp0.5,hp1,swap0.5,tuned_strong,tuned_very_strong'


def label(img, text):
    img = img.copy(); s = img.shape[1] / 640
    for col, th in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(img, text, (8, int(28 * s)), cv2.FONT_HERSHEY_SIMPLEX, .8 * s, col, int(th * s))
    return img


# ---------------------------------------------------------------- temporal aggregation, as in VTUAV+Batch6/temporal.ipynb
def thermal8(T):
    """Thermal normalised per frame (its gain changes over time), as uint8 for the flow and as float for the mismatch check."""
    tn = (T - T.mean()) / (T.std() + 1e-6); return tp.u8(np.clip(tn / 8 + .5, 0, 1)), tn


def motion(cur, prev, dis):
    """Warp from the previous frame to the current one, measured on thermal; returns (warp, reliability in [0, 1])."""
    (c8, cn), (p8, pn) = cur, prev; h, w = c8.shape
    fb = dis.calc(c8, p8, None); ff = dis.calc(p8, c8, None)          # current -> previous, previous -> current
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + fb[..., 0], gy + fb[..., 1]
    warp = lambda z: cv2.remap(z, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    back = warp(ff); err = np.hypot(fb[..., 0] + back[..., 0], fb[..., 1] + back[..., 1])
    diff = cv2.GaussianBlur(np.abs(cn - warp(pn)), (0, 0), 2)
    inside = ((mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)).astype(np.float32)
    return warp, np.exp(-(err / 1.5) ** 2) * np.exp(-(diff / .5) ** 2) * inside


class Temporal:
    """Causal aggregation: each frame weighted by its transmission; the past is warped, multiplied by `memory` and dropped
    where the motion is unreliable. Call step() once per frame with the motion of that frame (None for the first)."""
    def __init__(s, memory, cap=8.): s.m, s.cap, s.prev = memory, cap, None
    def step(s, O, tr, mo):
        w = np.maximum(tr, .02)
        if not s.m or s.prev is None or mo is None: s.prev = (O, w); return O
        (A, W), (warp, ok) = s.prev, mo
        Wp = np.minimum(s.m * warp(W) * ok, s.cap)
        out = ((w[..., None] * O + Wp[..., None] * warp(A)) / (w + Wp)[..., None]).astype(np.float32)
        s.prev = (out, w + Wp); return out


def clip_job(job):
    clip, ks, F, OUT, methods, show, solo, fps, tile_w, agg = job
    grey = lambda z: cv2.cvtColor(z, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if agg:                                                       # (memory, post-processings applied to the aggregate)
        memory, post = agg; aggr = Temporal(memory); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        names = ['plain', 'hp1', 'agg'] + ['agg+' + n for n in post if n != 'plain']; show = names; th_prev = None; rows = []
    else: names = list(methods)
    writers, prev, err = {}, {}, {n: [] for n in names}
    for i, key in enumerate(ks):
        x = tp.load(F, key)
        if agg:
            cur_t = thermal8(x['T']); mo = motion(cur_t, th_prev, dis) if th_prev else None; th_prev = cur_t
            A = aggr.step(x['O'], x['tr'], mo)
            outs = {'plain': tp.u8(x['O']), 'hp1': tp.u8(tp.apply(x['O'], x['T'], x['tr'], x['lc'], **methods['hp1'])), 'agg': tp.u8(A)}
            outs.update({'agg+' + n: tp.u8(tp.apply(A, x['T'], x['tr'], x['lc'], **methods[n])) for n in post if n != 'plain'})
            rows += [dict(image=key, clip=clip, method=n, **tp.all_metrics(o, x['gt'], x['fog'], x['ir'])) for n, o in outs.items()]
        else:
            outs = {n: tp.u8(tp.apply(x['O'], x['T'], x['tr'], x['lc'], **kw)) for n, kw in methods.items()}
        g = grey(x['gt']); cur = {n: grey(o) for n, o in outs.items()}
        if prev:
            dg = g - prev['_gt']
            for n in names: err[n].append(float(np.abs(cur[n] - prev[n] - dg).mean()))
        prev = dict(cur, _gt=g)
        h, w = x['gt'].shape[:2]; th = int(round(h * tile_w / w)) // 2 * 2
        panels = [('hazy', x['fog']), ('thermal', cv2.cvtColor(x['ir'], cv2.COLOR_GRAY2RGB)), ('clear target', x['gt'])]
        panels += [(n, outs[n]) for n in show]
        tiles = [label(cv2.resize(p, (tile_w, th), interpolation=cv2.INTER_AREA), n) for n, p in panels]
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
        grid = np.vstack([np.hstack(tiles[r:r + 3]) for r in range(0, len(tiles), 3)])
        cv2.putText(grid, '%s  %d/%d' % (clip, i + 1, len(ks)), (8, grid.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 0), 2)
        frames = {'agg' if agg else 'grid': grid, **{n: label(outs[n], n) for n in solo}}
        for name, z in frames.items():
            if name not in writers:
                writers[name] = cv2.VideoWriter(str(OUT / ('%s_%s.mp4' % (clip, name.replace('+', '_')))),
                                                cv2.VideoWriter_fourcc(*'mp4v'), fps, (z.shape[1], z.shape[0]))
            writers[name].write(cv2.cvtColor(z, cv2.COLOR_RGB2BGR))
        if (i + 1) % 20 == 0: print('%s: %d / %d' % (clip, i + 1, len(ks)), flush=True)
    for v in writers.values(): v.release()
    T = OUT / 'temporal'; T.mkdir(exist_ok=True)                 # one file per clip: safe with one job per clip
    if agg:
        M = OUT / 'agg_metrics'; M.mkdir(exist_ok=True)
        with open(M / ('%s.csv' % clip), 'w', newline='') as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(T / ('%s%s.csv' % (clip, '__agg' if agg else '')), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['method', 'tErr', 'pairs'])
        for n, e in err.items(): w.writerow([n, '%.4f' % (np.mean(e) if e else float('nan')), len(e)])
    print('%s: done, %d frames' % (clip, len(ks)), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('fused', type=Path)
    ap.add_argument('--params', type=Path, help='tuned.json of tune_thermal.py')
    ap.add_argument('--show', default=SHOW, help='6 methods in the grid video (comma-separated)')
    ap.add_argument('--solo', default='', help='methods to also write as full-resolution videos')
    ap.add_argument('--fps', type=float, default=30)
    ap.add_argument('--tile', type=int, default=640, help='tile width in the grid video')
    ap.add_argument('--clips', default='', help='only these clips (comma-separated, prefixes like 07,08 work)')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--agg', action='store_true', help='temporal aggregation of temporal.ipynb (see above)')
    ap.add_argument('--memory', type=float, default=.3, help='chosen on VTUAV val by temporal.ipynb; do not tune it here')
    ap.add_argument('--agg_post', default='hp1', help='post-processings applied to the aggregate (comma-separated)')
    ap.add_argument('--workers', type=int, default=min(len(os.sched_getaffinity(0)), 9))
    a = ap.parse_args()
    F = a.fused.expanduser(); OUT = (a.out or F / 'videos').expanduser(); OUT.mkdir(parents=True, exist_ok=True)
    methods = dict(PRESETS)
    if a.params: methods.update({'tuned_' + k: v for k, v in json.loads(a.params.expanduser().read_text())['params'].items()})
    show = [m for m in a.show.split(',') if m]; solo = [m for m in a.solo.split(',') if m]
    post = [m for m in a.agg_post.split(',') if m]
    if a.agg: show = []; solo = [m for m in solo if m in ['plain', 'hp1', 'agg'] + ['agg+' + n for n in post]]
    missing = [m for m in show + solo + (post if a.agg else []) if m not in methods and not m.startswith('agg')]
    if missing: raise SystemExit('unknown methods %s (tuned_* need --params)' % missing)
    ks = tp.keys(F); mt = tp.meta(F)
    clips = {}
    for k in ks: clips.setdefault(mt.get(k, {}).get('clip', '') or 'all', []).append(k)
    if a.clips: clips = {c: v for c, v in clips.items() if any(c.startswith(p) for p in a.clips.split(','))}
    print(len(clips), 'clips,', sum(map(len, clips.values())), 'frames,', len(methods), 'methods ->', OUT, flush=True)
    agg = (a.memory, post) if a.agg else None
    jobs = [(c, sorted(v), F, OUT, methods, show, solo, a.fps, a.tile, agg) for c, v in sorted(clips.items())]
    with Pool(min(a.workers, len(jobs))) as pool: pool.map(clip_job, jobs)
    res = {}                                                      # every clip finished so far, this job's or others'
    for f in sorted((OUT / 'temporal').glob('*.csv')):                # <clip>.csv and <clip>__agg.csv
        for r in csv.DictReader(open(f)):
            c = f.stem.split('__')[0]; n = r['method']
            if f.stem.endswith('__agg') and not n.startswith('agg'): continue   # plain / hp1 are already in <clip>.csv
            res.setdefault(c, {})[n] = (float(r['tErr']), int(r['pairs']))
    methods = dict.fromkeys(list(methods) + [n for r in res.values() for n in r])
    with open(OUT / 'temporal_by_clip.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['clip'] + list(methods))
        for c, r in res.items(): w.writerow([c] + ['%.3f' % r[n][0] if n in r else '' for n in methods])
    with open(OUT / 'temporal_summary.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['method', 'tErr', 'clips'])
        for n in methods:
            v = [r[n] for r in res.values() if n in r]
            m = sum(e * k for e, k in v) / max(sum(k for _, k in v), 1)
            w.writerow([n, '%.3f' % m, len(v)]); print('%-18s tErr %.3f  (%d clips)' % (n, m, len(v)))
    if (OUT / 'agg_metrics').exists():                            # PSNR / SSIM / Q_T ... of the aggregation, all clips so far
        COLS = ['PSNR', 'SSIM', 'Q_T', 'Qabf', 'SCD', 'MI_T', 'T_edges']
        rows = [r for f in sorted((OUT / 'agg_metrics').glob('*.csv')) for r in csv.DictReader(open(f))]
        names = list(dict.fromkeys(r['method'] for r in rows)); clips_done = list(dict.fromkeys(r['clip'] for r in rows))
        mean = lambda rs: ['%.4f' % np.mean([float(r[k]) for r in rs]) for k in COLS]
        with open(OUT / 'agg_summary.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['method', 'frames'] + COLS)
            for n in names:
                rs = [r for r in rows if r['method'] == n]; w.writerow([n, len(rs)] + mean(rs))
                print('%-14s ' % n + '  '.join('%s %s' % kv for kv in zip(COLS, mean(rs))))
        with open(OUT / 'agg_by_clip.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['clip', 'method', 'frames'] + COLS)
            for c in clips_done:
                for n in names:
                    rs = [r for r in rows if r['clip'] == c and r['method'] == n]; w.writerow([c, n, len(rs)] + mean(rs))
