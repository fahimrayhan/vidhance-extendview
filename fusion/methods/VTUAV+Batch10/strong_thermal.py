"""Scores thermal post-processing on a cached evaluation batch (cache_fused.py), CPU only.

    python strong_thermal.py <fused folder> [--params .../tune/tuned.json] [--stride 1] [--only plain,balanced]

<fused folder> is WORK/thermal/fused_dense_tgrad_batch_10 (or a local copy). Methods: the hand-made presets below and,
with --params, the settings chosen by tune_thermal.py on calibrated VTUAV val (faithful / balanced / strong).
Writes <fused folder>/strong/: batch_summary.csv, batch_summary_by_folder.csv (when the batch has several folders),
batch_per_image.csv and stills/ (one still per folder, or 4; for make_grids.py).
"""
import argparse, csv, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import thermal_post as tp

PRESETS = {
    'plain': {},
    'hp0.5': dict(hp=.5),                                  # thermal.ipynb's gain 0.5
    'hp1': dict(hp=1),
    'ms2': dict(w1=1, w2=2, w3=2),
    'swap0.5': dict(swap=.5),
    'ms2+swap0.5': dict(w1=1, w2=2, w3=2, swap=.5),
    'night': dict(fill=.7),                                # thermal fill where the output is dark (fixed by design, not tuned)
    'night+hp1': dict(fill=.7, hp=1),
    'night_gated': dict(fill=.7, hp=1, fc0=.015),          # fill only where dark AND flat (fc0 set on batch 10 stills, by design)
}
COLS = ['PSNR', 'SSIM', 'Q_T', 'Qabf', 'SCD', 'MI_T', 'T_edges']


def frame(job):
    key, F, methods, stills = job
    x = tp.load(F, key); rows = []
    if stills:
        for n, z in (('hazy', x['fog']), ('thermal', cv2.cvtColor(x['ir'], cv2.COLOR_GRAY2RGB)), ('clear_target', x['gt'])):
            cv2.imwrite(str(stills / ('%s_%s.png' % (key, n))), cv2.cvtColor(z, cv2.COLOR_RGB2BGR))
    for n, kw in methods.items():
        o = tp.u8(tp.apply(x['O'], x['T'], x['tr'], x['lc'], **kw))
        rows.append(dict(image=key, clip=tp.meta(F).get(key, {}).get('clip', ''), method=n, **tp.all_metrics(o, x['gt'], x['fog'], x['ir'])))
        if stills: cv2.imwrite(str(stills / ('%s_%s.png' % (key, n.replace('+', '_')))), cv2.cvtColor(o, cv2.COLOR_RGB2BGR))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('fused', type=Path)
    ap.add_argument('--params', type=Path, help='tuned.json of tune_thermal.py')
    ap.add_argument('--stride', type=int, default=1, help='every n-th frame (4 or 10 for a quick look)')
    ap.add_argument('--only', default='', help='comma-separated method names')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 8))
    a = ap.parse_args()
    F = a.fused.expanduser()
    methods = dict(PRESETS)
    if a.params: methods.update({'tuned_' + k: v for k, v in json.loads(a.params.expanduser().read_text())['params'].items()})
    if a.only: methods = {k: v for k, v in methods.items() if k in a.only.split(',')}
    OUT = (a.out or F / 'strong').expanduser(); stills = OUT / 'stills'; stills.mkdir(parents=True, exist_ok=True)
    ks = tp.keys(F)
    if not ks: raise SystemExit('no <key>_out.png in %s' % F)
    mt = tp.meta(F); clip = {k: mt.get(k, {}).get('clip', '') for k in ks}
    groups = sorted(set(clip.values()))
    still = {[k for k in ks if clip[k] == c][len([k for k in ks if clip[k] == c]) // 2] for c in groups} if len(groups) > 1 \
        else {ks[int(i)] for i in np.linspace(0, len(ks) - 1, 4)}                  # one still per folder, or 4
    ks = sorted(set(ks[::a.stride]) | still)
    print(len(ks), 'frames,', len(methods), 'methods ->', OUT, flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(frame, [(k, F, methods, stills if k in still else None) for k in ks])):
            rows += r
            if (i + 1) % 20 == 0: print('%d / %d' % (i + 1, len(ks)), flush=True)
    with open(OUT / 'batch_per_image.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(OUT / 'batch_summary.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['method'] + COLS)
        for n in methods:
            m = [np.mean([r[k] for r in rows if r['method'] == n]) for k in COLS]
            w.writerow([n] + ['%.4f' % v for v in m])
            print('%-16s ' % n + '  '.join('%s %.3f' % (k, v) for k, v in zip(COLS, m)))
    if len(groups) > 1:
        with open(OUT / 'batch_summary_by_folder.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['folder', 'method', 'stills'] + COLS)
            for c in groups:
                for n in methods:
                    rs = [r for r in rows if r['clip'] == c and r['method'] == n]
                    w.writerow([c, n, len(rs)] + ['%.4f' % np.mean([r[k] for r in rs]) for k in COLS])
        print('per folder ->', OUT / 'batch_summary_by_folder.csv')
