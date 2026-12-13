"""Chooses the RFN variant (and, when tuned, its thermal post-processing) with the constrained Q_T rules. CPU only.

    python select_variant.py <WORK/thermal/val_<batch>_variants> [--holdout 4] [--tune tune_v2]

thermal.ipynb chose dense+tgrad by PSNR + 20 SSIM against the clear visible frame: a criterion that rewards no thermal
at all, so the variant trained with the strongest thermal loss (dense+tgrad_hi) could not win. Here, as in
tune_thermal.py: maximise Q_T (thermal edges kept) with PSNR / SSIM at most (dp, ds) below a reference. The reference
is the plain output (no post-processing) of the variant the old criterion picks, so the rule 'faithful' (0, 0) gives back the old choice unless a candidate
is better on all counts.

Candidates: each variant's plain output (cache_val_variants.py) and, if <variant>/<tune>/tuned.json exists
(tune_thermal.py run on that variant's folder), the variant with each of its tuned settings. Chosen on the search
sequences, checked on the held-out ones (the same split as tune_thermal.py). Writes, in the variants folder:
variants.csv (every candidate, both parts) and selected_variant.json (per rule: variant, post-processing, scores).
"""
import argparse, csv, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import thermal_post as tp
from tune_thermal import RULES

COLS = ['PSNR', 'SSIM', 'Q_T', 'Qabf', 'SCD', 'MI_T', 'T_edges']
DATA, OUT8 = {}, {}               # key -> frame (fog, thermal, target: the same for all variants); (variant, key) -> uint8 output


def score(job):
    v, k, params = job
    x = DATA[k]; O = OUT8[(v, k)].astype(np.float32) / 255
    return tp.all_metrics(tp.u8(tp.apply(O, x['T'], x['tr'], x['lc'], **params)), x['gt'], x['fog'], x['ir'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('variants', type=Path)
    ap.add_argument('--holdout', type=int, default=4)
    ap.add_argument('--tune', default='tune_v2', help='folder of tune_thermal.py inside each variant (used if present)')
    ap.add_argument('--workers', type=int, default=min(len(os.sched_getaffinity(0)), 8))
    a = ap.parse_args()
    R = a.variants.expanduser()
    vdirs = sorted(d for d in R.iterdir() if d.is_dir() and tp.keys(d))
    if not vdirs: raise SystemExit('no variant folders in %s: run cache_val_variants first' % R)
    ks = tp.keys(vdirs[0]); m = tp.meta(vdirs[0])
    seq_of = lambda k: m.get(k, {}).get('seq', k.rsplit('_', 1)[0])
    seqs = sorted({seq_of(k) for k in ks})                    # the split of tune_thermal.py
    hold = set(seqs[::max(1, len(seqs) // a.holdout)][:a.holdout]) if a.holdout and len(seqs) > a.holdout else set()
    parts = {'search': [k for k in ks if seq_of(k) not in hold], 'held out': [k for k in ks if seq_of(k) in hold]}
    print('%d variants, %d frames: search %d, held out %d (%s)' % (len(vdirs), len(ks), len(parts['search']), len(parts['held out']), ', '.join(sorted(hold))), flush=True)

    cands = []                                                # (name, variant folder, post name, params)
    for d in vdirs:
        cands.append((d.name, d.name, 'plain', {}))
        tj = d / a.tune / 'tuned.json'
        if tj.exists():
            for rule, prm in json.loads(tj.read_text())['params'].items(): cands.append(('%s+%s' % (d.name, rule), d.name, rule, prm))
    for k in ks:
        x = tp.load(vdirs[0], k); del x['O'], x['out']; DATA[k] = x
    for d in vdirs:
        for k in ks: OUT8[(d.name, k)] = cv2.cvtColor(cv2.imread(str(d / (k + '_out.png'))), cv2.COLOR_BGR2RGB)
    res = {}
    with Pool(a.workers) as pool:
        for name, v, _, prm in cands:
            res[name] = {}
            for part, pk in parts.items():
                if pk:
                    rows = pool.map(score, [(v, k, prm) for k in pk])
                    res[name][part] = {c: float(np.mean([r[c] for r in rows])) for c in COLS}
            r = res[name]['search']; print('%-32s PSNR %.2f  SSIM %.4f  Q_T %.3f  T_edges %.3f' % (name, r['PSNR'], r['SSIM'], r['Q_T'], r['T_edges']), flush=True)

    S = {n: r['search'] for n, r in res.items()}
    plain = [c[0] for c in cands if c[2] == 'plain']             # the rules are limits below a network output, as in tune_thermal.py
    ref = max(plain, key=lambda n: S[n]['PSNR'] + 20 * S[n]['SSIM'])
    print('reference (old criterion PSNR + 20 SSIM): %s  PSNR %.2f  SSIM %.4f' % (ref, S[ref]['PSNR'], S[ref]['SSIM']))
    chosen = {}
    for rule, (dp, ds) in RULES.items():
        ok = [n for n in S if S[n]['PSNR'] >= S[ref]['PSNR'] - dp - 1e-9 and S[n]['SSIM'] >= S[ref]['SSIM'] - ds - 1e-9]
        n = max(ok, key=lambda n: S[n]['Q_T'])
        _, v, post, prm = next(c for c in cands if c[0] == n)
        chosen[rule] = dict(candidate=n, variant=v, post=post, params=dict(tp.PARAMS, **prm), **res[n])
    print('\nchosen per rule (search | held out):')
    for rule, c in chosen.items():
        line = '  %-11s %-32s' % (rule, c['candidate'])
        for part in ('search', 'held out'):
            if part in c: line += ' | PSNR %.2f SSIM %.4f Q_T %.3f' % (c[part]['PSNR'], c[part]['SSIM'], c[part]['Q_T'])
        print(line)
    with open(R / 'variants.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['candidate', 'part'] + COLS)
        for n, r in res.items():
            for part, x in r.items(): w.writerow([n, part] + ['%.4f' % x[c] for c in COLS])
    (R / 'selected_variant.json').write_text(json.dumps(dict(reference=ref, rules=RULES, held_out=sorted(hold), chosen=chosen), indent=1))
    print('->', R / 'variants.csv', R / 'selected_variant.json')
