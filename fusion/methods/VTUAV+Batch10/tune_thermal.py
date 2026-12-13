"""Optuna search of the thermal post-processing (thermal_post.apply) on calibrated VTUAV val (cache_val.py). CPU only.

    python tune_thermal.py <val cache> [--trials 150] [--scale .5] [--holdout 4] [--name tune_v2] [--warm .../tuned.json]

Objective: Q_T, the share of the thermal frame's edges kept in the output (Xydeas-Petrovic edge preservation, the
thermal side of Q^AB/F), maximised under a limit on the loss of PSNR / SSIM against the clear frame. One constrained
search per limit (rules fixed before any batch is scored):
  faithful   PSNR and SSIM not below the plain output's
  balanced   PSNR at most 0.3 dB and SSIM at most 0.01 below
  strong     PSNR at most 1 dB and SSIM at most 0.03 below
  very_strong PSNR at most 2 dB and SSIM at most 0.06 below (added after the first search, before any batch was scored)
Each rule takes the best trial of all searches that meets its limits; the Pareto front (PSNR vs Q_T) of all trials
goes to pareto.csv. The val sequences are split: the searches see the first part only; the held-out sequences check
that the chosen settings carry over.
Search space: every parameter of thermal_post.PARAMS, including the scene-adaptive ones (comp, nw, lc0); --warm starts
every search from the settings of an earlier tuned.json, so it can only do as well or better on the search frames.
Writes <val cache>/<name>/ (tune_v2 by default; tune/ holds the first search, without comp / nw / lc0): study.db (the search resumes), pareto.csv, tuned.json (for strong_thermal.py --params).
The search runs at --scale (half size by default, 4x faster); the chosen settings are scored again at full size.
"""
import argparse, csv, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import optuna
sys.path.insert(0, str(Path(__file__).parent))
import thermal_post as tp

RULES = {'faithful': (0., 0.), 'balanced': (.3, .01), 'strong': (1., .03), 'very_strong': (2., .06)}
ENQUEUE = [{}, dict(hp=.25), dict(hp=.5), dict(hp=1), dict(hp=1, comp=.5), dict(hp=1, nw=.5), dict(w1=.25, w2=.5, w3=.5), dict(w1=1, w2=2, w3=2), dict(swap=.2), dict(swap=.5)]   # known points


def space(t):
    return dict(p=t.suggest_float('p', .5, 3), hp=t.suggest_float('hp', 0, 2), eps=t.suggest_float('eps', 1e-4, 3e-2, log=True),
                w1=t.suggest_float('w1', 0, 4), w2=t.suggest_float('w2', 0, 6), w3=t.suggest_float('w3', 0, 6),
                adapt=t.suggest_float('adapt', 0, .3), swap=t.suggest_float('swap', 0, 1), swap_r=t.suggest_int('swap_r', 8, 128, log=True),
                comp=t.suggest_float('comp', 0, 1), nw=t.suggest_float('nw', 0, 1), lc0=t.suggest_float('lc0', .01, .2, log=True))


DATA = []                                                    # filled before the pool forks: workers share it


def score(job):
    i, params, full = job
    x = DATA[i]; o = tp.u8(tp.apply(x['O'], x['T'], x['tr'], x['lc'], **params))
    return tp.all_metrics(o, x['gt'], x['fog'], x['ir']) if full else dict(PSNR=tp.psnr(o, x['gt']), SSIM=tp.ssim(o, x['gt']), **tp.fusion_metrics(o, x['fog'], x['ir']))


def evaluate(pool, idx, params, full=False):
    rows = pool.map(score, [(i, params, full) for i in idx])
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def full_params(t):
    return dict(tp.PARAMS, **{k: v for k, v in t.params.items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    ap.add_argument('--trials', type=int, default=150, help='per rule')
    ap.add_argument('--scale', type=float, default=.5)
    ap.add_argument('--holdout', type=int, default=4, help='val sequences kept out of the search')
    ap.add_argument('--name', default='tune_v2', help='output folder inside the cache')
    ap.add_argument('--warm', type=Path, help='tuned.json of an earlier search: its settings are tried first')
    ap.add_argument('--workers', type=int, default=min(len(os.sched_getaffinity(0)), 8))
    a = ap.parse_args()
    C = a.cache.expanduser(); OUT = C / a.name; OUT.mkdir(exist_ok=True)
    warm = [dict(tp.PARAMS, **v) for v in json.loads(a.warm.expanduser().read_text())['params'].values()] if a.warm else []
    ks, m = tp.keys(C), tp.meta(C)
    seqs = sorted({m.get(k, {}).get('seq', k.rsplit('_', 1)[0]) for k in ks})
    hold = set(seqs[::max(1, len(seqs) // a.holdout)][:a.holdout]) if a.holdout and len(seqs) > a.holdout else set()
    seq_of = lambda k: m.get(k, {}).get('seq', k.rsplit('_', 1)[0])
    tune_k, hold_k = [k for k in ks if seq_of(k) not in hold], [k for k in ks if seq_of(k) in hold]
    print('%d frames: search on %d (%d sequences), held out %d (%s)' % (len(ks), len(tune_k), len(seqs) - len(hold), len(hold_k), ', '.join(sorted(hold))), flush=True)

    DATA += [tp.load(C, k, a.scale) for k in tune_k]
    with Pool(a.workers) as pool:
        idx = range(len(DATA)); base = evaluate(pool, idx, {})
        print('plain output: PSNR %.2f  SSIM %.4f  Q_T %.3f' % (base['PSNR'], base['SSIM'], base['Q_T']), flush=True)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = 'sqlite:///%s' % (OUT / 'study.db'); studies = {}
        for rule, (dp, ds) in RULES.items():
            def objective(t, dp=dp, ds=ds, rule=rule):
                r = evaluate(pool, idx, space(t)); t.set_user_attr('rule', rule)
                for k, v in r.items(): t.set_user_attr(k, v)
                t.set_user_attr('c', [base['PSNR'] - dp - r['PSNR'], base['SSIM'] - ds - r['SSIM']])   # <= 0: within the limit
                return r['Q_T']
            sampler = optuna.samplers.TPESampler(seed=list(RULES).index(rule), multivariate=True, constraints_func=lambda t: t.user_attrs['c'])
            st = studies[rule] = optuna.create_study(study_name='thermal_' + rule, storage=storage, load_if_exists=True, direction='maximize', sampler=sampler)
            if not st.trials:
                for e in ENQUEUE + warm: st.enqueue_trial(dict(tp.PARAMS, **e), skip_if_exists=True)
            left = a.trials - len([t for t in st.trials if t.state.is_finished()])
            for n in range(max(left, 0)):
                st.optimize(objective, n_trials=1)
                if (n + 1) % 25 == 0 or n + 1 == left:
                    ok = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE and max(t.user_attrs['c']) <= 0]
                    print('%-8s %d trials, best Q_T within the limit %.3f' % (rule, len(st.trials), max(t.value for t in ok) if ok else float('nan')), flush=True)

    done, seen = [], set()
    for st in studies.values():                                  # the starting points are in every search: kept once
        for t in st.trials:
            k = tuple(sorted(t.params.items()))
            if t.state == optuna.trial.TrialState.COMPLETE and k not in seen: seen.add(k); done.append(t)
    pts = [(t.user_attrs['PSNR'], t.user_attrs['Q_T']) for t in done]
    pareto = sorted((t for t, (p, q) in zip(done, pts) if not any(p2 >= p and q2 >= q and (p2, q2) != (p, q) for p2, q2 in pts)),
                    key=lambda t: -t.user_attrs['PSNR'])
    with open(OUT / 'pareto.csv', 'w', newline='') as f:
        cols = ['PSNR', 'SSIM', 'Q_T', 'Qabf', 'SCD', 'MI_T']; w = csv.writer(f); w.writerow(['search#trial'] + cols + list(tp.PARAMS))
        for t in pareto: w.writerow(['%s#%d' % (t.user_attrs['rule'], t.number)] + ['%.4f' % t.user_attrs[c] for c in cols] + [full_params(t)[k] for k in tp.PARAMS])
    print('Pareto front (search frames, scale %g):' % a.scale)
    for t in pareto: print('  %-8s #%-4d PSNR %.2f  SSIM %.4f  Q_T %.3f' % (t.user_attrs['rule'], t.number, t.user_attrs['PSNR'], t.user_attrs['SSIM'], t.user_attrs['Q_T']))

    chosen = {}
    for name, (dp, ds) in RULES.items():
        ok = [t for t in done if t.user_attrs['PSNR'] >= base['PSNR'] - dp - 1e-9 and t.user_attrs['SSIM'] >= base['SSIM'] - ds - 1e-9]
        if ok: chosen[name] = full_params(max(ok, key=lambda t: t.user_attrs['Q_T']))
    print('chosen:', json.dumps(chosen, indent=1))

    # the chosen settings at full size, on the search frames and on the held-out sequences
    DATA.clear(); DATA += [tp.load(C, k) for k in tune_k + hold_k]
    parts = {'search': range(len(tune_k)), 'held out': range(len(tune_k), len(DATA))}
    res = {}
    with Pool(a.workers) as pool:
        for name, params in [('plain', dict(tp.PARAMS))] + list(chosen.items()):
            res[name] = {p: evaluate(pool, i, params, full=True) for p, i in parts.items() if len(i)}
            for p, r in res[name].items():
                print('%-9s %-8s PSNR %.2f  SSIM %.4f  Q_T %.3f  Qabf %.3f  SCD %.3f  MI_T %.3f  T_edges %.3f' % (name, p, *(r[k] for k in ('PSNR', 'SSIM', 'Q_T', 'Qabf', 'SCD', 'MI_T', 'T_edges'))))
    (OUT / 'tuned.json').write_text(json.dumps(dict(params=chosen, val=res, rules=RULES, held_out=sorted(hold), trials=len(done)), indent=1))
    print('->', OUT / 'tuned.json')
