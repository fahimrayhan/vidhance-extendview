"""Trains the models of one phase and writes <out>/<phase>/results.csv.

  python -m bench.run --list
  python -m bench.run --phase A_fusion --only naf_none --train <fog-free rgb + ir pairs> --test data/batch_9

--train / --val / --test are folders in any layout of data.py. Without --val (or --test) whole clips or scenarios of the
training folders are held out for it. The Blender renders are for scoring only: a rendered batch in --train or --val is
refused unless --train-on-renders is given (with --train-list for the part of the batch to train on; a model trained
that way has seen the scenes of the batch and its scores on the batch are not blind). Real hazy photographs with a
reference (prepare_real.py) may be trained on. Finished runs are skipped, so a stopped phase continues where it was.
"""
import argparse
import csv
from pathlib import Path

from . import data as D
from .engine import train
from .experiments import PHASES

COLS = ['name', 'psnr', 'ssim', 'psnr_hazy', 'ssim_hazy', 'psnr_flat', 'ssim_flat', 'val_psnr',
        'params', 'fps', 'vram_gb', 'it_per_s', 'train_min']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phase', choices=list(PHASES))
    ap.add_argument('--list', action='store_true', help='print the runs of every phase and stop')
    ap.add_argument('--train', nargs='+')
    ap.add_argument('--val', nargs='+')
    ap.add_argument('--test', nargs='+')
    ap.add_argument('--only', help='comma-separated run names')
    ap.add_argument('--out', default='out/bench')
    ap.add_argument('--stride', type=int, default=3, help='use every n-th frame of a clip (neighbours are near-duplicates)')
    ap.add_argument('--test-list', help='score only the test images listed in this file, one <folder>/<file> per line. '
                    'bench/splits/batch_9_subset.txt is one still of each of the 244 scenarios of batch_9')
    ap.add_argument('--train-on-renders', action='store_true', help='allow rendered batches in --train / --val')
    ap.add_argument('--train-list', help='with --train-on-renders: train only on the rendered images listed in this file (as --test-list), '
                    'so that the other scenarios of the batch can stay a test, e.g. bench/splits/batch_9_ft_train.txt')
    for k in ('iters', 'batch', 'crop', 'val_every', 'seed', 'workers', 'tile'):
        ap.add_argument('--' + k.replace('_', '-'), type=int)
    ap.add_argument('--ir-dropout', type=float, help='share of the training batches that get a flat thermal frame')
    ap.add_argument('--lr', type=float)
    ap.add_argument('--loss', help='l1_ssim (default, dehazing) or a fusion loss: fuse_gmaxc:30 (edge loss), fuse_target (target loss), fuse_detail, '
                                   'fuse_gmaxch:30, fuse_detailh, fuse_target_sparse, fuse_target:1 (engine.fusion_loss)')
    ap.add_argument('--teacher', help='distillation: a run folder; the output of that trained model on each training crop is the target '
                    'in place of the fog-free frame (with the dehazing loss)')
    ap.add_argument('--init', help='start from these weights (best.pt of another run of the same model), e.g. to fine-tune')
    ap.add_argument('--fog', choices=D.FOGS, help='synthetic fog for fog-free pairs (default v1, see data.sample)')
    ap.add_argument('--mix', help="share of each training dataset, e.g. 'segfly=3,wisard=2,llvip=0.5' (the others 1), or 'equal'. "
                    'Without it every frame is equally likely, so the largest dataset dominates')
    a = ap.parse_args()
    if a.list or not a.phase:
        for ph, runs in PHASES.items():
            print('\n%s  (%d runs)' % (ph, len(runs)))
            for name, spec, cfg in runs:
                print('  %-30s %s %s' % (name, spec, cfg or ''))
        return

    if not a.train:
        raise SystemExit('give --train')
    get = lambda roots: [it for r in roots for it in D.discover(r, a.stride)]
    tr = get(a.train)
    if a.train_list:
        want = set(Path(a.train_list).read_text().split())
        rendered = lambda i: i['hazy'] is not None and D.source(i).startswith('batch_')
        tr = [i for i in tr if not rendered(i) or i['hazy'].parent.parent.name + '/' + i['name'] in want]
        if sum(map(rendered, tr)) != len(want):
            raise SystemExit('%d of the %d images of %s found in --train' % (sum(map(rendered, tr)), len(want), a.train_list))
    te = get(a.test) if a.test else None
    va = get(a.val) if a.val else None
    if te is None:
        tr, te = D.split_groups(tr, .15, seed=1)
    if va is None:
        tr, va = D.split_groups(tr, .10, seed=2)
    if a.test_list:
        want = set(Path(a.test_list).read_text().split())
        te = [i for i in te if i['hazy'].parent.parent.name + '/' + i['name'] in want]
        if len(te) != len(want):
            raise SystemExit('%d of the %d images of %s found in --test' % (len(te), len(want), a.test_list))
    if not a.train_on_renders and any(i['hazy'] is not None and D.source(i).startswith('batch_') for i in tr + va):
        raise SystemExit('rendered (Blender) frames in --train / --val: they are for scoring only (--train-on-renders to allow)')
    for label, items in (('train', tr), ('val', va), ('test', te)):
        syn, real = sum(i['hazy'] is None for i in items), sum(i['hazy'] is not None for i in items)
        kind = '  (%s)' % ', '.join(x for x in ('%d fog-free: synthetic fog' % syn if syn else '', '%d hazy pairs' % real if real else '') if x)
        print('%-5s %5d frames, %3d groups%s' % (label, len(items), len({i['group'] for i in items}), kind))
    leak = {i['group'] for i in tr} & ({i['group'] for i in va} | {i['group'] for i in te})
    if leak:
        raise SystemExit('groups in both train and val/test: %s' % sorted(leak)[:5])

    over = {k: getattr(a, k) for k in ('iters', 'batch', 'crop', 'val_every', 'seed', 'workers', 'tile', 'fog', 'ir_dropout', 'lr', 'init', 'loss', 'teacher') if getattr(a, k) is not None}
    if a.mix:
        over['mix'] = {} if a.mix == 'equal' else {k: float(v) for k, v in (x.split('=') for x in a.mix.split(','))}
        n = {}
        for i in tr:
            n[D.source(i)] = n.get(D.source(i), 0) + 1
        tot = sum(over['mix'].get(k, 1.) for k in n)
        print('mix   ' + ', '.join('%s %.0f %% (%d frames)' % (k, 100 * over['mix'].get(k, 1.) / tot, n[k]) for k in sorted(n)))
    out = Path(a.out) / a.phase
    rows = []
    for name, spec, cfg in PHASES[a.phase]:
        if a.only and name not in a.only.split(','):
            continue
        rows.append(train(name, spec, tr, va, te, out, **{**cfg, **over}))
        r = rows[-1]
        print('== %-28s test %.2f dB / %.4f%s' % (name, r['psnr'], r['ssim'], '   flat thermal %.2f dB' % r['psnr_flat'] if 'psnr_flat' in r else ''),
              flush=True)
    rows.sort(key=lambda r: -r['psnr'])
    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, COLS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: '' if v is None else ('%.3f' % v if isinstance(v, float) else str(v))
    print('\n' + '  '.join('%-12s' % c[:12] for c in COLS))
    for r in rows:
        print('  '.join('%-12s' % fmt(r.get(c))[:28] for c in COLS))
    print('\nwrote', out / 'results.csv')


if __name__ == '__main__':
    main()
