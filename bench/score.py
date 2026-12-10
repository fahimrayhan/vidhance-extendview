"""Scores finished runs again, on other test images or with other scoring options, without training.

    python -m bench.score out/bench/real_v1w/A_fusion/naf_none [more runs] \\
        --test data/batch_9 --test-list bench/splits/batch_9_final.txt --tag final

Writes <run>/<tag>/{metrics.json, per_image.csv}. --ir scores a model with a thermal input again with that frame changed.
"""
import argparse
import csv
import json
from pathlib import Path

import torch

from . import data as D
from .engine import CL, DEV, at, evaluate, mean
from .models import build, uses_ir


def score(run, items, tag, tile=None, ir=()):
    """Scores one run folder on items, writes <run>/<tag>/ and returns the result row. A run given as folder@0.5 is run on
    the frame at half size (engine.at) and writes <run>/<tag>@0.5/."""
    tag = tag + ''.join(str(run).partition('@')[1:])
    run, scale, detail = at(run)
    run = Path(run)
    m = json.loads((run / 'metrics.json').read_text())
    spec, tile = m['spec'], m['cfg']['tile'] if tile is None else tile
    net = build(spec).to(DEV)
    if (run / 'best.pt').exists():
        net.load_state_dict(torch.load(run / 'best.pt', map_location=DEV))
    with torch.no_grad():
        sc = evaluate(net.to(memory_format=CL), items, ('real', 'flat', *ir) if uses_ir(spec) and items[0]['ir'] is not None else ('real',),
                      tile=tile, hazy=True, scale=scale, detail=detail)
    row = dict(name=m['name'], run=str(run), n_test=len(items), tile=tile, scale=scale, detail=detail, fog=m['cfg'].get('fog'))
    for k, rows in sc.items():
        row['psnr' + ('' if k == 'real' else '_' + k)], row['ssim' + ('' if k == 'real' else '_' + k)] = mean(rows)
    out = run / tag
    out.mkdir(exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(row, indent=1))
    with open(out / 'per_image.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['group', 'image'] + [x + '_' + k for k in sc for x in ('psnr', 'ssim')])
        for i, it in enumerate(items):
            w.writerow([it['group'], it['name']] + ['%.4f' % v for k in sc for v in sc[k][i]])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='run folders holding metrics.json (+ best.pt for trained models)')
    ap.add_argument('--test', nargs='+', required=True)
    ap.add_argument('--test-list', help='only the images listed in this file, one <folder>/<file> per line')
    ap.add_argument('--tag', required=True, help='name of the folder the scores are written to, below each run')
    ap.add_argument('--each', action='store_true', help='score every --test folder on its own (tag <tag>_<folder>) and print one table')
    ap.add_argument('--tile', type=int, help='default: as the run was scored')
    ap.add_argument('--ir', nargs='*', default=[], help='also score with the thermal frame changed: other (the frame of another picture), '
                    'shift16 (moved by 16 px); columns psnr_<name>')
    a = ap.parse_args()
    sets = [(Path(r).name, D.discover(r)) for r in a.test] if a.each else [('', [it for r in a.test for it in D.discover(r)])]
    if a.test_list:
        want = set(Path(a.test_list).read_text().split())
        sets = [(n, [i for i in items if i['hazy'].parent.parent.name + '/' + i['name'] in want]) for n, items in sets]
        if sum(len(items) for n, items in sets) != len(want):
            raise SystemExit('not all of the %d images of %s found in --test' % (len(want), a.test_list))
    table = {}
    for n, items in sets:
        print('%s%d images, target: %s' % (n + ': ' if n else '', len(items), sorted({i['clear'].parent.name for i in items})), flush=True)
        for run in map(Path, a.runs):
            row = score(run, items, a.tag + ('_' + n if n else ''), a.tile, a.ir)
            table.setdefault(str(run), {})[n] = row
            print('  %-46s %.2f dB / %.4f   hazy %.2f / %.4f%s' % (str(run)[-46:], row['psnr'], row['ssim'], row.get('psnr_hazy', 0), row.get('ssim_hazy', 0),
                                                                 '   flat thermal %.2f dB' % row['psnr_flat'] if 'psnr_flat' in row else '')
                  + ''.join('   %s %.2f' % (k, row['psnr_' + k]) for k in a.ir if 'psnr_' + k in row), flush=True)
    if a.each:
        names = [n for n, _ in sets]
        print('\n%-46s' % 'run' + ''.join('  %-16s' % n[:16] for n in names))
        r0 = next(iter(table.values()))
        print('%-46s' % 'hazy input' + ''.join('  %5.2f / %.3f   ' % (r0[n]['psnr_hazy'], r0[n]['ssim_hazy']) for n in names))
        for run, rows in table.items():
            print('%-46s' % run[-46:] + ''.join('  %5.2f / %.3f   ' % (rows[n]['psnr'], rows[n]['ssim']) for n in names))


if __name__ == '__main__':
    main()
