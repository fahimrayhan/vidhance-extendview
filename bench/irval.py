"""Do the models use the thermal frame on public pairs with synthetic fog (the data they were trained for), in scenes
they never trained on?

    python -m bench.irval --split SYN+rw2ah_train out/bench/real_v1w/A_fusion/naf_dual

run.py holds out a tenth of the scenes of its --train folders for validation, and which tenth depends on the whole
list of folders. Give one --split for every training stage the runs went through: the folders of --train, joined
by '+', where SYN stands for the three folders of public pairs and a bare name for a folder of
data/real_haze. Only pairs from scenes held out in every split are scored (up to 120), with the real
thermal frame, a flat one and the thermal frame of another picture.
"""
import argparse
import json
from pathlib import Path

import torch

from . import data as D
from .engine import CL, DEV, evaluate, mean
from .models import build

SYN = ['data/train_pairs', 'data/train_pairs_nature', 'data/train_pairs_rural']
MODES = ('real', 'flat', 'other')


def held_out(splits, limit=120):
    """Public pairs whose scene is in the validation tenth of every split (as run.py draws it: 10 %, seed 2)."""
    syn = [it for r in SYN for it in D.discover(r)]
    keep = {it['group'] for it in syn}
    for s in splits:
        roots = [x for part in s.split('+') for x in (SYN if part == 'SYN' else ['data/real_haze/' + part])]
        items = [it for r in roots for it in D.discover(r)]
        keep &= {it['group'] for it in D.split_groups(items, .10, seed=2)[1]}
    va = [it for it in syn if it['group'] in keep]
    return va[::max(1, len(va) // limit)][:limit]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='run folders holding metrics.json and best.pt')
    ap.add_argument('--fog', default='v1', help='fog generators, comma-separated')
    ap.add_argument('--split', action='append', required=True, help="training folders of one stage, e.g. SYN+rw2ah_train")
    a = ap.parse_args()
    va = held_out(a.split)
    print('%d pairs from %d scenes that are held out in %s' % (len(va), len({i['group'] for i in va}), ' and '.join(a.split)), flush=True)
    for fog in a.fog.split(','):
        for run in map(Path, a.runs):
            m = json.loads((run / 'metrics.json').read_text())
            net = build(m['spec']).to(DEV)
            net.load_state_dict(torch.load(run / 'best.pt', map_location=DEV))
            sc = evaluate(net.to(memory_format=CL), va, MODES, tile=256, hazy=True, fog=fog)
            print('fog %-3s %-36s hazy %.2f/%.3f | ' % (fog, '/'.join(run.parts[-3:]), *mean(sc['hazy']))
                  + '  '.join('%s %.2f/%.3f' % (k, *mean(sc[k])) for k in MODES), flush=True)


if __name__ == '__main__':
    main()
