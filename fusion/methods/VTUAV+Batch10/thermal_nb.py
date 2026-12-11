"""Runs the setup, training (finished runs are only loaded) and selection cells of thermal.ipynb and returns their
namespace, for the cache scripts. Run from the repo root, with the environment variables of thermal.ipynb."""
import json, os
from pathlib import Path


def load():
    nb = Path(__file__).parent.parent / 'VTUAV+Batch6' / 'thermal.ipynb'     # its trained weights and selection are reused
    cells = [''.join(c['source']) for c in json.loads(nb.read_text())['cells'] if c['cell_type'] == 'code']
    upto = next(i for i, c in enumerate(cells) if 'SAVE = [' in c)          # the batch evaluation cell is not run
    g = {'__name__': '__main__'}
    for c in cells[:upto]: exec(compile(c, str(nb), 'exec'), g)
    if os.environ.get('EVAL_DIR'): g['EVAL_BATCH'] = batch_name()
    fit = g['registration']
    def registration(ann, w, h):
        """Fitted from the box pairs as in thermal.ipynb; where that fails, the exact half-scale mapping of the renders."""
        try: return fit(ann, w, h)
        except (AssertionError, ValueError, KeyError) as e:
            print('registration of %s not fitted (%s): half scale used' % (ann, e)); return [.5, 0., .5, 0.]
    g['registration'] = registration
    return g


def batch_name():
    """batch_10 for EVAL_DIR=.../batch_10 or for a folder that contains only batch_10."""
    d = Path(os.environ['EVAL_DIR'])
    if not (d / 'visible_fog').exists():
        sub = [p for p in d.iterdir() if p.is_dir() and not p.name.startswith(('_', '.'))]
        if len(sub) == 1: d = sub[0]
    return d.name
