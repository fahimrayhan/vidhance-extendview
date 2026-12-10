"""Fetches the code of IASSF (Li et al., arXiv 2411.12586), whose network models.Joint builds the transformer from.

    python -m bench.iassf               # once: clones github.com/fangjiaqi0909/IASSF to data/pretrained/fusion/IASSF

The repository is for academic use only, so none of its code is copied into this branch. Only its network classes are
used; the transformer is trained here from scratch and the published weights are not loaded. It needs timm.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'pretrained' / 'fusion' / 'IASSF'
REPO = 'https://github.com/fangjiaqi0909/IASSF'


def prepare():
    if not ROOT.exists():
        ROOT.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '-q', '--depth', '1', REPO, str(ROOT)], check=True)


def networks():
    """The module holding the two network classes of IASSF: iassf() (restoration) and RestormerUNet() (fusion)."""
    if not ROOT.exists():
        raise FileNotFoundError('%s is missing: run python -m bench.iassf once' % ROOT)
    sys.path.insert(0, str(ROOT))                               # its modules import each other by name
    try:
        spec = importlib.util.spec_from_file_location('iassf_models', ROOT / 'models' / 'IASSF.py')
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.path.pop(0)
    return m


if __name__ == '__main__':
    prepare()
    print('ready:', ROOT)
