"""Real hazy photographs with a haze-free reference, as test and training sets in the snapshot layout of data.py,
without a thermal frame:

    <out>/<set>_{train,test}/{visible_fog, visible_no_fog}/<scene>_real_<n>.png

    python -m bench.prepare_real          # from data/public/real_haze to data/real_haze

Every scene is its own group (data.discover), so a split never puts one scene on both sides.

  from <src>/ntire (huggingface.co/datasets/dronefreak/NTIRE-Haze): a haze machine outdoors, the reference is the same
  scene photographed without it
    ohaze       45 scenes, even haze          (Ancuti et al. 2018)   test = 41-45, the split of the published models
    nhhaze      55 scenes, patchy haze        (Ancuti et al. 2020)   test = 51-55
    densehaze   55 scenes, very dense haze    (Ancuti et al. 2019)   test = 51-55

  from <src>/klay/x (Real-World-Datasets.zip of huggingface.co/datasets/klay11/dehazing-realworld-resideout)
    rw2ah       1,758 pairs of 465 webcam views in natural haze: landscapes, vegetation, buildings (Fang et al. 2025).
                The published train / test split has 142 of its 183 test views in the training part as well, so the
                views are split again here: every fifth view (by a hash of its name) is test
    hdnh        40 scenes, patchy haze, NTIRE 2023                    test only: never trained on
    ntire24     40 scenes, dense and patchy haze, NTIRE 2024          test only
    ihaze       30 indoor scenes (Ancuti et al. 2018)                 test only
    nighthaze   8 lamp-lit table scenes x 7 haze levels (night-haze-ext, Filin et al.)   test only

  from <src>/revide (huggingface.co/datasets/dronefreak/REVIDE-indoor, Zhang et al. 2021)
    revide      real hazy video indoors, a robot arm repeats the camera path without haze. Every 4th frame of the
                6 test clips, test only

The frames are reduced to at most 1600 px on the long side (the haze-machine sets are up to 6000 px).
"""
import argparse
import hashlib
import re
from pathlib import Path

import cv2

IMG = ('.png', '.jpg', '.jpeg')


def ntire(src):
    for name, (folder, last_train) in dict(ohaze=('O-HAZE', 40), nhhaze=('NH-HAZE', 50), densehaze=('Dense-Haze', 50)).items():
        files = [f for f in (src / 'ntire' / folder).rglob('*') if f.suffix.lower() in IMG]
        num = lambda f: int(re.match(r'(\d+)', f.name).group(1))
        hazy = {num(f): f for f in files if 'hazy' in f.name.lower()}
        clear = {num(f): f for f in files if 'gt' in f.name.lower()}
        for i in sorted(set(hazy) & set(clear)):
            yield name + ('_train' if i <= last_train else '_test'), '%02d_real_0' % i, hazy[i], clear[i]


def klay(src):
    x = src / 'klay' / 'x'
    for part in ('train', 'test'):
        for f in sorted((x / 'RW2AH_Seg' / part / 'input').glob('*.png')):
            view, n = f.stem.rsplit('-', 1)
            test = int(hashlib.sha1(view.encode()).hexdigest(), 16) % 5 == 0
            yield 'rw2ah' + ('_test' if test else '_train'), '%s_real_%s' % (view, n), f, x / 'RW2AH_Seg' / part / 'gt' / f.name
    for part, hz, gt in (('Train', 'hazy', 'clean'), ('Test', 'hazy', 'clean')):
        for f in sorted((x / 'HD-NH-HAZE' / part / hz).glob('*.png')):
            yield 'hdnh_test', '%s_real_0' % f.stem.replace('_', '-'), f, x / 'HD-NH-HAZE' / part / gt / f.name
    for f in sorted((x / 'NTIRE24' / 'hazy').iterdir()):
        yield 'ntire24_test', '%s_real_0' % f.stem, f, x / 'NTIRE24' / 'clear' / f.name
    for f in sorted((x / 'I-HAZE' / 'input').iterdir()):
        yield 'ihaze_test', '%s_real_0' % f.stem.split('_')[0], f, x / 'I-HAZE' / 'gt' / f.name.replace('hazy', 'GT')
    night = next((x / 'NIGHT-HAZE').iterdir()) / 'night-haze-ext' / 'jpg'
    for level in range(1, 8):
        for f in sorted((night / ('hazy-%d' % level)).iterdir()):
            stage, light = f.stem.split('_')                      # the lamps change, the table does not: a stage is the group
            yield 'nighthaze_test', '%s_real_%s-%d' % (stage, light, level), f, night / 'gt' / f.name


def revide(src, step=4):
    for clip in sorted((src / 'revide' / 'Test' / 'hazy').iterdir()):
        for f in sorted(clip.glob('*.JPG'))[::step]:
            yield 'revide_test', '%s_real_%s' % (clip.name, f.stem), f, src / 'revide' / 'Test' / 'gt' / clip.name / f.name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='data/public/real_haze')
    ap.add_argument('--out', default='data/real_haze')
    ap.add_argument('--long-side', type=int, default=1600)
    ap.add_argument('--only', help='comma-separated sources: ntire, klay, revide')
    a = ap.parse_args()
    n = {}
    for fn in (ntire, klay, revide):
        if a.only and fn.__name__ not in a.only.split(','):
            continue
        for folder, name, hazy, clear in fn(Path(a.src)):
            d = Path(a.out) / folder
            for kind, f in (('visible_fog', hazy), ('visible_no_fog', clear)):
                (d / kind).mkdir(parents=True, exist_ok=True)
                im = cv2.imread(str(f), cv2.IMREAD_COLOR)
                s = a.long_side / max(im.shape[:2])
                if s < 1:
                    im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(d / kind / (name + '.png')), im)
            n[folder] = n.get(folder, 0) + 1
    for k in sorted(n):
        print('%-16s %d pairs' % (k, n[k]))


if __name__ == '__main__':
    main()
