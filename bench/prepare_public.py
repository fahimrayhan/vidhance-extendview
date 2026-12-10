"""Turns the public visible + thermal datasets into the fog-free pair layout of data.py:

    <out>/<dataset>_<group>/{rgb, ir}/<name>

`group` is a camera, a sequence or a run of neighbouring frames: whole groups are held out for validation.
Neighbouring frames are near-duplicates, so only every n-th one is kept.

    python -m bench.prepare_public --src data/public --out data/train_pairs

Expected below --src (each is skipped if missing), all from public Hugging Face mirrors:
    llvip/LLVIP.zip                    jsonhash/LLVIP                      street cameras at night, 1280x1024
    dronevehicle/{train,val}.zip       nonameplease/DroneVehicleNoBorder   drone, top-down, day and night, 640x512
    m3fd/{train,val}/images/*.tiff     Frencis/M3FD_RGBT                   ground level, day / night / overcast, 1024x768
    m3fd/{train,val}/labels/*.txt      the same                            its boxes (YOLO format), read by detect.py only
    segfly/train-*.parquet             markus-42/SegFly                    drone at 30-50 m, rural / industrial / urban, all seasons,
                                                                           640x512; only the files below 150 MB (see segfly())
and from the WiSARD project page (sites.google.com/uw.edu/wisard):
    wisard/WiSARD_Multi_Modal_Sample.zip                                   drone over forest, one flight, 3840x2160 + 640x512
"""
import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np


def put(out, group, kind, name, data):
    d = out / group / kind
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(data)


def llvip(src, out, step=4):
    z = zipfile.ZipFile(src / 'llvip/LLVIP.zip')
    names = sorted(n for n in z.namelist() if '/visible/train/' in n and n.endswith('.jpg'))
    by_cam = {}
    for n in names:
        by_cam.setdefault(Path(n).name[:2], []).append(n)       # the first two digits are the camera
    k = 0
    for cam, ns in by_cam.items():
        for n in ns[::step]:
            put(out, 'llvip_' + cam, 'rgb', Path(n).name, z.read(n))
            put(out, 'llvip_' + cam, 'ir', Path(n).name, z.read(n.replace('/visible/', '/infrared/')))
            k += 1
    return k


def llvip_test(src, out, step=12):
    """The test split of LLVIP: seven cameras that are not in its training split. A synthetic-haze test on frames no
    model trained on (score.py puts the v1 fog on them)."""
    z = zipfile.ZipFile(src / 'llvip/LLVIP.zip')
    names = sorted(n for n in z.namelist() if '/visible/test/' in n and n.endswith('.jpg'))
    for n in names[::step]:
        put(out, 'llvip_' + Path(n).name[:2], 'rgb', Path(n).name, z.read(n))
        put(out, 'llvip_' + Path(n).name[:2], 'ir', Path(n).name, z.read(n.replace('/visible/', '/infrared/')))
    return len(names[::step])


def dronevehicle(src, out, steps=(('val', 1), ('train', 4)), chunk=100):
    k = 0
    for split, step in steps:
        z = zipfile.ZipFile(src / 'dronevehicle' / (split + '.zip'))
        names = sorted(n for n in z.namelist() if '/rgb/images/' in n and n.lower().endswith('.jpg'))
        for i, n in enumerate(names):
            if i % step:
                continue
            g = 'dronevehicle_%s_%03d' % (split, i // chunk)    # neighbouring numbers are neighbouring frames
            put(out, g, 'rgb', Path(n).name, z.read(n))
            put(out, g, 'ir', Path(n).name, z.read(n.replace('/rgb/', '/ir/')))
            k += 1
    return k


def m3fd(src, out, chunk=60):
    k = 0
    for split in ('train', 'val'):
        for i, f in enumerate(sorted((src / 'm3fd' / split / 'images').glob('*.tiff'))):
            im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)       # 4 channels: B, G, R, thermal
            if im is None or im.ndim != 3 or im.shape[2] != 4:
                print('skipped', f)
                continue
            g = 'm3fd_%s_%03d' % (split, i // chunk)
            for kind, a in (('rgb', im[..., :3]), ('ir', im[..., 3])):
                put(out, g, kind, f.stem + '.png', cv2.imencode('.png', a)[1].tobytes())
            k += 1
    return k


def wisard(src, out, step=2, scale=.64, cx=.512, cy=.521):
    """WiSARD multi-modal sample (drone over forest). The thermal camera sees a fixed part of the visible frame:
    64 % of its width around (0.512, 0.521), found by matching edges on 22 frames (spread 0.7 % in scale, 1 % in
    position). That part of the visible frame is cut out and reduced to 1280x1024; thermal stays 640x512."""
    z = zipfile.ZipFile(src / 'wisard/WiSARD_Multi_Modal_Sample.zip')
    vis = sorted(n for n in z.namelist() if '_VIS_' in n and n.endswith('.jpeg'))
    ir = {n.rsplit('_', 1)[1]: n for n in z.namelist() if '_IR_' in n and n.endswith('.jpeg')}
    k = 0
    for n in vis[::step]:
        key = n.rsplit('_', 1)[1]
        if key not in ir:
            continue
        v = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
        h, w = v.shape[:2]
        cw, ch = scale * w, scale * w * 512 / 640
        x0, y0 = int(round(cx * w - cw / 2)), int(round(cy * h - ch / 2))
        v = cv2.resize(v[max(y0, 0):y0 + int(round(ch)), max(x0, 0):x0 + int(round(cw))], (1280, 1024), interpolation=cv2.INTER_AREA)
        g = 'wisard_' + Path(n).parent.name.split('_VIS_')[0]
        put(out, g, 'rgb', key.replace('.jpeg', '.png'), cv2.imencode('.png', v)[1].tobytes())
        put(out, g, 'ir', key.replace('.jpeg', '.png'), cv2.imencode('.png', cv2.imdecode(np.frombuffer(z.read(ir[key]), np.uint8), 0))[1].tobytes())
        k += 1
    return k


def segfly(src, out, step=2):
    """SegFly: drone at 30-50 m over rural, industrial and urban ground in all seasons, registered 640x512 pairs.
    Of its 761 parquet files (191 GB) only the 318 below 150 MB hold thermal rows (21 GB); the others are
    4000x3000 RGB frames without thermal. Every second of the small ones is enough. A file is one run of about 47
    consecutive frames and becomes one group; every `step`-th frame is kept."""
    import pyarrow.parquet as pq
    k = 0
    for f in sorted((src / 'segfly').glob('*.parquet')):
        for i, r in enumerate(pq.ParquetFile(f).read().to_pylist()):
            if r['modality'] != 'thermal' or i % step or not r['RGB_aligned']:
                continue
            ir = cv2.imdecode(np.frombuffer(r['image']['bytes'], np.uint8), cv2.IMREAD_GRAYSCALE)
            if ir is None:
                continue
            g = 'segfly_%s_%s_%s' % (r['scene'].replace('_', ''), r['altitude'], f.name.split('-')[1])
            name = '%s_%02d' % (Path(r['image']['path'] or 'frame').stem, i)
            put(out, g, 'rgb', name + '.jpg', r['RGB_aligned']['bytes'])
            put(out, g, 'ir', name + '.png', cv2.imencode('.png', ir)[1].tobytes())
            k += 1
    return k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default='data/public')
    ap.add_argument('--out', default='data/train_pairs')
    ap.add_argument('--only', help='comma-separated: llvip, dronevehicle, m3fd, wisard, segfly; llvip_test (a test set, only when named)')
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    for name, fn in (('llvip', llvip), ('llvip_test', llvip_test), ('dronevehicle', dronevehicle), ('m3fd', m3fd), ('wisard', wisard), ('segfly', segfly)):
        if name not in a.only.split(',') if a.only else name == 'llvip_test':
            continue
        try:
            print('%-13s %5d pairs' % (name, fn(src, out)), flush=True)
        except FileNotFoundError as e:
            print('%-13s skipped: %s' % (name, e), flush=True)


if __name__ == '__main__':
    main()
