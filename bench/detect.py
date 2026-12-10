"""Does a detector find more people and vehicles in the output? Average precision on labelled visible + thermal pairs
under synthetic fog, and on real haze, where no fog-free frame exists.

    D=A_fusion/naf_dual
    python -m bench.detect "plain dehazer=out/bench/real_v1w/$D" "edge loss=out/bench/fuse_gmaxc30/$D" \\
        "target loss=out/bench/fuse_target/$D" --classic laplacian_pyramid --set llvip \\
        --out out/bench/detect_llvip.json --sheet out/look/detect_llvip.jpg
    python -m bench.detect --summary out/bench/detect_llvip.json       # the table again, no GPU

    set     frames                                                     labels              haze
    llvip   LLVIP test split: 7 street cameras at night, none of       people              synthetic (v1)
            them in the training data (data/public/llvip/LLVIP.zip)
    m3fd    M3FD frames of the groups run.py held out for validation   people, vehicles    synthetic (v1)
            (--split); frames of the same drives were trained on
    rddts   RDDTS: real hazy drone photographs of HazyDet, no thermal  vehicles            real
            frame and no fog-free frame
    stf     SeeingThroughFog: a car in real fog with a thermal camera, people, vehicles    real
            no fog-free frame (--weather; needs prepare_stf.py first)

The detector is torchvision's Faster R-CNN R50-FPN v2 trained on COCO. It never saw haze, a thermal frame or the
output of any of the models, so it stands in for a viewer that is adapted to none of them. Cars, buses and trucks
count as one class. Every picture of a frame goes through it: the hazy input, the fog-free frame (what a perfect
dehazer would reach), the thermal frame alone, the output of every run and, with --classic, a traditional fusion of
the first run's output with the thermal frame.

    AP50      average precision at IoU 0.5
    AP        the mean of it over IoU 0.50, 0.55 ... 0.95
    found     share of the labelled objects found with a score of at least 0.5
    wrong     detections per frame with a score of at least 0.5 that match no labelled object

The 95 % intervals come from resampling groups of frames (neighbouring frames of one camera or drive), and the
differences to the hazy input and to the first run use the same resamples. Synthetic fog is fixed per frame. On
`rddts` a run with a thermal input gets a flat thermal frame. On `stf` the frames are cut to what the thermal camera
covers and the thermal frame is stretched to the full range; groups of people, cyclists and regions marked as not
labelled count neither as found nor as wrong. Its two cameras are registered by one matrix (prepare_stf.py), which
leaves single objects about 10 to 20 px off.
"""
import argparse
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from . import data as D
from .edges import iou
from .engine import DEV, model, psnr, ssim, u8
from .models import uses_ir

COCO = dict(people=(1,), vehicles=(3, 6, 8))                    # person; car, bus, truck
IOUS = np.arange(.5, .96, .05)
SURE = .5
HAZY, CLEAR, THERMAL = 'hazy input', 'fog-free frame', 'thermal frame'
TILE, STRIP = (400, 320), 26                                    # one picture of the sheet, and its label


def _voc(root):
    return [[float(o.find('bndbox').find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')] for o in root.iter('object')]


def llvip(a):
    z = zipfile.ZipFile(Path(a.data) / 'public/llvip/LLVIP.zip')
    cams = {}
    for n in sorted(n for n in z.namelist() if '/visible/test/' in n and n.endswith('.jpg')):
        cams.setdefault(Path(n).name[:2], []).append(n)         # the first two digits are the camera
    im = lambda n, flag: cv2.imdecode(np.frombuffer(z.read(n), np.uint8), flag)

    def load(n):
        clear = cv2.cvtColor(im(n, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        ir = cv2.resize(im(n.replace('/visible/', '/infrared/'), cv2.IMREAD_GRAYSCALE), clear.shape[1::-1])
        xml = n.split('visible/')[0] + 'Annotations/' + Path(n).stem + '.xml'
        return None, ir, clear, dict(people=_voc(ET.fromstring(z.read(xml))))
    return [dict(name=Path(n).name, group='llvip_%s_%02d' % (cam, i // 50), load=lambda n=n: load(n))
            for cam, ns in cams.items() for i, n in enumerate(ns)]


def m3fd(a):
    from .irval import held_out
    kinds = {0: 'people', 1: 'vehicles', 2: 'vehicles', 5: 'vehicles'}          # 3 motorcycle and 4 lamp are left out

    def load(it):
        _, ir, clear = D.load(it)
        h, w = clear.shape[:2]
        gt = dict(people=[], vehicles=[])
        split = it['group'].split('_')[1]
        for line in (Path(a.data) / 'public/m3fd' / split / 'labels' / (Path(it['name']).stem + '.txt')).read_text().splitlines():
            c, x, y, bw, bh = map(float, line.split())
            if int(c) in kinds:
                gt[kinds[int(c)]].append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
        return None, ir, clear, gt
    return [dict(name=it['group'] + '/' + it['name'], group=it['group'], load=lambda it=it: load(it))
            for it in held_out(a.split, limit=10 ** 9) if it['group'].startswith('m3fd_')]


def rddts(a):
    root = Path(a.data) / 'public/hazydet/rddts/RDDTS'

    def load(f):
        hazy = cv2.cvtColor(cv2.imread(str(f), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return hazy, None, None, dict(vehicles=_voc(ET.parse(root / 'annotations' / (f.stem + '.xml')).getroot()))
    return [dict(name=f.name, group=f.stem, load=lambda f=f: load(f)) for f in sorted((root / 'images').glob('*.jpg'))]


def stf(a):
    from . import prepare_stf as S
    root = Path(a.data) / 'public/stf'
    dirs = S.folders(root)
    if not (root / 'fir_to_rgb.json').exists():
        raise SystemExit('run python -m bench.prepare_stf first: it fits where the thermal camera sees in the visible frame')
    reg = json.loads((root / 'fir_to_rgb.json').read_text())
    M, (x0, y0, x1, y1) = reg['fir_to_rgb'], reg['footprint']
    kinds = dict(Pedestrian='people', PassengerCar='vehicles', LargeVehicle='vehicles', Vehicle='vehicles')

    def load(n):
        rgb, th = S.read(dirs, n)
        ir = S.register(th, M, rgb.shape[1], rgb.shape[0])[y0:y1, x0:x1].astype(np.float32)
        lo, hi = np.percentile(ir, (.5, 99.5))                  # the camera stores a narrow range, in fog a sixth of the scale
        ir = np.clip((ir - lo) / max(hi - lo, 1.) * 255, 0, 255).astype(np.uint8)
        gt = dict(people=[], vehicles=[], ignore=[])
        for line in (dirs['cam_left_labels_TMP'] / (n + '.txt')).read_text().splitlines():
            f = line.split()
            if len(f) < 8:
                continue
            b = [float(v) for v in f[4:8]]
            c = [min(max(b[0], x0), x1) - x0, min(max(b[1], y0), y1) - y0, min(max(b[2], x0), x1) - x0, min(max(b[3], y0), y1) - y0]
            full, cut = (b[2] - b[0]) * (b[3] - b[1]), (c[2] - c[0]) * (c[3] - c[1])
            if full <= 0 or cut <= 0:
                continue                                        # no box in the picture, or outside what the thermal camera covers
            gt[kinds.get(f[0], 'ignore') if cut >= .5 * full else 'ignore'].append(c)
        return np.ascontiguousarray(rgb[y0:y1, x0:x1]), ir, None, gt
    names = S.split(dirs, a.weather)
    if not names:
        raise SystemExit('no frames for %s below %s' % (', '.join(a.weather), dirs['splits']))
    return [dict(name=n, group=n.rsplit('_', 1)[0], load=lambda n=n: load(n)) for n in names]       # a group is one recording


SETS = dict(llvip=llvip, m3fd=m3fd, rddts=rddts, stf=stf)
CLASSES = dict(llvip=('people',), m3fd=('people', 'vehicles'), rddts=('vehicles',), stf=('people', 'vehicles'))
SYNTHETIC, NO_THERMAL = ('llvip', 'm3fd'), ('rddts',)


def not_ignored(boxes, gt, ignore):
    """False for a detection that lies mostly in a region marked as not labelled and matches no labelled object."""
    def inside(b, g):
        return max(min(b[2], g[2]) - max(b[0], g[0]), 0) * max(min(b[3], g[3]) - max(b[1], g[1]), 0) / ((b[2] - b[0]) * (b[3] - b[1]) + 1e-9)
    return np.array([not any(inside(b, g) >= .5 for g in ignore) or any(iou(b, g) >= .5 for g in gt) for b in boxes], bool)


def match(boxes, scores, gt):
    """[[score, bits]], best score first; bit i is set when the detection is the best free match of a labelled box
    at IoU IOUS[i]."""
    order = np.argsort(-np.asarray(scores))
    bits = np.zeros(len(order), int)
    if len(gt) and len(order):
        m = np.array([[iou(boxes[d], g) for g in gt] for d in order])
        for i, thr in enumerate(IOUS):
            free = np.ones(len(gt), bool)
            for r in range(len(order)):
                v = np.where(free, m[r], -1.)
                j = int(v.argmax())
                if v[j] >= thr:
                    free[j] = False
                    bits[r] |= 1 << i
    return [[round(float(scores[d]), 4), int(b)] for d, b in zip(order, bits)]


def _measures(s, bits, w, n_gt, n_frames):
    """s best first, w = how often the frame of each detection was drawn."""
    aps = []
    for i in range(len(IOUS)):
        hit = (bits >> i) & 1
        tp, fp = np.cumsum(hit * w), np.cumsum((1 - hit) * w)
        prec = np.maximum.accumulate((tp / np.maximum(tp + fp, 1e-9))[::-1])[::-1]     # the best at that recall or beyond
        aps.append(float(np.sum(np.diff(np.concatenate([[0], tp / max(n_gt, 1e-9)])) * prec)))
    hit, sure = bits & 1, s >= SURE
    return np.array([aps[0], np.mean(aps), (hit * sure * w).sum() / max(n_gt, 1e-9), ((1 - hit) * sure * w).sum() / n_frames])


def summary(data, resamples=1000, seed=0):
    """{class: {row: dict(ap50, ap, found, wrong, each with _lo/_hi, d_hazy and d_first for ap50, psnr, ssim)}}."""
    frames, rows = data['frames'], data['rows']
    groups = sorted({f['group'] for f in frames})
    of = np.array([groups.index(f['group']) for f in frames])
    r = np.random.default_rng(seed)
    draws = [np.bincount(r.integers(len(groups), size=len(groups)), minlength=len(groups))[of] for _ in range(resamples)]
    ones, table = np.ones(len(frames)), {}
    for cls in data['classes']:
        gt = np.array([f['gt'].get(cls, 0) for f in frames])
        if not gt.sum():
            continue
        est, boot = {}, {}
        for row in rows:
            d = [(s, b, k) for k, f in enumerate(frames) for s, b in f['dets'][row].get(cls, [])]
            d.sort(key=lambda x: -x[0])
            s, bits, k = (np.array(z) for z in zip(*d)) if d else (np.zeros(0), np.zeros(0, int), np.zeros(0, int))
            est[row] = _measures(s, bits, ones[k], gt.sum(), len(frames))
            boot[row] = np.array([_measures(s, bits, c[k], (c * gt).sum(), c.sum()) for c in draws])
        lo_hi = lambda x: [float(v) for v in np.percentile(x, (2.5, 97.5))]
        table[cls] = {}
        for row in rows:
            t = dict(objects=int(gt.sum()))
            for i, q in enumerate(('ap50', 'ap', 'found', 'wrong')):
                t[q], (t[q + '_lo'], t[q + '_hi']) = float(est[row][i]), lo_hi(boot[row][:, i])
            for key, ref in (('d_hazy', HAZY), ('d_first', data['first'])):
                if ref and ref != row:
                    t[key], (t[key + '_lo'], t[key + '_hi']) = float(est[row][0] - est[ref][0]), lo_hi(boot[row][:, 0] - boot[ref][:, 0])
            q = [f['quality'][row] for f in frames if row in f.get('quality', {})]
            if q:
                t['psnr'], t['ssim'] = (float(v) for v in np.mean(q, 0))
            table[cls][row] = t
    return table


def show(data, table):
    frames = data['frames']
    print('%s: %d frames in %d groups' % (data['set'], len(frames), len({f['group'] for f in frames})))
    for cls, rows in table.items():
        print('\n%s: %d labelled\n%-34s AP50                  vs hazy input           vs %-20s AP      found    wrong   PSNR / SSIM'
              % (cls, next(iter(rows.values()))['objects'], '', (data['first'] or '-')[:20]))
        for row, t in rows.items():
            d = lambda k: '%+.3f [%+.3f, %+.3f]' % (t[k], t[k + '_lo'], t[k + '_hi']) if k in t else ''
            print('%-34s %.3f [%.3f, %.3f]  %-23s %-23s %.3f   %5.1f %%  %5.2f   %s' % (
                row[:34], t['ap50'], t['ap50_lo'], t['ap50_hi'], d('d_hazy'), d('d_first'), t['ap'], 100 * t['found'], t['wrong'],
                '%.2f / %.3f' % (t['psnr'], t['ssim']) if 'psnr' in t else ''))


def _tile(im, label, marks):
    """One picture of the sheet: detections with a score of at least SURE (green: a labelled object, red: not) and
    the labelled objects that were missed (yellow)."""
    im, k = im.copy(), max(2, round(im.shape[1] / TILE[0]))
    for box, colour in marks:
        cv2.rectangle(im, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), colour, k)
    h = min(TILE[1], round(TILE[0] * im.shape[0] / im.shape[1]))
    out = np.zeros((STRIP + TILE[1], TILE[0], 3), np.uint8)
    out[STRIP:STRIP + h] = cv2.resize(im, (TILE[0], round(TILE[0] * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)[:h]
    cv2.putText(out, label[:44], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def run(a):
    torch.backends.cudnn.benchmark = False                      # frames of many sizes (RDDTS): a search for each size fills the GPU memory
    frames = SETS[a.set](a)
    frames = frames[::-(-len(frames) // a.limit)] if a.limit else frames
    models = []                                                 # (label, fn(I, T) -> float output)
    for arg in a.runs:
        label, folder = arg.split('=', 1)
        _, m, fn = model(folder)
        models.append((label + ('' if uses_ir(m['spec']) or a.set in NO_THERMAL else ' (no thermal input)'), fn))
    if a.set not in NO_THERMAL and models:
        from . import classic
        for n in a.classic:
            f = classic.load(n)
            def fused(I, T, f=f, base=models[0][1]):
                o = f(np.ascontiguousarray(u8(base(I, T))[..., ::-1]), u8(T.expand(-1, 3, -1, -1)))
                return torch.from_numpy(np.ascontiguousarray(o[..., ::-1])).permute(2, 0, 1)[None].float().div(255).to(DEV)
            models.append(('%s + %s' % (models[0][0], n), fused))
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    det = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, min_size=1080, max_size=1920,
                                     box_score_thresh=.05, box_detections_per_img=300).to(DEV).eval()
    classes = [c for c in COCO if c in CLASSES[a.set]]
    shown = set(np.linspace(0, len(frames) - 1, a.sheet_frames).round().astype(int)) if a.sheet else set()
    recs, sheet = [], []
    t = lambda z: torch.from_numpy(np.ascontiguousarray(z)).to(DEV)
    for k, fr in enumerate(frames):
        hazy, ir, clear, gt = fr['load']()
        if min((hazy if clear is None else clear).shape[:2]) < 256:              # smaller than one tile of the models
            continue
        if clear is None:                                       # real haze: no fog-free frame, a thermal frame on stf only
            I = t(hazy).permute(2, 0, 1)[None].float().div(255)
            T, pics = torch.full_like(I[:, :1], .5), {HAZY: hazy}
            if ir is not None:
                T = t(ir)[None, None].float().div(255)
                pics[THERMAL] = u8(T.expand(-1, 3, -1, -1))
        else:
            fi, ft, fj = D.fog(clear, ir, np.random.default_rng([a.seed, k]))
            I, T, clear = t(fi).permute(2, 0, 1)[None], t(ft)[None, None], u8(t(fj).permute(2, 0, 1)[None])
            pics = {HAZY: u8(I), CLEAR: clear, THERMAL: u8(T.expand(-1, 3, -1, -1))}
        rec = dict(name=fr['name'], group=fr['group'], gt={c: len(gt[c]) for c in classes}, dets={}, quality={})
        tiles = []
        with torch.no_grad():
            for label, fn in models:
                pics[label] = u8(fn(I, T))
            for row, im in pics.items():
                d = det([t(im).permute(2, 0, 1).float().div(255)])[0]
                boxes, labels, scores = d['boxes'].cpu().numpy(), d['labels'].cpu().numpy(), d['scores'].cpu().numpy()
                rec['dets'][row], marks = {}, []
                for c in classes:
                    keep = np.isin(labels, COCO[c])
                    if gt.get('ignore'):
                        keep[keep] = not_ignored(boxes[keep], gt[c], gt['ignore'])
                    rec['dets'][row][c] = match(boxes[keep], scores[keep], gt[c])
                    if k in shown:
                        order = np.argsort(-scores[keep])
                        sure = [(boxes[keep][i], bits & 1) for i, (s, bits) in zip(order, rec['dets'][row][c]) if s >= SURE]
                        marks += [(g, (255, 220, 0)) for g in gt[c] if not any(h and iou(b, g) >= .5 for b, h in sure)]
                        marks += [(b, (0, 230, 0) if h else (255, 40, 40)) for b, h in sure]
                if clear is not None and row not in (CLEAR, THERMAL):
                    rec['quality'][row] = [psnr(im, clear), ssim(im, clear)]
                if k in shown:
                    tiles.append(_tile(im, row, marks))
        recs.append(rec)
        if tiles:
            sheet.append(np.hstack(tiles))
        if (k + 1) % 50 == 0:
            print('%d / %d frames' % (k + 1, len(frames)), flush=True)
    data = dict(set=a.set, classes=classes, rows=list(recs[0]['dets']), first=models[0][0] if models else None,
                detector='fasterrcnn_resnet50_fpn_v2 COCO_V1', fog='v1' if a.set in SYNTHETIC else None, seed=a.seed, frames=recs)
    if a.set == 'stf':
        data['weather'] = a.weather
    data['table'] = summary(data)
    show(data, data['table'])
    if a.out:
        Path(a.out).write_text(json.dumps(data))
    if a.sheet and sheet:
        Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.sheet, cv2.cvtColor(np.vstack(sheet), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print('\n%s: a row per frame, columns %s' % (a.sheet, ', '.join(data['rows'])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='*', help='label=folder, a run folder holds metrics.json and best.pt; the first one is the reference')
    ap.add_argument('--set', choices=sorted(SETS), default='llvip')
    ap.add_argument('--data', default='data')
    ap.add_argument('--split', action='append', help='m3fd: the training folders of a stage as in irval.py (default: SYN+rw2ah_train)')
    ap.add_argument('--weather', nargs='+', default=['dense_fog_day', 'dense_fog_night', 'light_fog_day', 'light_fog_night'],
                    help='stf: the split lists of the dataset to take frames from')
    ap.add_argument('--classic', nargs='*', default=[], help='traditional fusion on the first run: laplacian_pyramid')
    ap.add_argument('--limit', type=int, default=300, help='about this many frames, evenly spread; 0 = all')
    ap.add_argument('--seed', type=int, default=7, help='of the synthetic fog')
    ap.add_argument('--out', help='write the detections of every frame and the table to this json file')
    ap.add_argument('--sheet', help='write a sheet with the detections drawn in (green: a labelled object, red: not, yellow: missed)')
    ap.add_argument('--sheet-frames', type=int, default=8)
    ap.add_argument('--summary', help='print the table of a json file written with --out')
    a = ap.parse_args()
    a.split = a.split or ['SYN+rw2ah_train']
    if a.summary:
        data = json.loads(Path(a.summary).read_text())
        return show(data, summary(data))
    run(a)


if __name__ == '__main__':
    main()
