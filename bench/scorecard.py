"""One scorecard for models that dehaze and fuse: every model through the same conditions on the same stills.

    python -m bench.scorecard "plain dehazer=out/bench/real_v1w/A_fusion/naf_dual" \\
        "edge loss=out/bench/fuse_gmaxc30/A_fusion/naf_dual" "target loss=out/bench/fuse_target/A_fusion/naf_dual" \\
        --classic laplacian_pyramid --test data/batch_9 --test-list bench/splits/batch_9_subset.txt \\
        --out out/bench/scorecard.json --worst out/look/worst.jpg
    python -m bench.scorecard --summary out/bench/scorecard.json      # the tables again, no GPU

A fused picture has no ground truth, so no single number ranks these models. The fog-free frame is the target of the
dehazing but lacks what only the thermal frame shows, and a model that shows more of it scores lower against that
frame. Each model is therefore run five times on every still, and each question gets the measure that can answer it:

    condition                    question                                           measures
    hazy + thermal               what does it show?                                 ef, shown, found (edges.py)
    hazy + flat thermal          is it still a dehazer?                             psnr_flat, ssim_flat
    the two above, compared      what does the thermal frame change, and where?     cost, change, colour, on_th, fill
    hazy + thermal moved --shift does a misregistered thermal frame hurt?           d_ep (edge precision lost)
    fog-free + thermal / flat    is a frame without haze left alone?                clear_psnr, clear_change, gate

    cost          PSNR with the thermal frame less PSNR with a flat one, against the fog-free frame: the price of what was
                  added, not an error
    change        mean |luminance with thermal - luminance with flat thermal|, in % of the range
    colour        the same for the colour (the frame less its luminance): what the thermal frame does to the colours
    on_th         share of the change that lies on thermal structure (within 4 px of a thermal edge above the noise
                  floor); th_area is the share of the frame that is such structure, so on_th / th_area says how targeted
                  the change is
    fill          change inside the objects of the thermal frame (engine.target_mask, 2 px in from their border) over
                  the change in the 4 px band on their border: above 1 = filled shapes, below 1 = outlines
    clear_change  `change` with the fog-free frame as input; gate = 1 - clear_change / change: 1 = the thermal frame is
                  only used under haze, 0 = it is used the same with and without haze
    d_ep          edge precision (edges.py: how much of what is shown is structure) with the thermal frame moved by
                  --shift px less that with it in place: double contours lower it

A run without a thermal input gets the columns that do not need one. `--classic` adds a traditional fusion method on
the first run's output as a row (its "flat thermal" picture is that output, unfused).

Every number comes with a 95 % interval from resampling whole scenes (environment + weather: stills of one scene share
their content) and the difference to the first run with the same resamples, so two models are only called different
when the interval of their difference leaves out zero. `--worst` writes a sheet for looking at: for every model the
two 256 px regions (from different scenes) where it is furthest from the fog-free frame compared with the first run,
so the cost is seen as what it is: a figure drawn in from the thermal frame, or an artefact.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from . import edges as E
from .engine import DEV, _luma, model, psnr, ssim, target_mask, u8
from .models import uses_ir

FRAME = ('psnr', 'ssim', 'ef', 'ep', 'psnr_flat', 'ssim_flat', 'cost', 'change', 'colour', 'on_th', 'th_area', 'clear_psnr', 'clear_change', 'd_ep', 'd_ef')
RATIO = ('fill', 'gate', 'shown', 'shown_hidden', 'found', 'shown_shift')     # ratios of two sums over frames or objects


def scene(name):
    """'field_snow/0329_winter-dusk_1.png' -> 'field_snow/winter-dusk': the unit that is resampled."""
    folder, f = name.split('/')[-2:]
    return folder + '/' + f.split('_')[1] if f.count('_') >= 2 else folder


def _pool(x, k, grow=True):
    return F.max_pool2d(x, k, 1, k // 2) if grow else -F.max_pool2d(-x, k, 1, k // 2)


def change(a, b, T, th):
    """What differs between two outputs of one model (float 1x3xHxW, with and without the thermal frame T); th is the
    mask of the thermal structure."""
    d = a - b
    dy = _luma(d)
    ady = dy.abs()
    s = dict(change=100 * ady.mean().item(), colour=100 * (d - dy).abs().mean().item())
    s['on_th'], s['th_area'] = (ady * th).sum().item() / max(ady.sum().item(), 1e-9), th.mean().item()
    m = (target_mask(T)[0] > .5).float()
    inner, band = _pool(m, 5, False), _pool(m, 5) - _pool(m, 5, False)
    s['fill_n'], s['fill_d'] = ((ady * inner).sum().item() / inner.sum().item(), (ady * band).sum().item() / band.sum().item()) if inner.sum() >= 20 else (0., 0.)
    return s


def shown(objs, sel=lambda o: True):
    """(objects that stand out in the output, objects that stand out in a reference), as edges.py counts `shown`."""
    ok = [o for o in objs if sel(o) and max(o['cnr_target'], o['cnr_thermal']) >= 1]
    return sum(o['cnr'] >= .5 * max(o['cnr_target'], o['cnr_thermal']) for o in ok), len(ok)


def run(a):
    items = [it for r in a.test for it in D.discover(r)]
    if a.test_list:
        want = set(Path(a.test_list).read_text().split())
        items = [i for i in items if i['hazy'].parent.parent.name + '/' + i['name'] in want]
    items = items[::a.limit] if a.limit else items
    models = []                                                 # (label, fn(I, T) -> float output, uses the thermal frame)
    for arg in a.runs:
        label, folder = arg.split('=', 1)
        _, m, fn = model(folder)
        models.append((label, fn, uses_ir(m['spec'])))
    base = models[0][1]
    for n in a.classic:
        from . import classic
        f = classic.load(n)
        def fused(I, T, f=f):
            if T.std() == 0:                                    # no thermal structure: the dehazer's output, unfused
                return base(I, T)
            o = f(np.ascontiguousarray(u8(base(I, T))[..., ::-1]), u8(T.expand(-1, 3, -1, -1)))
            return torch.from_numpy(np.ascontiguousarray(o[..., ::-1])).permute(2, 0, 1)[None].float().div(255).to(DEV)
        models.append(('%s + %s' % (models[0][0], n), fused, True))
    det = None
    if a.detector:
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
        det = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, min_size=1024, max_size=1280, box_score_thresh=.5).to(DEV).eval()
    per, worst = [], {label: [] for label, _, _ in models[1:]}
    for k, it in enumerate(items):
        hazy, ir, clear = D.load(it)
        t = lambda z: torch.from_numpy(z).permute(2, 0, 1)[None].float().div(255).to(DEV)
        I, J, T = t(hazy), t(clear), torch.from_numpy(ir)[None, None].float().div(255).to(DEV)
        flat = torch.full_like(T, T.mean().item())
        objs = E.objects(it) if it.get('ann') else []
        lum = {k_: E.luma(z, a.down, 0) for k_, z in (('cnr_target', clear), ('cnr_thermal', ir), ('cnr_hazy', hazy))}
        ref = E.reference(hazy, clear, ir, a.down)
        th = _pool(F.interpolate(ref['th'].float(), size=T.shape[-2:], mode='nearest'), 9)     # within 4 px of a thermal edge
        rec = dict(name=it['hazy'].parent.parent.name + '/' + it['name'], scores={})
        err0 = None
        for label, fn, thermal in models:
            with torch.no_grad():
                o = fn(I, T)
                m = E.maps(u8(o), ref)
                s = dict(psnr=psnr(u8(o), clear), ssim=ssim(u8(o), clear), **{q: v for q, v in E.frame_scores(m).items() if q in ('ef', 'ep')})
                ob = E.object_scores(m, dict(lum, cnr=E.luma(u8(o), a.down, 0)), objs, a.down)
                s['shown_n'], s['shown_d'] = shown(ob)
                s['shown_hidden_n'], s['shown_hidden_d'] = shown(ob, lambda q: q['tv'] < .1)
                if det is not None and objs:
                    people = det([o[0].float()])[0]
                    people = people['boxes'][people['labels'] == 1].cpu().numpy()
                    fig = [any(E.iou(b, p) >= .3 for p in people) for kind, b, tv, tt in objs if kind == 'figure']
                    s['found_n'], s['found_d'] = sum(fig), len(fig)
                oc = fn(J, T)
                s['clear_psnr'] = psnr(u8(oc), clear)
                if thermal:
                    of = fn(I, flat)
                    s['psnr_flat'], s['ssim_flat'] = psnr(u8(of), clear), ssim(u8(of), clear)
                    s['cost'] = s['psnr'] - s['psnr_flat']
                    s.update(change(o, of, T, th))
                    s['clear_change'] = change(oc, fn(J, flat), T, th)['change']
                    s['gate_n'], s['gate_d'] = s['change'] - s['clear_change'], s['change']
                    os_ = u8(fn(I, torch.roll(T, (a.shift, a.shift), (-2, -1))))
                    ms = E.maps(os_, ref)
                    fs = E.frame_scores(ms)
                    s['d_ep'], s['d_ef'] = fs['ep'] - s['ep'], fs['ef'] - s['ef']
                    s['shown_shift_n'], s['shown_shift_d'] = shown(E.object_scores(ms, dict(lum, cnr=E.luma(os_, a.down, 0)), objs, a.down))
                err = F.avg_pool2d((o - J).abs().mean(1, keepdim=True), 128, 64)[0, 0]      # error against the fog-free frame in 128 px blocks
                if err0 is None:
                    err0, o0 = err, o
                elif a.worst:
                    d = (err - err0)
                    i = int(d.argmax())
                    y, x = i // d.shape[1] * 64, i % d.shape[1] * 64
                    y, x = int(np.clip(y - 64, 0, o.shape[2] - 256)), int(np.clip(x - 64, 0, o.shape[3] - 256))
                    cut = lambda z: u8(z)[y:y + 256, x:x + 256].copy()
                    worst[label].append((d.max().item(), scene(rec['name']), rec['name'], [cut(I), cut(T.expand(-1, 3, -1, -1)), cut(o0), cut(o), cut(J)]))
                    worst[label] = sorted(worst[label], key=lambda w: -w[0])[:12]
            rec['scores'][label] = s
        per.append(rec)
        if (k + 1) % 20 == 0:
            print('  %d / %d stills' % (k + 1, len(items)), flush=True)
    Path(a.out).write_text(json.dumps(dict(shift=a.shift, models=[m[0] for m in models], per_image=per)))
    if a.worst:
        rows = []
        for label, cands in worst.items():
            seen = []
            for gap, sc, name, ims in cands:                    # the two worst regions, from different scenes
                if sc in seen or len(seen) == 2:
                    continue
                seen.append(sc)
                tiles = []
                for cap, im in zip(('hazy input', 'thermal frame', models[0][0], label, 'fog-free render'), ims):
                    p = cv2.copyMakeBorder(np.ascontiguousarray(im[..., ::-1]), 26, 0, 0, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                    cv2.putText(p, cap[:30], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
                    tiles.append(p)
                rows.append(np.hstack(tiles))
                print('worst of %-34s %s  (error + %.3f)' % (label, name, gap))
        Path(a.worst).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.worst, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return a.out


def summary(path, n=2000, seed=0, quiet=False):
    """{model: {measure: (value, low, high, difference to the first model, low, high)}}: means over the stills (ratios of
    sums for RATIO), 95 % intervals from resampling whole scenes; the difference uses the same resamples."""
    d = json.loads(Path(path).read_text())
    per, models = d['per_image'], d['models']
    scenes = sorted({scene(p['name']) for p in per})
    g = np.array([scenes.index(scene(p['name'])) for p in per])
    pick = np.random.default_rng(seed).integers(len(scenes), size=(n, len(scenes)))
    w = np.stack([np.bincount(p, minlength=len(scenes)) for p in pick]).astype(float)       # times each scene is drawn
    def sums(model, key):                                       # per scene: (sum, count) of a per-still value
        v = np.array([p['scores'][model].get(key, np.nan) for p in per], dtype=float)
        ok = ~np.isnan(v)
        return np.bincount(g[ok], v[ok], len(scenes)), np.bincount(g[ok], minlength=len(scenes)).astype(float)
    def stat(model, key):                                       # (value, the n resampled values)
        if key in RATIO:
            (a, _), (b, _) = sums(model, key + '_n'), sums(model, key + '_d')
        else:
            a, b = sums(model, key)
        if b.sum() == 0:
            return None
        return a.sum() / b.sum(), (w @ a) / np.maximum(w @ b, 1e-12)
    out = {}
    for m in models:
        out[m] = {}
        for key in FRAME + RATIO:
            s, s0 = stat(m, key), stat(models[0], key)
            if s is None:
                continue
            lo, hi = np.percentile(s[1], [2.5, 97.5])
            row = [float(s[0]), float(lo), float(hi)]
            if s0 is not None and m != models[0]:
                dl, dh = np.percentile(s[1] - s0[1], [2.5, 97.5])
                row += [float(s[0] - s0[0]), float(dl), float(dh)]
            out[m][key] = row
    if not quiet:
        print('%d stills, %d scenes; thermal frame moved by %d px for d_ep. Value [95 %% interval]; * = differs from the first row\n' % (len(per), len(scenes), d['shift']))
        for keys in (('psnr_flat', 'psnr', 'cost', 'ef', 'shown', 'shown_hidden', 'found'), ('change', 'colour', 'on_th', 'fill', 'clear_change', 'gate', 'clear_psnr', 'd_ep', 'shown_shift')):
            print('%-36s' % '' + ''.join('%22s' % k for k in keys))
            for m in models:
                line = '%-36s' % m[:36]
                for k in keys:
                    r = out[m].get(k)
                    pct = 100 if k in ('shown', 'shown_hidden', 'found', 'on_th', 'gate', 'shown_shift') else 1
                    line += '%22s' % ('' if r is None else '%.2f [%.2f, %.2f]%s' % (pct * r[0], pct * r[1], pct * r[2], '*' if len(r) > 3 and (r[4] > 0 or r[5] < 0) else ' '))
                print(line)
            print()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='*', help='<label>=<run folder holding metrics.json and best.pt>; the first is the reference')
    ap.add_argument('--test', nargs='+', default=[])
    ap.add_argument('--test-list')
    ap.add_argument('--classic', nargs='*', default=[], help="the traditional fusion of classic.py (laplacian_pyramid), on the first run's output")
    ap.add_argument('--shift', type=int, default=8, help='px the thermal frame is moved by, in x and y, for the misregistration test')
    ap.add_argument('--down', type=int, default=2, help='visible pixels per thermal pixel')
    ap.add_argument('--detector', action='store_true', help='also run a COCO person detector on every output (found)')
    ap.add_argument('--limit', type=int, default=0, help='only every n-th still, for a quick look')
    ap.add_argument('--out', help='the per-still values, a .json')
    ap.add_argument('--worst', help='a sheet (.jpg) of the regions where each model is furthest from the fog-free frame')
    ap.add_argument('--summary', help='print the tables of a .json written before')
    a = ap.parse_args()
    summary(a.summary or run(a))


if __name__ == '__main__':
    main()
