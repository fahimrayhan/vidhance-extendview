"""Edge scores for the renders: is the structure of the scene shown, wherever it comes from?

    python -m bench.edges out/bench/real_v1w/A_fusion/naf_none [more runs] \\
        --test data/batch_9 --test-list bench/splits/batch_9_subset.txt --classic laplacian_pyramid

PSNR and SSIM ask for the brightness and colour of the fog-free frame. A figure that the fog hid and that the output
shows from the thermal frame (as a bright or dark blob with the right outline) gains little or loses there. The
scores here compare edges only (Sobel gradients of the luminance: strength g and orientation), are blind to the sign
of an edge, and take the thermal frame as a second reference. They are computed at the resolution of the thermal
camera (`--down`, 2 for batch_9) after a Gaussian of `--sigma` px, so the thermal frame is not judged on enlarged
pixels; fine pixel noise is below that scale and stays with PSNR and SSIM.

The reference at a pixel is the stronger of two edges: that of the fog-free frame and that of the thermal frame
(less its noise floor, `--floor`: sensor noise of 4/255 gives gradients up to 0.005, and no output should have to
show it). With a = cos^2 of the angle between the output's edge and the reference edge:

    er         edge recall     sum a min(g_out, g_ref) / sum g_ref    how much of the structure is shown
    ep         edge precision  sum a min(g_out, g_ref) / sum g_out    how much of what is shown is structure
    ef         2 er ep / (er + ep), the headline. The fog-free frame itself is not 1: it lacks what only the thermal
               frame shows. Blur and low contrast lower er; noise, halos, over-sharpening and invented texture
               lower ep
    er_vis     er over the pixels where the fog-free frame has the stronger edge (er_th: where the thermal has)
    er_lost    er over the edges that the fog removed (edge strength in the hazy input below a tenth of that in the
               fog-free frame). An output made from the hazy frame alone has nothing to restore these from
    er_lost_th er_lost over those of them that the thermal frame shows: what a thermal input can add

For comparison with the fusion literature, the edge preservation of Xydeas & Petrovic (2000):

    q_vis      Q^AF against the fog-free frame (strength ratio and orientation difference, each through a sigmoid,
               weighted by the reference edge strength)
    qabf       Q^AB/F with A = fog-free frame, B = thermal frame. It sums the two references, so no output can
               reach 1, and the thermal frame alone scores above the fog-free frame; it is listed, not used

Objects (figures and abstract shapes of annotations.json, at least 8 px in the visible frame, in the frame and not
hidden), also for dense fog (visible transmission below 0.3) and for hidden ones (below 0.1):

    obj_er     er inside the object's box enlarged by half its size
    shown      share of the objects that stand out at least half as much as in the better of the two references
               (fog-free frame, thermal frame), of those that stand out there at all. Standing out is the CNR:
               |mean inside the box - mean of the ring around it| / spread of the ring, at least 1
    cnr2       share of all objects with a CNR of at least 2

`--classic laplacian_pyramid` adds the traditional fusion of classic.py (hazy + thermal, the first run's output + thermal,
fog-free + thermal as the ceiling), `--detector` adds a person detector (torchvision's Faster R-CNN R50-FPN v2 trained on COCO, score >= 0.5, overlap with
the box IoU >= 0.3). Writes <out>.json with the table and every per-image value.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import classic
from . import data as D
from .engine import CL, DEV, predict, psnr, ssim, u8
from .models import build, uses_ir


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


_Y = (.299, .587, .114)
TAU = .01                                                       # an edge: a step of about 2 % of the range


def luma(x, down=2, sigma=1.):
    """uint8 HxWx3 (RGB) or HxW -> 1x1xhxw double luminance in [0, 1], reduced by `down`, blurred with `sigma`."""
    x = torch.from_numpy(np.ascontiguousarray(x)).to(DEV).double() / 255
    x = x[None, None] if x.ndim == 2 else (x * torch.tensor(_Y, device=DEV, dtype=torch.float64)).sum(-1)[None, None]
    if down > 1:
        x = F.avg_pool2d(x, down)
    if sigma > 0:
        r = max(1, int(3 * sigma))
        k = torch.exp(-torch.arange(-r, r + 1, device=DEV, dtype=torch.float64) ** 2 / (2 * sigma ** 2))
        k = k / k.sum()
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), k[None, None, None])
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), k[None, None, :, None])
    return x


def sobel(x):
    """(strength, orientation in (-pi/2, pi/2]) of the Sobel gradient; a unit ramp has strength 1."""
    k = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype) / 8
    x = F.pad(x, (1, 1, 1, 1), mode='replicate')
    sx, sy = F.conv2d(x, k[None, None]), F.conv2d(x, k.t()[None, None])
    return torch.sqrt(sx * sx + sy * sy), torch.where(sx == 0, torch.full_like(sx, np.pi / 2), torch.atan(sy / sx))


def q_map(ref, out):
    """Edge preservation of Xydeas & Petrovic per pixel, in [0, 1): ref and out are (strength, orientation)."""
    (ga, aa), (gf, af) = ref, out
    lo, hi = torch.minimum(ga, gf), torch.maximum(ga, gf)
    G = torch.where(hi > 0, lo / hi.clamp_min(1e-12), torch.ones_like(hi))
    d = (aa - af).abs()
    A = 1 - torch.minimum(d, np.pi - d) / (np.pi / 2)               # orientations are lines: 0 and pi are the same
    return (.9994 / (1 + torch.exp(-15 * (G - .5)))) * (.9879 / (1 + torch.exp(-22 * (A - .8))))


def _avg(q, w):
    s = w.sum()
    return float((q * w).sum() / s) if s > 0 else float('nan')


def reference(hazy, clear, th, down=2, sigma=1., floor=.005):
    """The edges of the three frames an output is compared with (uint8, RGB or grey, at the visible resolution)."""
    (gh, _), (gv, av), (gt, at) = (sobel(luma(z, down, sigma)) for z in (hazy, clear, th))
    gt0 = (gt - floor).clamp_min(0)                             # the thermal reference without its noise
    vis = gv >= gt0
    return dict(gr=torch.where(vis, gv, gt0), ar=torch.where(vis, av, at), vis=vis.double(), gv=gv, av=av, gt=gt, at=at,
                lost=((gv > TAU) & (gh < .1 * gv)).double(), th=(gt0 > TAU).double(), down=down, sigma=sigma)


def maps(out, ref):
    """Everything per pixel that the scores of one output need."""
    go, ao = sobel(luma(out, ref['down'], ref['sigma']))
    hit = torch.cos(ref['ar'] - ao) ** 2 * torch.minimum(go, ref['gr'])
    return dict(ref, hit=hit, go=go, qv=q_map((ref['gv'], ref['av']), (go, ao)), qt=q_map((ref['gt'], ref['at']), (go, ao)))


def frame_scores(m):
    hit, gr, go = m['hit'], m['gr'], m['go']
    part = lambda w: float((hit * w).sum() / (gr * w).sum()) if (gr * w).sum() > 0 else float('nan')
    er, ep = float(hit.sum() / gr.sum()), float(hit.sum() / go.sum().clamp_min(1e-12))
    return dict(ef=2 * er * ep / max(er + ep, 1e-12), er=er, ep=ep, er_vis=part(m['vis']), er_th=part(1 - m['vis']),
                er_lost=part(m['lost']), er_lost_th=part(m['lost'] * m['th']),
                q_vis=_avg(m['qv'], m['gv']), qabf=float((m['qv'] * m['gv'] + m['qt'] * m['gt']).sum() / (m['gv'] + m['gt']).sum()),
                lost_share=float((gr * m['lost']).sum() / gr.sum()), th_share=float((gr * (1 - m['vis'])).sum() / gr.sum()))


def objects(it, cache={}, names=False):
    """[(kind, box x0 y0 x1 y1 in the visible frame, visible transmission, thermal transmission)] that are scored;
    with names=True each also ends with the name of the object, the same in every frame of a clip. Reads the
    annotations of the stills ('snapshots', by file name) and of the clips ('frames', by frame number)."""
    if it['ann'] not in cache:
        j = json.loads(Path(it['ann']).read_text())
        cache[it['ann']] = j['snapshots'] if 'snapshots' in j else {'%04d' % f['frame']: f for f in j['frames']}
    snap, out = cache[it['ann']][Path(it['name']).stem], []
    for kind in ('figures', 'shapes'):
        for i, f in enumerate(snap.get(kind, [])):
            b = f.get('bbox_visible')
            if b and f.get('in_frame', 1) >= .9 and f.get('unoccluded', 1) >= .5 and min(b[2] - b[0], b[3] - b[1]) >= 8:
                o = (kind[:-1], b, f['visible_transmission'], f.get('thermal_transmission', 1.))
                out.append(o + (str(f.get(kind[:-1], '%s%d' % (kind, i))),) if names else o)
    return out


def _cnr(y, box, ring):
    (x0, y0, x1, y1), (X0, Y0, X1, Y1) = box, ring
    outer = y[Y0:Y1, X0:X1]
    mask = torch.ones_like(outer, dtype=torch.bool)
    mask[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    inner, around = y[y0:y1, x0:x1], outer[mask]
    if inner.numel() == 0 or around.numel() < 4:
        return float('nan')
    return float((inner.mean() - around.mean()).abs() / (around.std() + .01))


def object_scores(m, lum, objs, down=2):
    """Per object: kind, transmission in both bands, edge recall in the enlarged box, CNR in each frame of `lum`."""
    h, w = m['gr'].shape[-2:]
    rows = []
    for kind, b, tv, tt in objs:
        x0, y0, x1, y1 = (v / down for v in b)
        px, py = max(3, (x1 - x0) / 2), max(3, (y1 - y0) / 2)
        box = (int(round(x0)), int(round(y0)), max(int(round(x1)), int(round(x0)) + 1), max(int(round(y1)), int(round(y0)) + 1))
        ring = (max(0, int(x0 - px)), max(0, int(y0 - py)), min(w, int(x1 + px) + 1), min(h, int(y1 + py) + 1))
        sl = (..., slice(ring[1], ring[3]), slice(ring[0], ring[2]))
        q = float(m['hit'][sl].sum() / m['gr'][sl].sum().clamp_min(1e-12))
        rows.append(dict(kind=kind, tv=tv, tt=tt, q=q, **{k: _cnr(y[0, 0], box, ring) for k, y in lum.items()}))
    return rows


def thermal_boxes(th, min_px=12, max_share=.02):
    """Boxes (x0 y0 x1 y1) of what stands out in a thermal frame (uint8 grey): the connected parts of
    engine.target_mask, at least `min_px` pixels and at most `max_share` of the frame. For frames without labels."""
    from .engine import target_mask
    m = target_mask(torch.from_numpy(th).to(DEV).float()[None, None] / 255)[0][0, 0] > .5
    n, _, st, _ = cv2.connectedComponentsWithStats(m.byte().cpu().numpy(), connectivity=8)
    return [(x, y, x + w, y + h) for x, y, w, h, a in st[1:] if min_px <= a <= max_share * th.size]


def box_cnr(frame, boxes):
    """CNR of each box in a uint8 frame (RGB or grey): how far its inside differs from the ring around it."""
    y = luma(frame, 1, 0)[0, 0]
    h, w = y.shape
    out = []
    for x0, y0, x1, y1 in boxes:
        px, py = max(3, (x1 - x0) // 2), max(3, (y1 - y0) // 2)
        out.append(_cnr(y, (x0, y0, x1, y1), (max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='*', help='run folders holding metrics.json (+ best.pt)')
    ap.add_argument('--test', nargs='+', default=[])
    ap.add_argument('--test-list')
    ap.add_argument('--down', type=int, default=2, help='visible pixels per thermal pixel')
    ap.add_argument('--sigma', type=float, default=1.)
    ap.add_argument('--floor', type=float, default=.005, help='noise floor of the thermal edge strength')
    ap.add_argument('--flat', action='store_true', help='score thermal models with a flat thermal frame too')
    ap.add_argument('--classic', nargs='*', default=[], help='the traditional fusion of classic.py: laplacian_pyramid')
    ap.add_argument('--detector', action='store_true', help='also run a COCO person detector on every output')
    ap.add_argument('--limit', type=int, default=0, help='only every n-th frame, for a quick look')
    ap.add_argument('--out', help='write the table and the per-image values to this json file')
    a = ap.parse_args()
    items = [it for r in a.test for it in D.discover(r)]
    if a.test_list:
        want = set(Path(a.test_list).read_text().split())
        items = [i for i in items if i['hazy'].parent.parent.name + '/' + i['name'] in want]
    if a.limit:
        items = items[::a.limit]
    nets = []
    for run in map(Path, a.runs):
        m = json.loads((run / 'metrics.json').read_text())
        net = build(m['spec']).to(DEV).to(memory_format=CL).eval()
        if (run / 'best.pt').exists():
            net.load_state_dict(torch.load(run / 'best.pt', map_location=DEV))
        cfg = m['cfg'] if isinstance(m['cfg'], dict) else eval(m['cfg'])
        for mode in (('thermal', 'flat') if uses_ir(m['spec']) and a.flat else ('thermal',)):
            nets.append(('/'.join(run.parts[-3:]) + (' (flat thermal)' if mode == 'flat' else ''), net, mode, cfg['tile']))
    fusers = {n: classic.load(n) for n in (classic.NAMES if a.classic == ['all'] else a.classic)}
    det = None
    if a.detector:
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
        det = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, min_size=1024, max_size=1280,
                                         box_score_thresh=.5).to(DEV).eval()
    rows, per_image = {}, []
    for k, it in enumerate(items):
        hazy, ir, clear = D.load(it)
        th3 = np.repeat(ir[..., None], 3, 2)
        I = torch.from_numpy(hazy).permute(2, 0, 1)[None].float().div(255).to(DEV)
        T = torch.from_numpy(ir)[None, None].float().div(255).to(DEV)
        frames = {'hazy input': hazy, 'fog-free target': clear, 'thermal frame': th3}
        with torch.no_grad():
            for label, net, mode, tile in nets:
                frames[label] = u8(predict(net, I, T if mode == 'thermal' else torch.full_like(T, T.mean().item()), tile))
        fuse = lambda f, v: np.ascontiguousarray(f(np.ascontiguousarray(v[..., ::-1]), th3)[..., ::-1])
        for n, f in fusers.items():
            frames['hazy + ' + n] = fuse(f, hazy)
            if nets:
                frames[nets[0][0] + ' + ' + n] = fuse(f, frames[nets[0][0]])
            frames['fog-free + ' + n + ' (ceiling)'] = fuse(f, clear)
        objs = objects(it) if it.get('ann') else []
        lum = {k_: luma(z, a.down, 0) for k_, z in (('cnr_target', clear), ('cnr_thermal', ir), ('cnr_hazy', hazy))}
        ref = reference(hazy, clear, ir, a.down, a.sigma, a.floor)
        rec = dict(name=it['group'] + '/' + it['name'], scores={})
        for label, f in frames.items():
            m = maps(f, ref)
            s = dict(psnr=psnr(f, clear), ssim=ssim(f, clear), **frame_scores(m))
            o = object_scores(m, dict(lum, cnr=luma(f, a.down, 0)), objs, a.down)
            if det is not None and objs and not label.startswith('check'):
                with torch.no_grad():
                    d = det([torch.from_numpy(f).permute(2, 0, 1).float().div(255).to(DEV)])[0]
                people = d['boxes'][d['labels'] == 1].cpu().numpy()
                for (kind, b, tv, tt), row in zip(objs, o):
                    if kind == 'figure':
                        row['found'] = bool(any(iou(b, p) >= .3 for p in people))
            rows.setdefault(label, dict(frames=[], objects=[]))
            rows[label]['frames'].append(s)
            rows[label]['objects'] += o
            rec['scores'][label] = dict(s, objects=o)
        per_image.append(rec)
        if (k + 1) % 50 == 0:
            print('  %d / %d frames' % (k + 1, len(items)), flush=True)
    cols = ['psnr', 'ssim', 'ef', 'er', 'ep', 'er_vis', 'er_th', 'er_lost', 'er_lost_th', 'q_vis', 'qabf']
    first = rows['hazy input']
    n_obj = len(first['objects'])
    tv = np.array([o['tv'] for o in first['objects']])
    share = lambda k: 100 * np.nanmean([s_[k] for s_ in first['frames']])
    print('\n%d frames, %d objects (%d in dense fog, %d hidden: visible transmission < 0.3, < 0.1)' % (len(items), n_obj, (tv < .3).sum(), (tv < .1).sum()))
    print('of the reference edge strength, %.0f %% is where the thermal edge is the stronger one, %.0f %% is at edges lost in the fog\n' % (share('th_share'), share('lost_share')))
    print('%-58s' % '' + ''.join('%8s' % c.replace('er_lost_th', 'lost_th') for c in cols) + '  obj_er  dense hidden   shown  dense hidden   cnr2' + ('   found  dense' if det else ''))
    table = {}
    for label, rw in rows.items():
        t = {c: float(np.nanmean([s_[c] for s_ in rw['frames']])) for c in cols}
        o = rw['objects']
        if o:
            q, c, ref = (np.array([x[k] for x in o]) for k in ('q', 'cnr', 'cnr_target'))
            ref = np.maximum(ref, np.array([x['cnr_thermal'] for x in o]))
            ok, shown = ref >= 1, c >= .5 * ref
            for tag, sel in (('', tv < 2), ('_dense', tv < .3), ('_hidden', tv < .1)):
                t['obj_er' + tag] = float(np.nanmean(q[sel])) if sel.any() else float('nan')
                t['shown' + tag] = float(shown[sel & ok].mean()) if (sel & ok).any() else float('nan')
                t['cnr2' + tag] = float((c[sel] >= 2).mean()) if sel.any() else float('nan')
            if det:
                fi = np.array([x.get('found', np.nan) for x in o], dtype=float)
                t['found'], t['found_dense'] = float(np.nanmean(fi)), float(np.nanmean(fi[tv < .3]))
        table[label] = t
        line = '%-58s' % label[-58:] + '%8.2f' % t['psnr'] + ''.join('%8.3f' % t[c] for c in cols[1:])
        if o:
            line += ' ' + ''.join('%7.3f' % t['obj_er' + g] for g in ('', '_dense', '_hidden')) + ' ' + ''.join('%6.0f%%' % (100 * t['shown' + g]) for g in ('', '_dense', '_hidden')) + '%6.0f%%' % (100 * t['cnr2'])
            if det:
                line += '  %5.1f%% %5.1f%%' % (100 * t['found'], 100 * t['found_dense'])
        print(line)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(frames=len(items), objects=n_obj, table=table, per_image=per_image)))


if __name__ == '__main__':
    main()
