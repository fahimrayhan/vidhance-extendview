"""Writes a trained model as an ONNX file and runs data through it to check it against the PyTorch model.

    R=out/bench/fuse_target_sparse/A_fusion/naf_dual
    python -m bench.export_onnx $R --out out/onnx/fusion_1280x1024.onnx                  # the whole frame, as tested
    python -m bench.export_onnx $R --out out/onnx/fusion_tile.onnx --tiles               # the network alone, any size
    python -m bench.export_onnx $R --out out/onnx/fusion_1280x1024.onnx --check data/batch_9 \\
        --test-list bench/splits/batch_9_subset.txt --limit 24 --sheet out/look/onnx_check.jpg
    python -m bench.export_onnx $R --out out/onnx/fusion_tile.onnx --tiles --limit 0 \\
        --rgb data/public/awmm/Real/Alignment/vi --ir data/public/awmm/Real/Alignment/ir     # real frames of any size

Two inputs, one output, all float32 in [0, 1], channels first:

    hazy      1 x 3 x H x W    the visible frame, RGB
    thermal   1 x 1 x H x W    the thermal frame on the grid of the visible frame (registered and resized), white = warm
    fused     1 x 3 x H x W    the output, RGB

The NAF U-Net weighs its channels by their mean over the picture it is given, so its output depends on the size of
that picture. It was trained on 256 px crops and every score of the reports comes from running it in 256 px tiles that
overlap by 64 px and are blended (engine.predict). The default export holds exactly that for one frame size (--size,
default 1280 1024): the tiles are cut, run and blended inside the graph, so the file takes a frame and returns a
frame. --batch sets how many tiles the graph runs at a time (default 7, one row of a 1280 px frame; all 35 at once
need several GB of memory). --tiles exports the network alone, with free batch, height and width (multiples of 8),
for a caller that does the tiling itself: tiled() below is that tiling in numpy, for a frame of any size.

The small networks (models.Fast) have no such layer and were tested on the whole frame: their default export is the
network on the frame in one pass, and --tiles gives it with free height and width (multiples of 16). A run given as
folder@0.5 is exported on the frame at half size, with both resizes inside the graph (folder@0.5d: with the detail of
the frame added back).

--check (or --rgb and --ir) runs frames through the ONNX file with onnxruntime and through the PyTorch model in the
same tiles, and prints how far the two are apart, the PSNR of both against the fog-free frame where one exists, and
the time per frame. On a GPU it also compares with the PyTorch model in half precision, which is how the tests of
the reports ran it. --check reads stills (visible_fog/ ...), clips (batch_10) or fog-free pairs (rgb/ + ir/, fog
put on as in training); --rgb and --ir read real frames matched by file name, the thermal frame resized to the
visible one. --sheet writes hazy | thermal | PyTorch | ONNX for a few frames.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from .engine import DEV, at, predict, psnr, u8
from .models import build


class Frame(nn.Module):
    """The network over a frame of h x w px as engine.predict runs it: tiles of `tile` px, `overlap` px shared, blended."""

    def __init__(self, net, h, w, tile=256, overlap=64, batch=7):
        super().__init__()
        self.net, self.h, self.w, self.sh, self.sw, self.batch = net, h, w, min(tile, h), min(tile, w), batch

        def ramp(s):
            r, o = torch.ones(s), min(overlap, s // 2)
            e = torch.linspace(0, 1, o + 2)[1:-1]
            r[:o], r[s - o:] = e, e.flip(0)
            return r
        pos = lambda n, s: sorted({*range(0, n - s + 1, max(s - overlap, 1)), n - s})
        self.at = [(y, x) for y in pos(h, self.sh) for x in pos(w, self.sw)]
        win = ramp(self.sh)[:, None] * ramp(self.sw)[None]
        total = torch.zeros(h, w)
        for y, x in self.at:
            total[y:y + self.sh, x:x + self.sw] += win
        self.register_buffer('win', win[None, None])
        self.register_buffer('share', (1 / total)[None, None])

    def forward(self, hazy, thermal):
        out = 0
        for k in range(0, len(self.at), self.batch or len(self.at)):
            at = self.at[k:k + (self.batch or len(self.at))]
            cut = lambda z: torch.cat([z[..., y:y + self.sh, x:x + self.sw] for y, x in at])
            o = self.net(cut(hazy), cut(thermal)) * self.win
            for j, (y, x) in enumerate(at):
                out = out + F.pad(o[j:j + 1], (x, self.w - x - self.sw, y, self.h - y - self.sh))
        return (out * self.share).clamp(0, 1)


class Scaled(nn.Module):
    """A model on the frame of h x w px reduced to `scale` of its size, the output enlarged again; with `detail` the fine
    detail of the frame is added back (engine.predict(scale=, detail=))."""

    def __init__(self, inner, h, w, scale, detail=False):
        super().__init__()
        self.inner, self.size, self.small, self.detail = inner, (h, w), (round(h * scale), round(w * scale)), detail

    def forward(self, hazy, thermal):
        big = lambda z: F.interpolate(z, self.size, mode='bilinear', align_corners=False)
        i = F.interpolate(hazy, self.small, mode='area')
        o = big(self.inner(i, F.interpolate(thermal, self.small, mode='area')))
        return (o + hazy - big(i) if self.detail else o).clamp(0, 1)


class Clamp(nn.Module):
    """A network that is scored on whole frames, with its output held in 0 to 1 as engine.predict does."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, ir):
        return self.net(x, ir).clamp(0, 1)


def load(run):
    m = json.loads((Path(run) / 'metrics.json').read_text())
    net = build(m['spec'])
    net.load_state_dict(torch.load(Path(run) / 'best.pt', map_location='cpu'))
    return net.eval(), m


def whole(net, h, w, tile, scale=1., detail=False, batch=7):
    """The module that takes a frame of h x w px and returns a frame, as the run is scored: reduced to `scale` first
    (Scaled), in tiles where the run is scored in tiles (Frame), else the network as it is."""
    sh, sw = round(h * scale), round(w * scale)
    inner = Frame(net, sh, sw, tile, batch=batch) if tile and max(sh, sw) > tile else Clamp(net)
    return inner if scale == 1 else Scaled(inner, h, w, scale, detail)


def plain(path):
    """Takes the notes of the exporter out of the file: they hold the source lines and folders of the machine that exported."""
    import onnx
    m = onnx.load(str(path))
    graphs = [m.graph] + [f for f in m.functions]
    for g in graphs:
        del g.metadata_props[:]
        for n in (g.node if hasattr(g, 'node') else ()):
            del n.metadata_props[:]
            n.doc_string = ''
    del m.metadata_props[:]
    onnx.save(m, str(path))


def export(run, out, size=(1280, 1024), tiles=False, batch=7, opset=18):
    from torch.export import Dim
    folder, scale, detail = at(run)
    net, m = load(folder)
    w, h = size
    tile = m['cfg']['tile']
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    if tiles:                                                   # sizes in steps of 8 (16 for models.Fast): what the network halves
        k = 16 if m['spec']['arch'] == 'fast' else 8
        free = {0: Dim('n', min=1, max=64), 2: k * Dim('hk', min=4, max=512), 3: k * Dim('wk', min=4, max=512)}
        model, args, shapes = net if tile else Clamp(net), (torch.rand(2, 3, 256, 256 + k), torch.rand(2, 1, 256, 256 + k)), dict(x=free, ir=free)
    else:
        model, args, shapes = whole(net, h, w, tile, scale, detail, batch), (torch.rand(1, 3, h, w), torch.rand(1, 1, h, w)), None
    n_tiles = next((len(x.at) for x in model.modules() if isinstance(x, Frame)), 0)
    torch.onnx.export(model, args, None, input_names=['hazy', 'thermal'], output_names=['fused'], dynamic_shapes=shapes,
                      opset_version=opset, dynamo=True, verbose=False).save(str(out))
    plain(out)
    meta = dict(run=str(run), loss=m['cfg'].get('loss'), tile=tile, overlap=64, scale=scale, detail=detail, opset=opset, params=sum(p.numel() for p in net.parameters()),
                inputs=dict(hazy='float32 [0, 1], RGB, n x 3 x h x w', thermal='float32 [0, 1], white = warm, registered to hazy, n x 1 x h x w'),
                output=dict(fused='float32 [0, 1], RGB, n x 3 x h x w'),
                size=('any multiple of %d (the network alone%s)' % (k, ': tile it as engine.predict does, or pass the whole frame' if tile else ''))
                if tiles else [w, h], whole_frame=not tiles,
                tiles=None if tiles else n_tiles, tiles_at_a_time=None if tiles or not n_tiles else batch or n_tiles)
    Path(out).with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print('%s: %.1f MB, %s' % (out, Path(out).stat().st_size / 2 ** 20,
                               'the network alone, any size' if tiles else '%d x %d%s%s' % (
                                   w, h, ' reduced to %g of its size' % scale if scale != 1 else '',
                                   ' in %d tiles of %d px' % (n_tiles, tile) if n_tiles else ' in one pass')))
    return meta


def tiled(run, hazy, thermal, tile=256, overlap=64, batch=7):
    """engine.predict in numpy around `run`, a function from a batch of tiles (hazy n x 3 x s x s, thermal n x 1 x s x s)
    to their outputs: the frame in tiles of `tile` px that share `overlap` px, blended with a linear ramp."""
    h, w = hazy.shape[-2:]
    sh, sw = min(tile, h), min(tile, w)

    def ramp(s):
        r, o = np.ones(s, np.float32), min(overlap, s // 2)
        e = np.linspace(0, 1, o + 2, dtype=np.float32)[1:-1]
        r[:o], r[s - o:] = e, e[::-1]
        return r
    pos = lambda n, s: sorted({*range(0, n - s + 1, max(s - overlap, 1)), n - s})
    at = [(y, x) for y in pos(h, sh) for x in pos(w, sw)]
    win = ramp(sh)[:, None] * ramp(sw)[None]
    out, total = np.zeros_like(hazy), np.zeros((1, 1, h, w), np.float32)
    for k in range(0, len(at), batch):
        part = at[k:k + batch]
        o = run(np.concatenate([hazy[..., y:y + sh, x:x + sw] for y, x in part]), np.concatenate([thermal[..., y:y + sh, x:x + sw] for y, x in part]))
        for j, (y, x) in enumerate(part):
            out[..., y:y + sh, x:x + sw] += o[j] * win
            total[..., y:y + sh, x:x + sw] += win
    return np.clip(out / total, 0, 1)


def session(path):
    import onnxruntime as ort
    if hasattr(ort, 'preload_dlls'):
        try:
            ort.preload_dlls()                                  # the CUDA libraries that came with PyTorch
        except Exception:
            pass
    want = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
    s = ort.InferenceSession(str(path), providers=want)
    return s, s.get_providers()[0].replace('ExecutionProvider', '')


def frames(root, test_list, limit, rgb=None, ir=None, seed=7):
    """(name, hazy, thermal, fog-free or None) as float tensors 1 x C x H x W: stills, clips, fog-free pairs with v1 fog,
    or real frames from the folders rgb and ir."""
    f = lambda z: torch.from_numpy(z).float().div(255)
    pick = lambda v: v[::max(1, len(v) // limit)][:limit] if limit else v
    if rgb:
        th = {q.stem: q for q in Path(ir).iterdir()}
        for q in pick(sorted(q for q in Path(rgb).iterdir() if q.stem in th)):
            I = cv2.cvtColor(cv2.imread(str(q), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            T = cv2.resize(cv2.imread(str(th[q.stem]), cv2.IMREAD_GRAYSCALE), I.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            yield q.stem, f(I).permute(2, 0, 1)[None], f(T)[None, None], None
        return
    items = D.discover(root)
    if test_list:
        want = set(Path(test_list).read_text().split())
        items = [i for i in items if i['hazy'] is not None and i['hazy'].parent.parent.name + '/' + i['name'] in want]
    for k, it in enumerate(pick(items)):
        hazy, th, clear = D.load(it)
        if hazy is None:
            fi, ft, fj = D.fog(clear, th, np.random.default_rng([seed, k]))
            yield it['group'] + '/' + it['name'], torch.from_numpy(fi).permute(2, 0, 1)[None], torch.from_numpy(ft)[None, None], torch.from_numpy(fj).permute(2, 0, 1)[None]
        else:
            yield it['group'] + '/' + it['name'], f(hazy).permute(2, 0, 1)[None], f(th)[None, None], f(clear).permute(2, 0, 1)[None]


def check(run, path, root=None, test_list=None, limit=24, sheet=None, rgb=None, ir=None):
    """Runs frames through the ONNX file and through the PyTorch model as it is scored; returns the numbers it prints."""
    folder, scale, detail = at(run)
    net, m = load(folder)
    net, tile = net.to(DEV), m['cfg']['tile']
    meta = json.loads(Path(path).with_suffix('.json').read_text())
    fixed = meta.get('whole_frame', bool(meta['tiles']))        # the file takes one frame size and returns the frame
    s, provider = session(path)
    run_file = lambda i, t: s.run(['fused'], dict(hazy=i, thermal=t))[0]
    gap, top, same, q_onnx, q_torch, secs, rows, sizes, n = [], [], [], [], [], [], [], set(), 0
    gap_half, q_half = [], []
    for name, I, T, J in frames(root, test_list, limit, rgb, ir):
        if fixed and list(I.shape[-2:]) != meta['size'][::-1]:
            raise SystemExit('%s is %d x %d, the file takes %d x %d' % (name, I.shape[-1], I.shape[-2], *meta['size']))
        i, t = I.numpy().astype(np.float32), T.numpy().astype(np.float32)
        t0 = time.time()
        o = run_file(i, t) if fixed or not tile else tiled(run_file, i, t, tile, meta['overlap'])
        secs.append(time.time() - t0)
        ref = predict(net, I.to(DEV), T.to(DEV), tile, amp=False, scale=scale, detail=detail).cpu().numpy()
        d = np.abs(o - ref)
        gap.append(d.mean() * 255); top.append(d.max() * 255); sizes.add('%d x %d' % I.shape[:1:-1])
        a, b = u8(torch.from_numpy(o)), u8(torch.from_numpy(ref))
        if DEV == 'cuda':                                       # as the tests ran it: float16 inside the network
            half = predict(net, I.to(DEV), T.to(DEV), tile, scale=scale, detail=detail).cpu()
            gap_half.append(float((torch.from_numpy(o) - half).abs().mean()) * 255)
            if J is not None:
                q_half.append(psnr(u8(half), u8(J)))
        same.append(float((a == b).mean()))
        if J is not None:
            q_onnx.append(psnr(a, u8(J))); q_torch.append(psnr(b, u8(J)))
        if sheet and len(rows) < 4 and n % max(1, (limit or 4) // 4) == 0:
            rows.append(np.hstack([cv2.resize(x, (480, 384), interpolation=cv2.INTER_AREA) for x in (u8(I), u8(T.expand(-1, 3, -1, -1)), b, a)]))
        n += 1
    src = rgb or root
    r = dict(frames=n, source=str(src), sizes=sorted(sizes), provider=provider, mean_gap=float(np.mean(gap)), max_gap=float(np.max(top)),
             same_pixels=float(np.mean(same)), psnr_onnx=float(np.mean(q_onnx)) if q_onnx else None,
             psnr_torch=float(np.mean(q_torch)) if q_torch else None, seconds=float(np.median(secs)), pytorch_on=DEV,
             mean_gap_half=float(np.mean(gap_half)) if gap_half else None, psnr_half=float(np.mean(q_half)) if q_half else None)
    print('%d frames of %s (%s) through %s (onnxruntime, %s)' % (n, src, ', '.join(r['sizes']), path, provider))
    print('  ONNX against PyTorch (%s, full precision): mean difference %.5f of 255, largest %.4f of 255; %.3f %% of the 8-bit values are the same'
          % (DEV, r['mean_gap'], r['max_gap'], 100 * r['same_pixels']))
    if gap_half:
        print('  ONNX against PyTorch in half precision: mean difference %.4f of 255' % r['mean_gap_half']
              + ('; its PSNR against the fog-free frame %.2f dB' % r['psnr_half'] if q_half else ''))
    if q_onnx:
        print('  PSNR against the fog-free frame: ONNX %.2f dB, PyTorch %.2f dB' % (r['psnr_onnx'], r['psnr_torch']))
    print('  %.2f s a frame (median)' % r['seconds'])
    if sheet and rows:
        Path(sheet).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(sheet, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print('  %s: hazy | thermal | PyTorch | ONNX' % sheet)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', help='a run folder holding metrics.json and best.pt; folder@0.5: the model on the frame at half size')
    ap.add_argument('--out', required=True, help='the .onnx file; a .json with the same name describes it')
    ap.add_argument('--size', type=int, nargs=2, default=[1280, 1024], metavar=('W', 'H'), help='frame size of the default export')
    ap.add_argument('--batch', type=int, default=7, help='tiles the graph runs at a time in the default export; 0 = all at once')
    ap.add_argument('--tiles', action='store_true', help='export the network alone, with free batch, height and width (multiples of 8; 16 for the small networks)')
    ap.add_argument('--check', help='run the frames below this folder through the file and through the PyTorch model')
    ap.add_argument('--rgb', help='the same for real frames: folder of visible frames')
    ap.add_argument('--ir', help='folder of thermal frames with the same file names, registered to the visible ones')
    ap.add_argument('--test-list', help='only the stills listed in this file')
    ap.add_argument('--limit', type=int, default=24, help='about this many frames, evenly spread; 0 = all')
    ap.add_argument('--sheet', help='with a check: write hazy | thermal | PyTorch | ONNX for four frames')
    ap.add_argument('--json', help='with a check: write the numbers to this file')
    a = ap.parse_args()
    if bool(a.rgb) != bool(a.ir):
        ap.error('--rgb and --ir go together')
    if not Path(a.out).exists() or not (a.check or a.rgb):
        export(a.run, a.out, a.size, a.tiles, a.batch)
    if a.check or a.rgb:
        r = check(a.run, a.out, a.check, a.test_list, a.limit, a.sheet, a.rgb, a.ir)
        if a.json:
            Path(a.json).write_text(json.dumps(r, indent=1))


if __name__ == '__main__':
    main()
