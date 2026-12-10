"""Training, losses and scoring shared by every model, so that only the model differs between runs.

Scores are PSNR and SSIM of the saved-precision output (RGB uint8, whole frame) against the fog-free frame, averaged
over images.
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

from . import data as D
from .models import build, uses_ir

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.benchmark = True
CL = torch.channels_last                                      # 1.5x faster training of the NAF blocks on an RTX 4070


# ---- losses ----
_G = torch.exp(-(torch.arange(11.) - 5) ** 2 / (2 * 1.5 ** 2))
_G = _G / _G.sum()


def ssim_t(x, y):
    """Differentiable SSIM, 11x11 Gaussian window, images in [0, 1]."""
    c = x.shape[1]
    k = (_G[:, None] * _G[None]).to(x)[None, None].repeat(c, 1, 1, 1)
    b = lambda z: F.conv2d(z, k, groups=c)
    mx, my = b(x), b(y)
    vx, vy, cv = b(x * x) - mx * mx, b(y * y) - my * my, b(x * y) - mx * my
    return (((2 * mx * my + 1e-4) * (2 * cv + 9e-4)) / ((mx * mx + my * my + 1e-4) * (vx + vy + 9e-4))).mean()


def loss_fn(name, out, J, T=None, I=None):
    """l1_ssim: L1 + 0.2 (1 - SSIM) against the fog-free frame J, the dehazing loss. fuse_*: the fusion losses
    (fusion_loss: they need the thermal frame T, and the hazy frame I where there is a haze gate)."""
    if name.startswith('fuse_'):
        return fusion_loss(name, out, J, T, I)
    if name != 'l1_ssim':
        raise ValueError(name)
    return (out - J).abs().mean() + .2 * (1 - ssim_t(out.clamp(0, 1), J))


# ---- fusion losses: the output may show what only the thermal frame has ----
_SOB = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
FLOOR = .005                                                    # thermal edge strength below this is sensor noise (edges.py)


def _luma(x):
    return (x * x.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)


def _grad(y):
    """|d/dx| and |d/dy| (Sobel, a unit ramp gives 1) of a 1-channel image: Bx2xHxW."""
    k = torch.stack([_SOB, _SOB.t()])[:, None].to(y)
    return F.conv2d(F.pad(y, (1, 1, 1, 1), mode='replicate'), k).abs()


def _blur(x, sigma):
    r = int(3 * sigma)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum())[None, None].repeat(x.shape[1], 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k[:, :, None], groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='reflect'), k[:, :, :, None], groups=x.shape[1])


def target_mask(T, sigma=12., lo=.08, hi=.2, sparse=False, around=48., few=.2, many=.35):
    """Where the thermal frame shows an object: (mask in [0, 1], thermal contrast). The contrast is the frame less
    its surroundings (a Gaussian of `sigma` px), the mask rises from 0 at |contrast| = lo to 1 at hi. No labels and
    no percentile: a crop without a warm or cold object gets an empty mask.

    sparse: an object is also something with calm surroundings. The mask is taken off where much of the neighbourhood
    (a Gaussian of `around` px) is marked as well: in full up to a marked share of `few`, gone at `many`. Ground with
    warm and cold patches, tree crowns and rows of parked cars are then left as the fog-free frame has them. `few` is
    where 90 % of the marks on the labelled people and vehicles of M3FD lie below (share 0.23 and 0.20); of the marks
    on the rural drone frames of SegFly 75 % lie above it and 25 % above `many`."""
    d = T - _blur(T, sigma)
    m = ((d.abs() - lo) / (hi - lo)).clamp(0, 1)
    if sparse:
        m = m * (1 - (_blur(m, around) - few) / (many - few)).clamp(0, 1)
    return m, d


def fusion_target(J, T, gain=1.5, sparse=False):
    """The fog-free frame with the thermal contrast of the objects added to its brightness (warm = brighter, cold =
    darker; the colour stays): what a thermal-masked gain gives on a fog-free frame, as a training target."""
    m, d = target_mask(T, sparse=sparse)
    return (J + gain * m * d).clamp(0, 1)


def occlusion(I, J, sigma=8., lam=1e-3, clear=.7, hidden=.3):
    """How much the haze of the hazy frame I hides of the fog-free frame J: 0..1 per pixel, Bx1xHxW. Under I = J t + A (1 - t)
    the contrast of J comes through times t, whatever the airlight A is, so t is the slope of I against J in a window (a
    Gaussian of `sigma` px; where J is flat the slope of the whole crop takes over, `lam` is the variance at which the two
    count the same). The gate is 0 where t > `clear` and 1 where t < `hidden`, the transmission below which crops.py and
    edges.py call an object hidden."""
    x, y = _luma(J), _luma(I)
    mx, my = _blur(x, sigma), _blur(y, sigma)
    cov, var = _blur(x * y, sigma) - mx * my, (_blur(x * x, sigma) - mx * mx).clamp_min(0)
    gx, gy = x - x.mean((2, 3), keepdim=True), y - y.mean((2, 3), keepdim=True)
    whole = ((gx * gy).mean((2, 3), keepdim=True) / ((gx * gx).mean((2, 3), keepdim=True) + 1e-6)).clamp(0, 1)
    t = ((cov + lam * whole) / (var + lam)).clamp(0, 1)
    return ((clear - t) / (clear - hidden)).clamp(0, 1)


def thermal_detail(T, sigma=3., floor=.01):
    """The fine detail of the thermal frame: the frame less a Gaussian of `sigma` px, with the sensor noise (below `floor`)
    taken off. An edge gives a bright line on its warm side and a dark line on its cold side; the brightness of a whole
    object, which target_mask() keeps (12 px), is gone."""
    d = T - _blur(T, sigma)
    return d - d.clamp(-floor, floor)


def fusion_loss(name, out, J, T, I=None):
    """Losses with the thermal frame as a second reference. `name` is 'fuse_<kind>' or 'fuse_<kind>:<weight>':

    gmaxc   the edge loss. l1_ssim against the fog-free frame + w * |edges of the output - the stronger of the edges of the
            fog-free frame and of the thermal frame| (the max-gradient term of SeAFusion, PIAFusion, IASSF; absolute
            Sobel gradients of the luminance, so the sign of a thermal edge is free; default w 10, 30 in the report)
            + 2 * |colour of the output - colour of the fog-free frame| (the frame less its luminance). Without the
            colour term a new edge is drawn in green, the cheapest way under an L1 on RGB to raise the luminance
    target  the target loss. l1_ssim against fusion_target(): only objects that stand out in the thermal frame are changed.
            A weight here is the gain on the thermal contrast (fuse_target:1 for 1.0; default 1.5)
    target_sparse   the target loss for objects in calm surroundings only (target_mask(sparse=True)): areas where much
            of the neighbourhood stands out in the thermal frame are left as the fog-free frame has them
    detail  l1_ssim against the fog-free frame + 1.5 * thermal_detail(): the edges of the thermal frame are drawn in, in
            the brightness, everywhere; no object is brightened as a whole
    tgmax   the target loss + w * the edge term of gmaxc where target_mask() marks an object (no colour term)
    gmaxch  gmaxc with a haze gate: a thermal edge only counts where the haze hides the scene (occlusion(), from the hazy
            frame I and the fog-free frame), so a part of the frame the camera sees well is left as it is
    detailh detail with the haze gate"""
    kind, _, w_given = name[5:].partition(':')
    w = float(w_given) if w_given else 10.
    gate = occlusion(I, J) if kind in ('gmaxch', 'detailh') else 1.
    if kind in ('target', 'target_sparse'):
        return loss_fn('l1_ssim', out, fusion_target(J, T, gain=float(w_given) if w_given else 1.5, sparse=kind == 'target_sparse'))
    if kind == 'tgmax':
        ref = torch.maximum(_grad(_luma(J)), (_grad(T) - FLOOR).clamp_min(0))
        return loss_fn('l1_ssim', out, fusion_target(J, T)) + w * ((_grad(_luma(out)) - ref).abs() * target_mask(T)[0]).mean()
    if kind in ('detail', 'detailh'):
        return loss_fn('l1_ssim', out, (J + 1.5 * gate * thermal_detail(T)).clamp(0, 1))
    if kind in ('gmaxc', 'gmaxch'):
        y, jy = _luma(out), _luma(J)
        ref = torch.maximum(_grad(jy), gate * (_grad(T) - FLOOR).clamp_min(0))
        return loss_fn('l1_ssim', out, J) + w * (_grad(y) - ref).abs().mean() + 2 * ((out - y) - (J - jy)).abs().mean()
    raise ValueError(name)


# ---- inference ----
def _ir_variant(T, mode):
    if mode == 'real':
        return T
    if mode == 'flat':                                          # no thermal structure at all
        return torch.full_like(T, T.mean().item())
    if mode.startswith('shift'):                                # misregistered by n pixels in x and y
        n = int(mode[5:])
        return torch.roll(T, (n, n), (-2, -1))
    raise ValueError(mode)


@torch.no_grad()
def predict(net, I, T, tile=0, overlap=64, amp=True, scale=1., detail=False):
    """Whole frame at once (tile = 0) or in feathered tiles of `tile` px, the size seen in training.
    scale < 1: the frame is reduced to that scale first (the mean of each block of pixels), the model runs on the small
    frame, in tiles of `tile` px of it, and its output is enlarged again (bilinear). detail: what the reduction took
    out of the frame (the frame less its reduced and enlarged copy) is added to that output, as the hazy frame has it:
    fine detail and sensor noise alike."""
    if scale != 1:
        H, W = I.shape[-2:]
        small = lambda z: F.interpolate(z, (round(H * scale), round(W * scale)), mode='area')
        big = lambda z: F.interpolate(z, (H, W), mode='bilinear', align_corners=False)
        i = small(I)
        o = big(predict(net, i, small(T), tile, overlap, amp))
        return (o + I - big(i) if detail else o).clamp(0, 1)
    def run(i, t):
        i, t = i.contiguous(memory_format=CL), t.contiguous(memory_format=CL)
        with torch.autocast(DEV, torch.float16, enabled=amp and DEV == 'cuda'):
            return net(i, t).float()
    H, W = I.shape[-2:]
    if tile <= 0 or max(H, W) <= tile:
        return run(I, T).clamp(0, 1)
    Sh, Sw, O = min(tile, H), min(tile, W), overlap             # a frame narrower than a tile: one tile across
    def ramp(S):
        r, o = torch.ones(S, device=I.device), min(O, S // 2)
        e = torch.linspace(0, 1, o + 2, device=I.device)[1:-1]
        r[:o], r[S - o:] = e, e.flip(0)
        return r
    win = ramp(Sh)[:, None] * ramp(Sw)[None]
    out, ws = torch.zeros_like(I), torch.zeros(1, 1, H, W, device=I.device)
    pos = lambda n, S: sorted({*range(0, n - S + 1, max(S - O, 1)), n - S})
    for y in pos(H, Sh):
        for x in pos(W, Sw):
            out[..., y:y + Sh, x:x + Sw] += run(I[..., y:y + Sh, x:x + Sw], T[..., y:y + Sh, x:x + Sw]) * win
            ws[..., y:y + Sh, x:x + Sw] += win
    return (out / ws).clamp(0, 1)


def at(run):
    """'folder', 'folder@0.5' or 'folder@0.5d' -> (folder, scale, detail): the run on the frame reduced to that scale, with
    d the fine detail of the frame added back (predict)."""
    folder, _, s = str(run).partition('@')
    return folder, float(s.rstrip('d') or 1), s.endswith('d')


def model(folder):
    """A trained run, ready to use: (network, its metrics.json, fn(I, T) -> output). fn runs the model as the run was scored
    (in its tiles, or the whole frame). A folder that ends in @<scale>, as in out/bench/fuse_target/A_fusion/naf_dual@0.5,
    runs it on the frame reduced to that scale (predict(scale=)): half the size is a quarter of the work. @0.5d also
    adds the fine detail of the frame back (at())."""
    folder, scale, detail = at(folder)
    m = json.loads((Path(folder) / 'metrics.json').read_text())
    net = build(m['spec'])
    if (Path(folder) / 'best.pt').exists():
        net.load_state_dict(torch.load(Path(folder) / 'best.pt', map_location='cpu'))
    net, tile = net.to(DEV).to(memory_format=CL).eval(), m['cfg']['tile']
    return net, m, lambda I, T: predict(net, I, T, tile, scale=scale, detail=detail)


def u8(x):
    return np.ascontiguousarray((x[0].permute(1, 2, 0).clamp(0, 1) * 255 + .5).byte().cpu().numpy())


def psnr(p, g):
    mse = np.mean((p.astype(np.float64) - g.astype(np.float64)) ** 2)
    return 10 * math.log10(255 ** 2 / max(mse, 1e-12))


def ssim(p, g):
    """skimage's structural_similarity(g, p, channel_axis=2, data_range=255) on the GPU: 7x7 uniform window, sample
    covariance, borders left out, mean over pixels and channels. `python -m bench.engine` compares the two."""
    x, y = (torch.from_numpy(z).to(DEV).permute(2, 0, 1)[None].double() for z in (p, g))
    u = lambda z: F.avg_pool2d(z, 7, 1)
    ux, uy, n = u(x), u(y), 49 / 48
    vx, vy, vxy = n * (u(x * x) - ux * ux), n * (u(y * y) - uy * uy), n * (u(x * y) - ux * uy)
    c1, c2 = (.01 * 255) ** 2, (.03 * 255) ** 2
    return float((((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))).mean())


@torch.no_grad()
def evaluate(net, items, ir_modes=('real',), tile=0, amp=True, workers=4, hazy=False, fog='v1', scale=1., detail=False):
    """{ir_mode: per-image list of (psnr, ssim)}; with hazy=True also the scores of the input under 'hazy'.
    scale, detail: run the model on the frame reduced to that scale (predict); the score is at full size."""
    net.eval()
    ds = D.Frames(items, fog_model=fog)
    dl = torch.utils.data.DataLoader(ds, 1, num_workers=workers)
    out = {m: [] for m in ir_modes}
    if hazy:
        out['hazy'] = []
    for i, (I, T, J) in enumerate(dl):
        I, T, g = I.to(DEV), T.to(DEV), u8(J)
        for m in ir_modes:
            if m == 'other':                                    # the thermal frame of another picture, half the list away
                Tm = ds[(i + len(ds) // 2) % len(ds)][1][None].to(DEV)
                Tm = Tm if Tm.shape == T.shape else F.interpolate(Tm, T.shape[-2:], mode='bilinear')
            else:
                Tm = _ir_variant(T, m)
            p = u8(predict(net, I, Tm, tile, amp=amp, scale=scale, detail=detail))
            out[m].append((psnr(p, g), ssim(p, g)))
        if hazy:
            out['hazy'].append((psnr(u8(I), g), ssim(u8(I), g)))
    return out


def mean(rows):
    return [float(v) for v in np.mean(rows, 0)]


@torch.no_grad()
def cost(net, h=1024, w=1280, amp=True, n=10):
    """Parameters, frames per second and peak memory for one h x w frame on this GPU."""
    net.eval()
    r = dict(params=sum(p.numel() for p in net.parameters()))
    if DEV != 'cuda':
        return r
    I, T = torch.rand(1, 3, h, w, device=DEV), torch.rand(1, 1, h, w, device=DEV)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        predict(net, I, T, amp=amp)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        predict(net, I, T, amp=amp)
    torch.cuda.synchronize()
    r.update(fps=n / (time.time() - t0), vram_gb=torch.cuda.max_memory_allocated() / 2 ** 30, fps_at='%dx%d' % (w, h))
    return r


# ---- training ----
DEFAULTS = dict(iters=20000, batch=8, crop=256, lr=4e-4, loss='l1_ssim', amp=True, ema=.999, warmup=300,
                val_every=1000, val_n=40, tile=256, seed=42, workers=6, ir_dropout=0., init=None,
                ir_test=('real', 'flat'),
                fog='v1',                             # synthetic fog for fog-free pairs (data.FOGS)
                teacher=None,                         # a run folder: the output of that model on the training crop is the target
                # tile: score in overlapping tiles of the training crop size (0 = whole frame). A network with
                # whole-image pooling (NAF blocks, FFA) sees other statistics on a 1280x1024 frame than on a crop
                mix=None)                             # share of each training dataset (data.Crops)


def train(name, spec, train_items, val_items, test_items, out_dir, **cfg):
    """Trains one model, keeps the weights with the best validation PSNR (with a fusion loss: the last), scores them on the test items.
    Returns the result row; a finished run (metrics.json present) is not repeated, and one that was cut off goes on
    from its last validation (last.pt: the GPU driver under WSL fails now and then)."""
    c = {**DEFAULTS, **cfg}
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    done = out / 'metrics.json'
    if done.exists():
        return json.loads(done.read_text())
    torch.manual_seed(c['seed'])
    net = build(spec).to(DEV).to(memory_format=CL)
    if c['init']:                                               # weights of another run, e.g. a synthetic-fog pretraining
        net.load_state_dict(torch.load(c['init'], map_location=DEV))
    params = [p for p in net.parameters() if p.requires_grad]
    teach = None
    if c['teacher']:                                            # distillation: a small model learns the picture of a large one
        teach = build(json.loads((Path(c['teacher']) / 'metrics.json').read_text())['spec']).to(DEV).to(memory_format=CL).eval()
        teach.load_state_dict(torch.load(Path(c['teacher']) / 'best.pt', map_location=DEV))
    val_items = val_items[::max(1, len(val_items) // c['val_n'])][:c['val_n']]
    best, log, t0, train_s = (-1., 0.), [], time.time(), 0.
    if params:
        ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
        opt = torch.optim.AdamW(params, lr=c['lr'], weight_decay=0.)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1., (i + 1) / c['warmup']) * (
            .5 * (1 + math.cos(math.pi * min(i, c['iters']) / c['iters'])) * (1 - 1e-3) + 1e-3))
        scaler = torch.amp.GradScaler(enabled=c['amp'] and DEV == 'cuda')
        first, last = 0, out / 'last.pt'
        if last.exists():
            s = torch.load(last, map_location=DEV)
            net.load_state_dict(s['net'])
            opt.load_state_dict(s['opt'])
            sched.load_state_dict(s['sched'])
            scaler.load_state_dict(s['scaler'])
            ema, first, best, log, t0 = s['ema'], s['it'], tuple(s['best']), s['log'], time.time() - s['elapsed']
            print('%-28s goes on from iteration %d' % (name, first), flush=True)
        dl = torch.utils.data.DataLoader(D.Crops(train_items, c['crop'], c['iters'] * c['batch'], c['seed'], c['fog'], c['mix'],
                                                 first=first * c['batch']), c['batch'], num_workers=c['workers'], drop_last=True)
        run = []
        for it, (I, T, J) in enumerate(dl, first + 1):
            net.train()
            I, T, J = I.to(DEV).contiguous(memory_format=CL), T.to(DEV).contiguous(memory_format=CL), J.to(DEV)
            if c['ir_dropout'] and torch.rand(()) < c['ir_dropout']:      # the model must also work without thermal
                T = T.mean((1, 2, 3), keepdim=True).expand_as(T)
            with torch.autocast(DEV, torch.float16, enabled=c['amp'] and DEV == 'cuda'):
                if teach is not None:                           # the crop is one tile of the teacher, as it was trained and scored
                    with torch.no_grad():
                        J = teach(I, T).float().clamp(0, 1)
                o = net(I, T)
            loss = loss_fn(c['loss'], o.float(), J, T.float(), I.float())
            if getattr(net, 'aux', None) is not None:           # models.Joint: its restored picture, before the fusion part, towards
                loss = loss + (net.aux.float() - J).abs().mean()    # the fog-free frame, whatever the loss on the output is
            if not torch.isfinite(loss):
                raise FloatingPointError('%s: loss is %s at iteration %d' % (name, loss.item(), it))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run.append(loss.item())
            d = min(c['ema'], it / (it + 10))
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    ema[k].lerp_(v, 1 - d) if v.is_floating_point() else ema[k].copy_(v)
            if it % c['val_every'] == 0 or it == c['iters']:
                train_s = time.time() - t0 - sum(r['val_s'] for r in log)
                live = {k: v.clone() for k, v in net.state_dict().items()}
                net.load_state_dict(ema)
                tv = time.time()
                p, s = mean(evaluate(net, val_items, tile=c['tile'], amp=c['amp'], fog=c['fog'])['real'])
                if p > best[0] or c['loss'].startswith('fuse_') or teach is not None:     # a fusion loss (or a teacher with one) does not aim at the PSNR: keep the last
                    best = (p, s)
                    torch.save(ema, out / 'best.pt')
                net.load_state_dict(live)
                log.append(dict(it=it, loss=float(np.mean(run)), val_psnr=p, val_ssim=s, train_s=train_s, val_s=time.time() - tv))
                run = []
                print('%-28s %6d/%d  loss %.4f  val %.2f dB / %.4f  %4.0f s' % (name, it, c['iters'], log[-1]['loss'], p, s, train_s),
                      flush=True)
                torch.save(dict(it=it, net=live, ema=ema, opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                                best=best, log=log, elapsed=time.time() - t0), out / 'last.tmp')
                (out / 'last.tmp').replace(last)
        net.load_state_dict(torch.load(out / 'best.pt', map_location=DEV))
        with open(out / 'log.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, list(log[0]))
            w.writeheader()
            w.writerows(log)
    modes = tuple(c['ir_test']) if uses_ir(spec) else ('real',)
    sc = evaluate(net, test_items, modes, tile=c['tile'], amp=c['amp'], hazy=True)
    row = dict(name=name, fusion=spec.get('fusion', 'none'), n_test=len(test_items))
    for m, rows in sc.items():
        row['psnr' + ('' if m == 'real' else '_' + m)], row['ssim' + ('' if m == 'real' else '_' + m)] = mean(rows)
    row.update(val_psnr=best[0], val_ssim=best[1], **cost(net, amp=c['amp']), train_min=train_s / 60,
               it_per_s=c['iters'] / train_s if train_s else None, spec=spec,
               cfg={k: v for k, v in c.items() if k != 'workers'})
    with open(out / 'per_image.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['group', 'image'] + [a + '_' + m for m in sc for a in ('psnr', 'ssim')])
        for i, itm in enumerate(test_items):
            w.writerow([itm['group'], itm['name']] + ['%.4f' % v for m in sc for v in sc[m][i]])
    done.write_text(json.dumps(row, indent=1))
    (out / 'last.pt').unlink(missing_ok=True)
    return row


if __name__ == '__main__':                                      # the GPU SSIM against skimage
    r = np.random.default_rng(0)
    for h, w in ((64, 80), (1024, 1280)):
        g = (np.clip(r.normal(.5, .25, (h // 8, w // 8, 3)), 0, 1) * 255).astype(np.uint8).repeat(8, 0).repeat(8, 1)
        p = np.clip(g * .6 + 90 + r.normal(0, 6, g.shape), 0, 255).astype(np.uint8)
        a, b = ssim(p, g), float(structural_similarity(g, p, channel_axis=2, data_range=255))
        print('%dx%d  gpu %.8f  skimage %.8f  diff %.1e' % (w, h, a, b, abs(a - b)))
        assert abs(a - b) < 1e-6
