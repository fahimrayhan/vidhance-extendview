"""Shared by strong_thermal.py and tune_thermal.py: thermal post-processing of a fused frame, the metrics, the cache.

Cache folder (written by cache_fused.py for an evaluation batch, by cache_val.py for VTUAV val):
  <key>_out.png  fused RGB        <key>_fog.png  foggy RGB        <key>_gt.png  clear RGB
  <key>_ir.png   thermal registered to the visible frame (grey)    meta.json     {key: {...}} (optional)
"""
import json, math
from pathlib import Path
import cv2
import numpy as np
from skimage.metrics import structural_similarity

# ---------------------------------------------------------------- post-processing
PARAMS = dict(p=1., hp=0., eps=1e-3, w1=0., w2=0., w3=0., adapt=0., swap=0., swap_r=32, comp=0., nw=0., lc0=.08,
              fill=0., m0=.2, fsig=80, flo=.12, fhi=.72, fc0=0.)
# p      weight (1 - t)^p, t = DCP transmission of the foggy frame: thermal goes where the fog hides the scene
# hp     thermal.ipynb's inject(): raw thermal minus its blur (sigma 10 px at 1280 wide)
# eps    guided-filter denoising of the thermal frame before the bands (larger: smoother)
# w1-3   gains of the denoised thermal bands: fine 1-4 px, mid 4-16 px, coarse 16-64 px
# adapt  the three bands normalised by their local contrast (faint thermal structure lifted as much as strong)
# swap   fraction of the output luminance replaced by the thermal frame matched to its local mean / contrast
# swap_r window radius of that matching, in px at 1280 wide
# comp   complementary injection: the thermal added is scaled by 1 - comp * rho, rho the local correlation (>= 0) of the
#        thermal detail with the detail already in the output, so thermal structure the fusion already shows is not
#        added twice (snow, clips where plain already has high T_edges)
# nw     second weight from the foggy frame's local contrast: W = max((1 - t)^p, nw * (1 - lc / lc0)), lc the local std of
#        its luminance. Flat or dark regions get thermal even where the DCP transmission is high (night: the dark channel
#        of a dark frame reads as "no fog", so (1 - t)^p is near 0 there)
# lc0    local contrast (0-1 grey levels) at and above which that second weight is 0
# fill   night fill: where the output is dark at a large scale (D = 1 - blur(Y, fsig) / m0, clipped), the luminance is
#        moved by fill * D towards the thermal frame stretched (percentiles 1-99) to [flo, fhi]. The operators above keep
#        the look of the visible frame, so on a black frame they cannot show the thermal; this one shows the thermal
#        frame itself where the visible frame has nothing. Not weighted by the DCP transmission (at night it reads "no fog").
# m0     output luminance (0-1, at the scale fsig) at and above which nothing is filled
# fsig   scale of that darkness, in px at 1280 wide: large, so it follows the lighting and not the texture (snow)
# flo/fhi display range of the thermal in the filled regions
# fc0    if > 0, fill only where the output is also flat: D is multiplied by 1 - lc_out / fc0 (clipped), lc_out the
#        local contrast of the output blurred at fsig / 2. Dark but textured scenes (snow at night) are left alone.
# The defaults (comp = nw = fill = 0) give exactly the output of the earlier version.


def box(z, r): return cv2.boxFilter(z, -1, (2 * r + 1, 2 * r + 1))


def guided(I, p, r, eps):
    mi, mp = box(I, r), box(p, r); a = (box(I * p, r) - mi * mp) / (box(I * I, r) - mi * mi + eps)
    return box(a, r) * I + box(mp - a * mi, r)


def transmission(img):
    """As transmission() of thermal.ipynb (DCP, guided-filter refined)."""
    s = img.shape[1] / 1280; kk = max(int(round(15 * s)) | 1, 3); bb = max(int(round(121 * s)) | 1, 3)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kk, kk)); dark = cv2.erode(img.min(2), k)
    n = max(int(dark.size * .001), 1); c = np.argpartition(dark.ravel(), -n)[-n:]; fl = img.reshape(-1, 3)
    A = np.maximum(fl[c[fl[c].sum(1).argmax()]], 1e-3); t = 1 - .95 * cv2.erode((img / A).min(2), k)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY); b = lambda z: cv2.boxFilter(z, -1, (bb, bb))
    a = (b(g * t) - b(g) * b(t)) / (b(g * g) - b(g) ** 2 + 1e-4); t = b(a) * g + b(b(t) - a * b(g))
    return np.clip(t, 0, 1).astype(np.float32)


def local_contrast(fog):
    """Local std of the foggy frame's luminance (float RGB in [0, 1]), window ~33 px at 1280 wide."""
    r = max(int(16 * fog.shape[1] / 1280), 2); y = cv2.cvtColor(fog.astype(np.float32), cv2.COLOR_RGB2GRAY)
    m = box(y, r); return np.sqrt(np.maximum(box(y * y, r) - m * m, 0)).astype(np.float32)


def apply(O, T, tr, lc=None, **kw):
    """O fused RGB, T thermal, tr transmission, lc local_contrast() of the foggy frame (float32 in [0, 1], same size;
    lc is needed only with nw > 0) -> RGB with thermal added."""
    q = dict(PARAMS, **kw); s = O.shape[1] / 1280
    blur = lambda z, sig: cv2.GaussianBlur(z, (0, 0), max(sig * s, .3))
    W = (1 - tr) ** q['p']; Y = cv2.cvtColor(O, cv2.COLOR_RGB2GRAY); d = np.zeros_like(Y)
    if q['nw']:
        if lc is None: raise ValueError('nw > 0 needs lc = local_contrast(foggy frame)')
        W = np.maximum(W, q['nw'] * np.clip(1 - lc / q['lc0'], 0, 1))
    if q['hp']: d += q['hp'] * (T - blur(T, 10))
    if q['w1'] or q['w2'] or q['w3'] or q['adapt']:
        Td = guided(T, T, max(int(3 * s), 1), q['eps'])
        g1, g4, g16, g64 = (blur(Td, k) for k in (1, 4, 16, 64))
        bands = (g1 - g4, g4 - g16, g16 - g64)
        d += q['w1'] * bands[0] + q['w2'] * bands[1] + q['w3'] * bands[2]
        if q['adapt']: d += q['adapt'] * sum(np.tanh(b / (np.sqrt(blur(b * b, 32)) + .01) / 2) for b in bands)
    if q['swap']:
        r = max(int(q['swap_r'] * s), 2); mt, my = box(T, r), box(Y, r)
        st, sy = (np.sqrt(np.maximum(box(z * z, r) - m * m, 0)) for z, m in ((T, mt), (Y, my)))
        d += q['swap'] * ((T - mt) / (st + .02) * np.maximum(sy, .04) + my - Y)
    if q['comp']:
        r = max(int(16 * s), 2); td, yd = T - blur(T, 10), Y - blur(Y, 10)
        mt, my = box(td, r), box(yd, r); cov = box(td * yd, r) - mt * my
        vt, vy = (np.maximum(box(z * z, r) - m * m, 0) for z, m in ((td, mt), (yd, my)))
        d *= 1 - q['comp'] * np.clip(cov / np.sqrt(vt * vy + 1e-8), 0, 1)
    out = O + (W * d)[..., None]
    if q['fill']:
        Y1 = cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY)
        D = np.clip(1 - blur(Y1, q['fsig']) / q['m0'], 0, 1)
        if q['fc0']: D = D * np.clip(1 - blur(local_contrast(np.clip(out, 0, 1)), q['fsig'] / 2) / q['fc0'], 0, 1)
        a, b = np.percentile(T, [1, 99]); Td = q['flo'] + (q['fhi'] - q['flo']) * np.clip((T - a) / (b - a + 1e-6), 0, 1)
        out = out + (q['fill'] * D * (Td - Y1))[..., None]
    return np.clip(out, 0, 1).astype(np.float32)


# ---------------------------------------------------------------- metrics (images uint8 RGB, thermal uint8 grey)
def psnr(p, g): return 10 * math.log10(255 ** 2 / max(((p.astype(np.float64) - g.astype(np.float64)) ** 2).mean(), 1e-12))
def ssim(p, g): return float(structural_similarity(g, p, channel_axis=2, data_range=255))
gray = lambda z: cv2.cvtColor(z, cv2.COLOR_RGB2GRAY).astype(np.float32) if z.ndim == 3 else z.astype(np.float32)


def _grad(z):
    gx, gy = cv2.Sobel(z, cv2.CV_32F, 1, 0), cv2.Sobel(z, cv2.CV_32F, 0, 1)
    return np.sqrt(gx * gx + gy * gy), np.arctan(gy / (gx + 1e-9))


def _q(ga, aa, gf, af):
    """Edge preservation of source A in F (Xydeas & Petrovic 2000), per pixel."""
    G = np.where(ga > gf, gf / (ga + 1e-9), ga / (gf + 1e-9))
    A = 1 - np.abs(aa - af) / (np.pi / 2)
    return .9994 / (1 + np.exp(-15 * (G - .5))) * .9879 / (1 + np.exp(-22 * (A - .8)))


def fusion_metrics(F, V, T):
    """F output, V visible input (the foggy frame), T thermal. Q_T: thermal edges kept in F (the tuning objective);
    Qabf: both sources (standard Q^AB/F); SCD: sum of the correlations of differences; MI_T: mutual information F-T."""
    f, v, t = gray(F), gray(V), gray(T)
    (gf, af), (gv, av), (gt, at) = _grad(f), _grad(v), _grad(t)
    qv, qt = _q(gv, av, gf, af), _q(gt, at, gf, af)
    corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    h = np.histogram2d(f.ravel(), t.ravel(), 64, [[0, 256], [0, 256]])[0]; h /= h.sum()
    px, py = h.sum(1, keepdims=True), h.sum(0, keepdims=True); nz = h > 0
    return dict(Q_T=float((qt * gt).sum() / (gt.sum() + 1e-9)), Qabf=float((qv * gv + qt * gt).sum() / (gv.sum() + gt.sum() + 1e-9)),
                SCD=corr(f - v, t) + corr(f - t, v), MI_T=float((h[nz] * np.log2(h[nz] / (px @ py)[nz])).sum()))


def thermal_presence(O, T):
    """T_edges of thermal.ipynb: correlation of the Sobel edge maps of output and thermal."""
    e = lambda z: cv2.magnitude(cv2.Sobel(z, cv2.CV_32F, 1, 0), cv2.Sobel(z, cv2.CV_32F, 0, 1)).ravel()
    return float(np.corrcoef(e(gray(O)), e(gray(T)))[0, 1])


def all_metrics(x8, gt8, fog8, ir8):
    return dict(PSNR=psnr(x8, gt8), SSIM=ssim(x8, gt8), T_edges=thermal_presence(x8, ir8), **fusion_metrics(x8, fog8, ir8))


# ---------------------------------------------------------------- cache
u8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)


def keys(d):
    return sorted(f.name[:-8] for f in Path(d).glob('*_out.png'))


def meta(d):
    f = Path(d) / 'meta.json'; return json.loads(f.read_text()) if f.exists() else {}


def load(d, key, scale=1.):
    """-> dict of uint8 out/fog/gt (RGB), ir (grey); float32 O, T, tr, lc in [0, 1] (apply(x['O'], x['T'], x['tr'], x['lc'], ...))."""
    def rd(suffix, flag):
        z = cv2.imread(str(Path(d) / ('%s_%s.png' % (key, suffix))), flag)
        if z is None: raise IOError('missing %s_%s.png in %s' % (key, suffix, d))
        if z.dtype == np.uint16: z = (z / 257 + .5).astype(np.uint8)
        if scale != 1: z = cv2.resize(z, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(z, cv2.COLOR_BGR2RGB) if z.ndim == 3 else z
    x = dict(out=rd('out', cv2.IMREAD_UNCHANGED), fog=rd('fog', 1), gt=rd('gt', 1), ir=rd('ir', 0))
    x['O'], x['T'] = x['out'].astype(np.float32) / 255, x['ir'].astype(np.float32) / 255
    x['tr'] = transmission(x['fog'].astype(np.float32) / 255); x['lc'] = local_contrast(x['fog'].astype(np.float32) / 255)
    return x
