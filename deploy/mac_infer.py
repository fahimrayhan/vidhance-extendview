import argparse, csv, json, queue, threading, time
import cv2, numpy as np, onnxruntime as ort

p = argparse.ArgumentParser()
p.add_argument('--onnx', required=True); p.add_argument('--rgb', required=True, help='video file or camera index')
p.add_argument('--ir', required=True, help='thermal video file or camera index (white = hot)')
p.add_argument('--cfg', default=None, help='rgbt_enhance_v5.json (defaults next to the onnx file)')
p.add_argument('--warp', default=None, help='JSON with a 2x3 normalised thermal->RGB warp (video_warp.json)')
p.add_argument('--out', default=None)
p.add_argument('--fps', type=float, default=None, help='source fps (default: from the file / camera, else 30)')
p.add_argument('--realtime', action='store_true', help='play a file at its fps and DROP frames when processing is slower (cameras are always real time)')
p.add_argument('--overlay', action='store_true', help='FPS, ms per stage, latency and dropped frames on the shown window')
p.add_argument('--overlay-file', action='store_true', help='also burn the overlay into --out (default: the saved video stays clean)')
p.add_argument('--timings', default=None, help='CSV file with per-frame timings')
p.add_argument('--max-frames', type=int, default=None)
p.add_argument('--warmup', type=int, default=5, help='first frames left out of the timing summary (model / Core ML warm-up)')
p.add_argument('--show', action='store_true'); p.add_argument('--side', action='store_true'); p.add_argument('--cpu', action='store_true')
p.add_argument('--rgb-only', action='store_true', help='no thermal detail in the output')
p.add_argument('--crop', type=float, nargs=2, default=[0.0, 1.0])
p.add_argument('--ema', type=float, default=0.6); p.add_argument('--denoise', type=float, default=0.5)
p.add_argument('--no-guided', action='store_true')
p.add_argument('--bright', action='store_true', help="viewing mode: full low-light gain (default 'natural' keeps the scene brightness, night stays night)")
p.add_argument('--hot', action='store_true', help='warm-object highlight on (default from the json, off)')
p.add_argument('--no-hot', action='store_true', help='no warm-object highlight'); p.add_argument('--hot-delta', type=float, default=None)
args = p.parse_args()
cfg = json.load(open(args.cfg or args.onnx.replace('.onnx', '.json')))
EH, EW, SIG, R, EPS = cfg['EST_H'], cfg['EST_W'], cfg['THERMAL_SIGMA'], cfg['GUIDE_R'], cfg['GUIDE_EPS']
warp = np.array(json.load(open(args.warp)), np.float64) if args.warp else None
BAND_GAIN_MAX, THERM_VALID_STD = cfg.get('BAND_GAIN_MAX', 3.0), cfg.get('THERM_VALID_STD', 0.0025)
THERM_SNR_LO, THERM_SNR_HI, THERM_NOISE_FLOOR = cfg.get('THERM_SNR_LO', 1.0), cfg.get('THERM_SNR_HI', 3.0), cfg.get('THERM_NOISE_FLOOR', 1 / 255)
THERM_VALID_DIR_STD, THERM_BOOST_LO, THERM_BOOST_HI = cfg.get('THERM_VALID_DIR_STD', 0.0008), cfg.get('THERM_BOOST_LO', 1.5), cfg.get('THERM_BOOST_HI', 3.0)
SKY_PROTECT, SKY_LEVEL, SKY_STD = cfg.get('SKY_PROTECT', 0.8), cfg.get('SKY_LEVEL', 0.55), cfg.get('SKY_STD', 0.03)
HOT_HIGHLIGHT = (args.hot or cfg.get('HOT_HIGHLIGHT', False)) and not args.no_hot; HOT_DELTA = args.hot_delta if args.hot_delta is not None else cfg.get('HOT_DELTA', 0.15)
HOT_SIGMA, HOT_MIN_PX, HOT_MAX_FRAC, HOT_EMA = cfg.get('HOT_SIGMA', 12), cfg.get('HOT_MIN_PX', 6), cfg.get('HOT_MAX_FRAC', 0.02), cfg.get('HOT_EMA', 0.5)
HOT_COLOR, HOT_ALPHA, HOT_MIN_LEVEL = tuple(cfg.get('HOT_COLOR', (0, 140, 255))), cfg.get('HOT_ALPHA', 0.35), cfg.get('HOT_MIN_LEVEL', 0.7)
NB_BANDS, DENSITY_GATE, K_MAX = cfg.get('NB_BANDS', 4), cfg.get('DENSITY_GATE', True), cfg.get('K_MAX', 8.0)
DEHAZE_BACKOFF, CHROMA_FADE = cfg.get('DEHAZE_BACKOFF', 0.7), cfg.get('CHROMA_FADE', 0.6)
REMAP_R, REMAP_RT, REMAP_STD, REMAP_GMAX = cfg.get('REMAP_R', 12), cfg.get('REMAP_RT', 40), cfg.get('REMAP_STD', 0.15), cfg.get('REMAP_GMAX', 3.0)
GATE_LEVELS = cfg.get('GATE_LEVELS', 5)
EXPOSURE_MODE = 'bright' if args.bright else cfg.get('EXPOSURE_MODE', 'natural'); NATURAL_MAX_GAIN = cfg.get('NATURAL_MAX_GAIN', 1.25)

avail = ort.get_available_providers()
pref = ['CoreMLExecutionProvider', 'CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
provs = ['CPUExecutionProvider'] if args.cpu else [x for x in pref if x in avail]
sess = ort.InferenceSession(args.onnx, providers=provs)
print('providers:', sess.get_providers(), '| model input', EW, 'x', EH)

gray_np = lambda x: (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]).astype(np.float32)
def box(x, r): return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
def gray(x): return (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]).astype(np.float32)
def guided(K, I, Ihr):
    H, W = Ihr.shape; mI = box(I, R); vI = box(I * I, R) - mI * mI; q = np.empty((H, W, 3), np.float32)
    for ch in range(3):
        mK = box(K[..., ch], R); ga = (box(I * K[..., ch], R) - mI * mK) / (vI + EPS); gb = mK - ga * mI
        q[..., ch] = cv2.resize(ga, (W, H)) * Ihr + cv2.resize(gb, (W, H))
    return q
def _box_np(x, r): return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT_101)

def lap_pyr_np(x, n):
    out, g = [], x
    for _ in range(n - 1):
        d = cv2.resize(g, ((g.shape[1] + 1) // 2, (g.shape[0] + 1) // 2), interpolation=cv2.INTER_AREA)
        out.append(g - cv2.resize(d, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)); g = d
    out.append(g); return out

def thermal_valid_np(T, wh):
    # 1 where the thermal camera has coverage, 0 on padding: (almost) constant areas touching the border, and warp
    # streaks (BORDER_REPLICATE: constant along x or y). Smooth natural areas (sky, road) keep 1: their std is above
    # THERM_VALID_STD, which is below one grey level.
    t = cv2.resize(T, wh, interpolation=cv2.INTER_AREA).astype(np.float32)
    def lstd(kx, ky):
        m = cv2.blur(t, (kx, ky), borderType=cv2.BORDER_REFLECT_101)
        return np.sqrt(np.maximum(cv2.blur(t * t, (kx, ky), borderType=cv2.BORDER_REFLECT_101) - m * m, 0))
    flat = (lstd(9, 9) < THERM_VALID_STD) | (lstd(9, 1) < THERM_VALID_DIR_STD) | (lstd(1, 9) < THERM_VALID_DIR_STD)
    n, lab = cv2.connectedComponents(flat.astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])); edge = edge[edge > 0]
    if len(edge):
        area = np.bincount(lab.ravel(), minlength=n); edge = edge[area[edge] > 0.01 * lab.size]     # ignore specks
    inval = cv2.dilate(np.isin(lab, edge).astype(np.float32), np.ones((9, 9), np.uint8))
    return _box_np(1 - inval, 2)

def thermal_trust_np(ir_raw, wh, return_snr=False):
    # (h, w) in [0, 1] at size wh = coverage x whole-frame gate. ir_raw: thermal 0-1 BEFORE the contrast stretch.
    # Frame gate: scene structure (band-pass sigma 2-16, so smooth AGC / vignetting gradients do not count) over the
    # pixel noise (MAD of the high-pass). A good thermal frame is ~5-30, a dense-fog frame stretched by the camera's
    # AGC is ~1 or less -> 0 (output = J). Flat areas of a good frame keep trust 1: they add nothing, and the band
    # gain (fuse_luma) is only applied where a band is above its noise.
    t = cv2.resize(ir_raw.astype(np.float32), wh, interpolation=cv2.INTER_AREA)
    valid = thermal_valid_np(t, wh)
    hp = t - cv2.GaussianBlur(t, (0, 0), 1.0)
    noise = max(1.4826 * float(np.median(np.abs(hp - np.median(hp)))), THERM_NOISE_FLOOR)
    bp = cv2.GaussianBlur(t, (0, 0), 2.0) - cv2.GaussianBlur(t, (0, 0), 16.0)
    w = valid > 0.5
    snr = float(np.sqrt(np.mean(bp[w] ** 2))) / noise if w.mean() > 0.05 else 0.0
    x = float(np.clip((snr - THERM_SNR_LO) / (THERM_SNR_HI - THERM_SNR_LO), 0, 1)); qg = x * x * (3 - 2 * x)   # smooth
    tr = (valid * qg).astype(np.float32)
    return (tr, snr) if return_snr else tr

def sky_guard_np(rgb_s):
    # bright, flat areas (fog sky): keep K close to 1 there, the dehazing otherwise makes dark blotchy halos. (h, w) in [0, 1]
    y = gray_np(rgb_s); m = _box_np(y, 4); sd = np.sqrt(np.maximum(_box_np(y * y, 4) - m * m, 0))
    p = np.clip((m - SKY_LEVEL) / 0.15, 0, 1) * np.clip((SKY_STD - sd) / SKY_STD, 0, 1)
    return (SKY_PROTECT * _box_np(p.astype(np.float32), 4)).astype(np.float32)

def fuse_luma_np(Y, T, a, trust=None):
    # Y, T: (h, w) float32; a: (he, we, nb) thermal share per band
    ex = max(0, int(round(np.log2(max(Y.shape[1] / a.shape[1], 1.0))))); n = a.shape[2] + ex
    if trust is not None: a = a * trust[..., None]
    LY, LT = lap_pyr_np(Y, n), lap_pyr_np(T, n); g = None
    for j in range(n - 1, -1, -1):
        h_, w_ = LY[j].shape
        ak = cv2.resize(np.ascontiguousarray(a[..., max(0, j - ex)]), (w_, h_), interpolation=cv2.INTER_LINEAR)
        ly, lt = LY[j], LT[j]
        if j < n - 1:      # detail band: thermal at least as contrasty as J here, and the blend keeps the band energy
            sy = np.sqrt(_box_np(ly * ly, 3) + 1e-8); st = np.sqrt(_box_np(lt * lt, 3) + 1e-8)
            qb = 1.0 if trust is None else cv2.resize(trust, (w_, h_), interpolation=cv2.INTER_LINEAR)
            if trust is not None:     # gain only where this thermal band is above its noise (flat areas: gain 1, no grain)
                nb = 1.4826 * float(np.median(np.abs(lt))) + 1e-6
                r_ = np.clip((st / nb - THERM_BOOST_LO) / (THERM_BOOST_HI - THERM_BOOST_LO), 0, 1); qb = qb * r_ * r_ * (3 - 2 * r_)
            lt = lt * (1 + qb * (np.clip(sy / (st + 1e-4), 1.0, BAND_GAIN_MAX) - 1)); st = np.sqrt(_box_np(lt * lt, 3) + 1e-8)
            f = ly + ak * (lt - ly)
            f = f * np.clip(((1 - ak) * sy + ak * st) / (np.sqrt(_box_np(f * f, 3) + 1e-8) + 1e-4), 1.0, BAND_GAIN_MAX)
        else:
            f = ly + ak * (lt - ly)
        g = f if g is None else f + cv2.resize(g, (w_, h_), interpolation=cv2.INTER_LINEAR)
    return g

def remap_thermal_np(T, Y, wh):
    # numpy version of remap_thermal; wh = estimation size (w, h)
    Ts = cv2.resize(T, wh, interpolation=cv2.INTER_AREA); Ys = cv2.resize(Y, wh, interpolation=cv2.INTER_AREA)
    mT, mY = _box_np(Ts, REMAP_RT), _box_np(Ys, REMAP_R)
    sT = np.sqrt(np.maximum(_box_np(Ts * Ts, REMAP_RT) - mT * mT, 0) + 1e-8)
    sY = np.sqrt(np.maximum(_box_np(Ys * Ys, REMAP_R) - mY * mY, 0) + 1e-8)
    g = np.clip(np.maximum(sY, REMAP_STD) / (sT + 1e-3), 1 / REMAP_GMAX, REMAP_GMAX)
    up = lambda z: cv2.resize(z.astype(np.float32), (T.shape[1], T.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(up(mY) + up(g) * (T - up(mT)), 0, 1).astype(np.float32)

def gate_blend_np(A, B, mu):
    # numpy version of gate_blend (multi-scale blend A -> B with weight mu, all (h, w))
    n = GATE_LEVELS + max(0, int(round(np.log2(max(A.shape[1] / EW, 1.0)))))
    LA, LB, G = lap_pyr_np(A, n), lap_pyr_np(B, n), [mu.astype(np.float32)]
    for _ in range(n - 1): G.append(cv2.resize(G[-1], ((G[-1].shape[1] + 1) // 2, (G[-1].shape[0] + 1) // 2), interpolation=cv2.INTER_AREA))
    out = None
    for j in range(n - 1, -1, -1):
        f = LA[j] + G[j] * (LB[j] - LA[j])
        out = f if out is None else f + cv2.resize(out, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
    return out

def compose_np(Kf, Lf, b, rgb, Th, a, trust=None, fuse=True, exposure=None):
    # numpy version of compose. Kf (h, w, 3), Lf (h, w), b (3,), rgb (h, w, 3), Th (h, w) normalised thermal,
    # a (he, we, nb [+1]) band shares [+ density m], trust (he, we) or None
    exposure = EXPOSURE_MODE if exposure is None else exposure
    h, w = rgb.shape[:2]; Kf = np.minimum(Kf, K_MAX)
    jf = lambda K_, b_: np.maximum(K_ * rgb - K_ + b_, 0) * Lf[..., None]
    J0 = jf(Kf, b); s = 1.0
    if exposure == 'natural': s = min(1.0, NATURAL_MAX_GAIN * float(gray_np(rgb).mean()) / (float(gray_np(J0).mean()) + 1e-4))
    J = np.clip(J0 * s, 0, 1).astype(np.float32)
    if not fuse: return J, J
    nb = NB_BANDS; ab = np.ascontiguousarray(a[..., :nb])
    if a.shape[2] <= nb or not DENSITY_GATE:
        Y = gray_np(J); return J, np.clip(J + (fuse_luma_np(Y, Th, ab, trust) - Y)[..., None], 0, 1)
    m = a[..., nb] * (trust if trust is not None else 1.0)
    mu = cv2.resize(np.ascontiguousarray(m, dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    kb = 1 - DEHAZE_BACKOFF * mu
    Jf = np.clip(jf(1 + (Kf - 1) * kb, 1 + (b - 1) * kb) * s, 0, 1).astype(np.float32)
    Y = gray_np(Jf); Yp = fuse_luma_np(Y, Th, ab, trust)
    Yo = gate_blend_np(Yp, remap_thermal_np(Th, Y, (a.shape[1], a.shape[0])), mu[..., 0])
    return J, np.clip(Yo[..., None] + (Jf - Y[..., None]) * (1 - CHROMA_FADE * mu), 0, 1).astype(np.float32)

def hot_mask_np(ir_u8, state=None):
    # objects much warmer than their surroundings (white-hot thermal), small blobs, smoothed over time
    h, w = ir_u8.shape[:2]; ws = 320; hs = max(8, round(h * ws / w))
    t = cv2.resize(ir_u8, (ws, hs), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(t, [1, 99.5]); t = np.clip((t - lo) / (hi - lo + 1e-6), 0, 1)
    m = (((t - cv2.GaussianBlur(t, (0, 0), HOT_SIGMA)) > HOT_DELTA) & (t > HOT_MIN_LEVEL)).astype(np.float32)
    if state is not None:
        p = state.get('hot')
        if p is not None and p.shape == m.shape: m = HOT_EMA * m + (1 - HOT_EMA) * p
        state['hot'] = m
    mb = (m > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mb, connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]; keep = (area >= HOT_MIN_PX) & (area <= HOT_MAX_FRAC * mb.size); keep[0] = False
    return cv2.resize(keep[lab].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

def hot_highlight_np(bgr, ir_u8, state=None):
    m = hot_mask_np(ir_u8, state)
    if not m.any(): return bgr
    out = bgr.copy(); sel = m > 0; col = np.array(HOT_COLOR, np.float32)
    out[sel] = (out[sel] * (1 - HOT_ALPHA) + col * HOT_ALPHA).astype(np.uint8)
    k = max(3, (bgr.shape[1] // 400) * 2 + 1)
    out[(cv2.dilate(m, np.ones((k, k), np.uint8)) - m) > 0] = HOT_COLOR
    return out
def register(t, An):
    if An is None: return t
    h, w = t.shape[:2]; S = np.diag([w, h, 1.0])
    M = (S @ np.vstack([An, [0, 0, 1]]) @ np.linalg.inv(S))[:2].astype(np.float32)
    return cv2.warpAffine(t, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

st = {}
TT = {}                                     # ms per stage of the last frame: pre (resize, trust, stretch), infer (onnx), fuse (upsampling, J, fusion, highlight)
def enhance(f, t):
    t0 = time.perf_counter()
    h, w = f.shape[:2]
    rgb = np.ascontiguousarray(f[..., ::-1]).astype(np.float32) / 255
    if args.denoise > 0 and 'prev' in st and st['prev'].shape == rgb.shape:
        a = args.denoise * np.exp(-np.abs(rgb - st['prev']).mean(2, keepdims=True) / 0.02)
        rgb = rgb + a * (st['prev'] - rgb)
    st['prev'] = rgb
    rgb_s = cv2.resize(rgb, (EW, EH), interpolation=cv2.INTER_AREA)
    irf = t.astype(np.float32) / 255
    ir_s = cv2.resize(irf, (EW, EH), interpolation=cv2.INTER_AREA)
    trust = thermal_trust_np(ir_s, (EW, EH))                              # before the stretch
    if 'trust' in st: trust = args.ema * trust + (1 - args.ema) * st['trust']
    st['trust'] = trust
    q = np.percentile(ir_s, [1, 99])
    if 'q' in st: q = args.ema * q + (1 - args.ema) * st['q']
    nrm = lambda z: np.clip((z - q[0]) / (q[1] - q[0] + 1e-6), 0, 1)
    ir_s, ir_h = nrm(ir_s), nrm(irf)
    t1 = time.perf_counter()
    K, L, wt, b = sess.run(None, {'rgb': np.ascontiguousarray(rgb_s.transpose(2, 0, 1)[None]), 'ir': ir_s[None, None].astype(np.float32)})
    t2 = time.perf_counter()
    K = K[0].transpose(1, 2, 0); L = L[0, 0]; wt = wt[0].transpose(1, 2, 0); b = b[0, :, 0, 0]   # wt = [thermal share per band, density m]
    if 'K' in st:
        e = args.ema; K, L, wt, b = e * K + (1 - e) * st['K'], e * L + (1 - e) * st['L'], e * wt + (1 - e) * st['w'], e * b + (1 - e) * st['b']
    st.update(q=q, K=K, L=L, w=wt, b=b)
    if SKY_PROTECT > 0: K = 1 + (K - 1) * (1 - sky_guard_np(rgb_s))[..., None]
    up = lambda z: cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR)
    Kf = cv2.resize(K, (w, h)) if args.no_guided else np.clip(guided(K, gray(rgb_s), gray(rgb)), K.min(), K.max())
    J, F_ = compose_np(Kf, up(L), b, rgb, ir_h.astype(np.float32), wt, trust, fuse=not args.rgb_only)
    out = np.ascontiguousarray((F_ * 255).astype(np.uint8)[..., ::-1])
    out = hot_highlight_np(out, t, st) if HOT_HIGHLIGHT else out
    t3 = time.perf_counter(); TT.update(pre=(t1 - t0) * 1e3, infer=(t2 - t1) * 1e3, fuse=(t3 - t2) * 1e3)
    return out

src = lambda s: int(s) if s.isdigit() else s

class Source:
    # Reader thread. Not real time (file, default): every frame is processed, nothing is dropped.
    # Real time (camera, or a file with --realtime played at its fps): one slot holding the newest frame; a frame that is
    # replaced before the processing took it is DROPPED (counted), exactly what happens with a live camera.
    def __init__(self):
        self.cr, self.ci = cv2.VideoCapture(src(args.rgb)), cv2.VideoCapture(src(args.ir))
        if not self.cr.isOpened() or not self.ci.isOpened(): raise SystemExit(f'cannot open {args.rgb} / {args.ir}')
        self.live = args.rgb.isdigit()
        f = self.cr.get(cv2.CAP_PROP_FPS)
        self.fps = args.fps or (f if f and 1 < f < 240 else 30.0)
        self.rt = self.live or args.realtime
        self.q = queue.Queue(maxsize=4); self.cond = threading.Condition(); self.slot = None; self.done = False
        self.n_read = 0; self.n_drop = 0
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        t0 = time.perf_counter(); i = 0
        while args.max_frames is None or i < args.max_frames:
            if self.rt and not self.live:                      # file played at its frame rate
                d = t0 + i / self.fps - time.perf_counter()
                if d > 0: time.sleep(d)
            ta = time.perf_counter(); ok1, f = self.cr.read(); ok2, t = self.ci.read(); tb = time.perf_counter()
            if not (ok1 and ok2): break
            item = dict(i=i, f=f, t=t, t_cap=tb, read_ms=(tb - ta) * 1e3)
            if self.rt:
                with self.cond:
                    if self.slot is not None: self.n_drop += 1         # the previous frame was never processed
                    self.slot = item; self.cond.notify()
            else:
                self.q.put(item)
            i += 1; self.n_read = i
        if self.rt:
            with self.cond: self.done = True; self.cond.notify()
        else:
            self.q.put(None)

    def get(self):
        if not self.rt: return self.q.get()
        with self.cond:
            while self.slot is None and not self.done: self.cond.wait()
            item, self.slot = self.slot, None
            return item

def draw_overlay(img, r, S):
    # drawn on a copy that is only shown (and written with --overlay-file); never on the image used for anything else
    pct = 100 * S.n_drop / max(S.n_read, 1)
    lines = [(f'{r["fps"]:5.1f} FPS (avg {r["fps_avg"]:.1f}) | source {S.fps:.0f} fps' + (' | real time' if S.rt else ' | all frames'), (255, 255, 255)),
             (f'read {r["read_ms"]:.1f}  prep {r["prep_ms"]:.1f}  pre {r["pre_ms"]:.1f}  infer {r["infer_ms"]:.1f}  fuse {r["fuse_ms"]:.1f}  out {r["write_ms"]:.1f} ms', (255, 255, 255)),
             ((f'latency {r["latency_ms"]:.0f} ms' if S.rt else f'frame {r["total_ms"]:.0f} ms') + f' | dropped {S.n_drop} of {S.n_read} ({pct:.1f} %)', (80, 80, 255) if pct > 1 else (120, 255, 120))]
    sc = max(0.4, img.shape[1] / 2200); th = max(1, int(round(sc * 2))); lh = int(30 * sc) + 6
    wbox = min(img.shape[1], max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, sc, th)[0][0] for l, _ in lines) + 16)
    roi = img[:lh * len(lines) + 10, :wbox]; roi[:] = (roi * 0.35).astype(np.uint8)
    for k, (l, col) in enumerate(lines):
        cv2.putText(img, l, (8, lh * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)
    return img

def main():
    S = Source()
    print(f'source {S.fps:.1f} fps | ' + ('REAL TIME: frames are dropped when processing is slower' if S.rt else 'all frames processed (add --realtime to simulate a live feed)'))
    wr, rows, last_i, prev_w, t_prev, fps_ema = None, [], -1, None, None, None
    while True:
        item = S.get()
        if item is None: break
        tA = time.perf_counter()
        f, t = item['f'], item['t']; h, w = f.shape[:2]
        if t.ndim == 3: t = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
        t = register(cv2.resize(t, (w, h)), warp); y0, y1 = int(args.crop[0] * h), int(args.crop[1] * h)
        tB = time.perf_counter()
        out = enhance(f[y0:y1], t[y0:y1])
        if args.side: out = np.hstack([f[y0:y1], out])
        tC = time.perf_counter()
        r = dict(frame=item['i'], dropped_before=item['i'] - last_i - 1, read_ms=item['read_ms'], prep_ms=(tB - tA) * 1e3,
                 pre_ms=TT['pre'], infer_ms=TT['infer'], fuse_ms=TT['fuse'])
        prev_r = rows[-1] if rows else dict(r, write_ms=0.0, latency_ms=0.0, fps=0.0, fps_avg=0.0)
        view = draw_overlay(out.copy(), prev_r, S) if args.overlay and (args.show or args.overlay_file) else out
        if args.out:
            wimg = view if args.overlay_file else out
            if wr is None: wr = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'), S.fps, (wimg.shape[1], wimg.shape[0]))
            for _ in range(r['dropped_before'] if prev_w is not None else 0): wr.write(prev_w)   # keep real-time pacing: a dropped frame shows the last output
            wr.write(wimg); prev_w = wimg
        quit_ = False
        if args.show:
            cv2.imshow('enhanced (q to quit)', view)
            quit_ = (cv2.waitKey(1) & 0xFF) == ord('q')
        tD = time.perf_counter()
        r.update(write_ms=(tD - tC) * 1e3, total_ms=(tD - tA) * 1e3, latency_ms=(tD - item['t_cap']) * 1e3, t_done=tD)
        if t_prev is not None:
            fps_now = 1.0 / max(tD - t_prev, 1e-6)
            fps_ema = fps_now if fps_ema is None else 0.9 * fps_ema + 0.1 * fps_now
        t_prev = tD
        r['fps'] = fps_ema or 0.0; r['fps_avg'] = len(rows) / (tD - rows[0]['t_done']) if rows else 0.0
        rows.append(r); last_i = item['i']
        if not args.overlay and len(rows) % 30 == 0:
            print(f'{len(rows)} frames, {r["fps_avg"]:.1f} FPS, dropped {S.n_drop}')
        if quit_: break
    if wr is not None: wr.release()
    if args.show: cv2.destroyAllWindows()
    summary(rows, S)

def summary(rows, S):
    if not rows: print('no frames'); return
    R = rows[args.warmup:] if len(rows) > args.warmup + 5 else rows
    col = lambda k: np.array([r[k] for r in R], np.float64)
    wall = R[-1]['t_done'] - R[0]['t_done']; fps = (len(R) - 1) / wall if wall > 0 else float('nan')
    print('\n==== performance ====')
    print(f'frames: source {S.n_read}, processed {len(rows)}, dropped {S.n_drop} ({100 * S.n_drop / max(S.n_read, 1):.1f} %)'
          + ('' if S.rt else ' (not real time: nothing dropped)'))
    print(f'throughput {fps:.1f} FPS (source {S.fps:.1f} fps) | first {len(rows) - len(R)} frames left out (warm-up)')
    for k in ('read_ms', 'prep_ms', 'pre_ms', 'infer_ms', 'fuse_ms', 'write_ms', 'total_ms') + (('latency_ms',) if S.rt else ()):
        v = col(k); print(f'  {k[:-3]:8s} mean {v.mean():7.1f} ms   p95 {np.percentile(v, 95):7.1f} ms   max {v.max():7.1f} ms')
    if not S.rt: print('  (latency = capture to output is only measured in real-time mode; here frames wait in the read queue)')
    if not S.rt and fps == fps:
        need = 1000 / S.fps; slow = (col('total_ms') > need).mean() * 100
        print(f'budget at {S.fps:.0f} fps = {need:.1f} ms/frame: {slow:.1f} % of frames are slower; live, about '
              f'{max(0.0, 100 * (1 - fps / S.fps)):.1f} % of the frames would be dropped')
    if args.timings:
        keys = [k for k in rows[0] if k != 't_done']
        with open(args.timings, 'w', newline='') as fh:
            w_ = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore'); w_.writeheader()
            for r in rows: w_.writerow({k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in keys})
        print('per-frame timings ->', args.timings)

if __name__ == '__main__': main()
