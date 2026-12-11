"""VTUAV val with fog calibrated to an evaluation batch, run through the selected thermal.ipynb model and cached for
tune_thermal.py.

Calibration uses only the batch's FOGGY frames (no clear frames, no labels). From each: its haze score (mean dark
channel, haze_score() of combinations.ipynb) and its fog brightness (DCP atmospheric light). Every val frame is paired
with one batch frame (spread over the batch's haze range) and gets the dense fog of thermal.ipynb with that fog
brightness and its thickness scaled until the haze scores agree. So val is as foggy as the batch, frame by frame, and
the batch itself is never used to choose anything.

From the repo root, with EVAL_DIR the unzipped batch (on the cluster: run_uppmax.sh cache_val).
Writes WORK/thermal/val_<batch>/ in the format of thermal_post.py, with meta.json (sequence, fog scale, haze scores).
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import thermal_nb

g = thermal_nb.load()
cv2, np, torch, run, npy, u8 = g['cv2'], g['np'], g['torch'], g['run'], g['npy'], g['u8']
haze_score, fit, apply_fog, fog_params, SEED = g['haze_score'], g['fit'], g['apply_fog'], g['fog_params'], g['SEED']
V = os.environ.get('VARIANT', g['SEL']['variant'])
PER_SEQ = int(os.environ.get('VAL_PER_SEQ', 1 if g['SMOKE'] else 8))
D = g['OUT'] / ('val_%s' % g['EVAL_BATCH']); D.mkdir(exist_ok=True)

# 1. the batch's haze and fog brightness, from its foggy frames only
def airlight(bgr):
    img = bgr.astype(np.float32) / 255; dark = cv2.erode(img.min(2), np.ones((15, 15), np.uint8))
    n = max(int(dark.size * .001), 1); return float(img.reshape(-1, 3)[np.argpartition(dark.ravel(), -n)[-n:]].mean())


items, _ = g['preflight']()
HA = np.array([(haze_score(b), airlight(b)) for b in (cv2.imread(str(fp)) for _, _, fp, *_ in items)])
H, A = HA[:, 0], HA[:, 1]
print('%s haze score: median %.3f  10-90%% %.3f-%.3f;  fog brightness median %.3f' % (g['EVAL_BATCH'], np.median(H), *np.percentile(H, [10, 90]), np.median(A)), flush=True)

# 2. val frames, each with a target haze from that distribution
frames = []
for s in g['SPLIT']['val']:
    fs = sorted(s.glob('*_rgb.*'))
    frames += [(s.name, j, f) for j, f in enumerate(fs[::max(1, len(fs) // PER_SEQ)][:PER_SEQ])]
q = (np.random.default_rng(SEED).permutation(len(frames)) + .5) / len(frames)
pick = np.argsort(H)[(q * len(H)).astype(int)]                     # batch frames at those haze quantiles
targets = list(zip(H[pick], A[pick]))


def calibrated(rgb, ir, p, seed, target):
    """Fog thickness scale (bisection on log scale) that gives the target haze score; same sensor noise every try."""
    lo, hi = np.log(.02), np.log(20.)
    for _ in range(22):
        m = (lo + hi) / 2; I = apply_fog(rgb, ir, p, np.random.default_rng(seed), np.exp(m))[0]
        if haze_score(cv2.cvtColor(u8(I), cv2.COLOR_RGB2BGR)) < target: lo = m
        else: hi = m
    return np.exp((lo + hi) / 2)


meta = json.loads((D / 'meta.json').read_text()) if (D / 'meta.json').exists() else {}
t0 = time.time()
with torch.no_grad():
    for i, ((seq, j, f), (target, a_target)) in enumerate(zip(frames, targets)):
        key = '%s_%02d' % (seq, j)
        if key in meta and (D / (key + '_out.png')).exists(): continue
        rgb = fit(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)); ir = cv2.resize(cv2.imread(str(f).replace('_rgb', '_ir'), 0), rgb.shape[1::-1])
        r = np.random.default_rng([SEED, j, sum(map(ord, seq)), 7]); p = fog_params(*rgb.shape[:2], r, True, .8)
        J0 = np.clip((rgb.astype(np.float32) / 255) ** p['gamma'] * p['expo'], 0, 1)     # as apply_fog: airlight = p95(J) * a
        p['a'] = a_target / max(float(np.percentile(J0, 95)), 1e-3)
        seed = [SEED, j, sum(map(ord, seq)), 8]; scale = calibrated(rgb, ir, p, seed, target)
        I, T, J, _ = apply_fog(rgb, ir, p, np.random.default_rng(seed), scale)
        ti, tt = torch.from_numpy(I).permute(2, 0, 1)[None].to(g['DEV']), torch.from_numpy(T)[None, None].to(g['DEV'])
        O = npy(run(g['RFNS'][V], run(g['NETS']['ffa'], ti, tt, g['TTA']), tt, g['TTA']))
        for suf, z in (('fog', I), ('gt', J), ('out', O)): cv2.imwrite(str(D / ('%s_%s.png' % (key, suf))), cv2.cvtColor(u8(z), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(D / (key + '_ir.png')), u8(T))
        meta[key] = dict(seq=seq, image=f.name, fog_scale=float(scale), beta=float(p['beta'] * scale), haze_target=float(target), airlight=float(a_target),
                         haze=haze_score(cv2.cvtColor(u8(I), cv2.COLOR_RGB2BGR)))
        (D / 'meta.json').write_text(json.dumps(meta, indent=1))
        if (i + 1) % 10 == 0: print('%d / %d  %.0f s' % (i + 1, len(frames), time.time() - t0), flush=True)

h = np.array([m['haze'] for m in meta.values()]); e = np.abs(h - np.array([m['haze_target'] for m in meta.values()]))
print('val haze score: median %.3f  10-90%% %.3f-%.3f  (|target - reached| median %.3f, max %.3f)' % (np.median(h), *np.percentile(h, [10, 90]), np.median(e), e.max()))
print('cached', len(meta), 'val frames from', len({m['seq'] for m in meta.values()}), 'sequences in', D)
