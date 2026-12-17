"""Every RFN variant of thermal.ipynb on the same calibrated VTUAV val frames, for select_variant.py. GPU.

thermal.ipynb chose its variant (base, dense, dense+tgrad, dense+tgrad_hi) by PSNR + 20 SSIM against the clear visible
frame, which by construction penalises any thermal content. select_variant.py chooses again with the constrained
Q_T rules of tune_thermal.py; this script gives it the outputs.

Input: the cache of cache_val.py (WORK/thermal/val_<batch>/). Its foggy, thermal and clear frames are reused as they
are (8-bit PNG), so all variants see exactly the same input, including the one cache_val.py already ran.
Writes WORK/thermal/val_<batch>_variants/<variant>/ in the format of thermal_post.py: <key>_out.png is new,
<key>_fog/_gt/_ir.png and meta.json are links to the val cache. Resumes: frames already written are skipped.

VARIANTS=ffa_only (comma list) also gives the FFA-Net output without RFN, for the ablation of the fusion network.
From the repo root, with EVAL_DIR the batch (only its name is used): run_uppmax.sh cache_val_variants
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import thermal_nb
import thermal_post as tp

g = thermal_nb.load()
cv2, np, torch, run, npy = g['cv2'], g['np'], g['torch'], g['run'], g['npy']
SRC = g['OUT'] / ('val_%s' % g['EVAL_BATCH'])
DST = g['OUT'] / ('val_%s_variants' % g['EVAL_BATCH'])
keys = tp.keys(SRC)
if not keys: raise SystemExit('no val cache in %s: run cache_val first' % SRC)
VARIANTS = [v for v in os.environ.get('VARIANTS', ','.join(g['RFNS'])).split(',') if v]
print('%d val frames from %s; variants %s -> %s' % (len(keys), SRC, VARIANTS, DST), flush=True)

t0 = time.time()
with torch.no_grad():
    for v in VARIANTS:
        D = DST / v.replace('+', '_'); D.mkdir(parents=True, exist_ok=True)
        for f in [SRC / 'meta.json'] + [SRC / ('%s_%s.png' % (k, s)) for k in keys for s in ('fog', 'gt', 'ir')]:
            if f.exists() and not (D / f.name).exists(): os.symlink(f, D / f.name)
        for i, k in enumerate(keys):
            if (D / (k + '_out.png')).exists(): continue
            I = cv2.cvtColor(cv2.imread(str(SRC / (k + '_fog.png'))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            T = cv2.imread(str(SRC / (k + '_ir.png')), 0).astype(np.float32) / 255
            ti, tt = torch.from_numpy(I).permute(2, 0, 1)[None].to(g['DEV']), torch.from_numpy(T)[None, None].to(g['DEV'])
            J = run(g['NETS']['ffa'], ti, tt, g['TTA'])
            O = npy(J if v == 'ffa_only' else run(g['RFNS'][v], J, tt, g['TTA']))     # ffa_only: no fusion network
            cv2.imwrite(str(D / (k + '_out.part.png')), cv2.cvtColor(g['u8'](O), cv2.COLOR_RGB2BGR))
            os.replace(D / (k + '_out.part.png'), D / (k + '_out.png'))
        print('%-16s %d frames  %.0f s' % (v, len(keys), time.time() - t0), flush=True)
vj = DST / 'variants.json'; known = json.loads(vj.read_text()) if vj.exists() else {}      # a later run adds, never drops
known.update({v: 'none (FFA-Net only)' if v == 'ffa_only' else str(g['rfn_file'](v)) for v in VARIANTS})
vj.write_text(json.dumps(known, indent=1))
print('done ->', DST)
