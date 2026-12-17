"""Runs the selected thermal.ipynb model (FFA-Net + RFN dense+tgrad, with TTA) once on an evaluation batch and keeps
its outputs, so thermal post-processing (strong_thermal.py) can be scored on a CPU without the GPU again.

From the repo root, after thermal.ipynb, with EVAL_DIR the unzipped batch (on the cluster: run_uppmax.sh cache_fused).
Target: visible_no_fog_foglit where the batch has it (batches 9, 10), else visible_no_fog.
Writes WORK/thermal/fused_<variant>_<batch>/ in the format of thermal_post.py (<key>_out/_fog/_gt/_ir.png, 8-bit).
It resumes: frames already written are skipped.
VARIANT=ffa_only keeps the FFA-Net output without RFN (ablation: dehazing + post-processing only).
"""
import json, os, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import thermal_nb

g = thermal_nb.load()
cv2, np, torch, run, npy = g['cv2'], g['np'], g['torch'], g['run'], g['npy']
V = os.environ.get('VARIANT', g['SEL']['variant'])
D = g['OUT'] / ('fused_%s_%s' % (V.replace('+', '_'), g['EVAL_BATCH'])); D.mkdir(exist_ok=True)
items, regs = g['preflight']()
if g["SMOKE"]: items = items[:int(os.environ.get("SMOKE_N", 2))]
multi = len({c for c, *_ in items}) > 1
meta, t0 = {}, time.time()
with torch.no_grad():
    for i, (clip, name, fp, gp, tp, ann) in enumerate(items):
        key = re.sub(r'[^A-Za-z0-9]+', '_', clip + '_' + Path(name).stem if multi else Path(name).stem)
        meta[key] = dict(clip=clip, image=name, target='visible_no_fog_foglit' if (Path(gp).parent.parent / 'visible_no_fog_foglit').exists() else 'visible_no_fog')
        if (D / (key + '_out.png')).exists(): continue
        lit = Path(gp).parent.parent / 'visible_no_fog_foglit' / Path(gp).name      # batches 9 and 10: the target to use
        Ib, Gb, T = cv2.imread(str(fp), 1), cv2.imread(str(lit if lit.exists() else gp), 1), cv2.imread(str(tp), 0)
        h, w = Ib.shape[:2]; T = g['register'](T, regs[ann], w, h)
        I, Tf = cv2.cvtColor(Ib, cv2.COLOR_BGR2RGB).astype(np.float32) / 255, T.astype(np.float32) / 255
        ti, tt = torch.from_numpy(I).permute(2, 0, 1)[None].to(g['DEV']), torch.from_numpy(Tf)[None, None].to(g['DEV'])
        J = run(g['NETS']['ffa'], ti, tt, g['TTA'])
        O = npy(J if V == 'ffa_only' else run(g['RFNS'][V], J, tt, g['TTA']))     # ffa_only: no fusion network
        for suf, z in (('fog', Ib), ('gt', Gb), ('ir', T)): cv2.imwrite(str(D / ('%s_%s.png' % (key, suf))), z)
        cv2.imwrite(str(D / (key + '_out.part.png')), cv2.cvtColor(g['u8'](O), cv2.COLOR_RGB2BGR))
        os.replace(D / (key + '_out.part.png'), D / (key + '_out.png'))
        if (i + 1) % 20 == 0: print('%d / %d  %.0f s' % (i + 1, len(items), time.time() - t0), flush=True)
(D / 'meta.json').write_text(json.dumps(meta, indent=1))
print('cached', len(list(D.glob('*_out.png'))), 'frames in', D)
