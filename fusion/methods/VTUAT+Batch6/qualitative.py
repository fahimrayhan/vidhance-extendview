"""Qualitative batch 6 results of final_model.ipynb: comparison stills and a side-by-side video.

Reuses the model code of final_model.ipynb (it must be in the same folder) and the trained final_model.pt.

  python qualitative.py --batch <folder with visible_fog/> --model <final_model.pt> --out <folder> --mode stills --frames 1,59
  python qualitative.py --batch ... --model ... --out ... --mode video          # all frames, resumable

stills: per frame a 3 x 2 grid  (foggy | infrared | clear target / final | ffa+rfn | final with flat thermal)
        and the full-resolution outputs as PNG.
video:  foggy | infrared | clear target | final | ffa+rfn, 10 fps, frames kept as JPG so a stopped run resumes.
PSNR / SSIM on the panels are against the clear target (RGB, as in batch_6_summary.csv).
"""
import argparse, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--batch', required=True)
ap.add_argument('--model', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--mode', choices=['stills', 'video'], required=True)
ap.add_argument('--frames', default='all', help='comma-separated frame numbers, or all')
ap.add_argument('--no-tta', action='store_true', help='skip flip averaging (about 4x faster, slightly different output)')
ap.add_argument('--fps', type=int, default=10)
a = ap.parse_args()

HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                                   # the notebook finds _vendor from the working folder
out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
os.environ['WORK'] = str(out / '_work')                          # the setup cell creates it; nothing is trained here

# ---- notebook code: only the definitions, no training, sampling or scoring ----
cells = [''.join(c['source']) for c in json.load(open(HERE / 'final_model.ipynb'))['cells'] if c['cell_type'] == 'code']
def cell(marker, stop=None):
    s = next(c for c in cells if marker in c)
    return s.split(stop)[0] if stop else s
g = {'__name__': 'final_model'}
for src in (cell('SMOKE = '),
            cell('def free_drive_cache', stop=None).replace('MIN_FREE_GB = 0 if SMOKE else 12', 'MIN_FREE_GB = 0').rsplit('\nneed_disk()', 1)[0],
            cell('def registration', stop='\nitems, regs = preflight()'),
            cell('class FFA('),
            cell('def dehaze_batch', stop='\ndef train('),
            cell('def candidates(', stop='\nfinal_file =')):
    exec(src, g)
if a.no_tta: g['TTA'] = False
import numpy as np, cv2, torch
DEV = g['DEV']

FINAL = torch.load(a.model, map_location='cpu', weights_only=False)        # our own file
W = FINAL['weights']; PAIRS = list(dict.fromkeys([*W, 'ffa+rfn']))
NETS = g['NETS'] = {}
for n in sorted({p.split('+')[0] for p in PAIRS} | {p.split('+')[1] for p in PAIRS}):
    if n in ('none', 'clahe', 'dcp'): continue
    net = g['FFA']() if n == 'ffa' else g['AOD']() if n == 'aod' else g['build'](n)   # weights come from final_model.pt
    net.load_state_dict(FINAL['nets'][n]); NETS[n] = net.to(DEV).eval()
print('device', DEV, '| final =', {k: round(v, 3) for k, v in W.items()}, '| TTA', g['TTA'], flush=True)

root = next(p.parent for p in Path(a.batch).resolve().rglob('visible_fog') if '__MACOSX' not in str(p))
names = sorted(f.name for f in (root / 'visible_fog').glob('*.png') if not f.name.startswith('._'))
if a.frames != 'all':
    want = {int(x) for x in a.frames.split(',')}; names = [n for n in names if int(Path(n).stem) in want]
    assert names, 'none of the frames %s found in %s' % (a.frames, root / 'visible_fog')
reg = None

def label(img, lines):
    img = img.copy(); s = img.shape[1] / 1280                       # text size follows the panel width
    fs, th, lh = 1.2 * s, max(1, round(2 * s)), round(44 * s)
    wbox = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0] for t in lines) + round(20 * s)
    img[:lh * len(lines) + round(12 * s), :wbox] //= 3
    for i, t in enumerate(lines):
        cv2.putText(img, t, (round(10 * s), round((i + 1) * lh - 8 * s)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return img

def frame(name, ablate):
    global reg
    I, G, T = (cv2.imread(str(root / d / name), f) for d, f in (('visible_fog', 1), ('visible_no_fog', 1), ('infrared', 0)))
    if I is None or G is None or T is None: raise IOError('unreadable frame %s' % name)
    h, w = I.shape[:2]
    if reg is None: reg = g['registration'](root / 'annotations.json', w, h)
    T = g['register'](T, reg, w, h)
    Tf = T.astype(np.float32) / 255; If = cv2.cvtColor(I, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    r = g['candidates'](If, Tf, PAIRS, ablate=ablate); c, ab = r if ablate else (r, None)
    mix = lambda d: sum(v * d[k] for k, v in W.items())
    u8 = lambda x: cv2.cvtColor(g['u8'](x), cv2.COLOR_RGB2BGR)
    o = {'final': u8(mix(c)), 'ffa+rfn': u8(c['ffa+rfn'])}
    if ablate: o['flat'] = u8(mix(ab))
    return I, G, cv2.cvtColor(T, cv2.COLOR_GRAY2BGR), o

def score(x, G):
    rgb = lambda z: cv2.cvtColor(z, cv2.COLOR_BGR2RGB)
    return 'PSNR %.2f  SSIM %.3f' % (g['psnr'](rgb(x), rgb(G)), g['ssim'](rgb(x), rgb(G)))

t0 = time.time()
if a.mode == 'stills':
    for k, name in enumerate(names):
        I, G, T, o = frame(name, ablate=True); n = Path(name).stem; sec = (int(n) - 1) / a.fps
        top = [label(I, ['Foggy input', score(I, G)]), label(T, ['Infrared (registered)']), label(G, ['Clear target'])]
        bot = [label(o['final'], ['Final model', score(o['final'], G)]), label(o['ffa+rfn'], ['FFA-Net + RFN-Nest', score(o['ffa+rfn'], G)]),
               label(o['flat'], ['Final, flat thermal', score(o['flat'], G)])]
        grid = np.vstack([np.hstack(top), np.hstack(bot)])
        grid = cv2.resize(grid, None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA)
        cv2.putText(grid, 'batch 6, frame %s (t = %.1f s)' % (n, sec), (12, grid.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / ('frame_%s_grid.jpg' % n)), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        for key, img in o.items(): cv2.imwrite(str(out / ('frame_%s_%s.png' % (n, key.replace('+', '_')))), img)
        print('%d/%d frame %s  %.0f s' % (k + 1, len(names), n, time.time() - t0), flush=True)
else:
    fd = out / 'frames'; fd.mkdir(exist_ok=True); done = 0
    for k, name in enumerate(names):
        n = Path(name).stem; f = fd / (n + '.jpg')
        if f.exists(): continue
        I, G, T, o = frame(name, ablate=False)
        p = [label(I, ['Foggy input', 't = %.1f s' % ((int(n) - 1) / a.fps)]), label(T, ['Infrared']), label(G, ['Clear target']),
             label(o['final'], ['Final model', score(o['final'], G)]), label(o['ffa+rfn'], ['FFA-Net + RFN-Nest', score(o['ffa+rfn'], G)])]
        row = np.hstack([cv2.resize(x, (640, 512), interpolation=cv2.INTER_AREA) for x in p])
        cv2.imwrite(str(f) + '.tmp.jpg', row, [cv2.IMWRITE_JPEG_QUALITY, 92]); os.replace(str(f) + '.tmp.jpg', f); done += 1
        if done % 10 == 0: print('%d/%d frames  %.0f s' % (k + 1, len(names), time.time() - t0), flush=True)
    files = sorted(fd.glob('*.jpg'))
    assert len(files) == len(names), '%d of %d frames made' % (len(files), len(names))
    mp4 = out / 'batch_6_comparison.mp4'
    try:
        import imageio_ffmpeg, subprocess
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-pattern_type', 'glob', '-i', str(fd / '*.jpg'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(mp4)], check=True)
    except ImportError:                                          # plays in VLC, not in every browser
        h, w = cv2.imread(str(files[0])).shape[:2]; v = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (w, h))
        for f in files: v.write(cv2.imread(str(f)))
        v.release()
    print('video:', mp4, flush=True)
print('done in %.0f s' % (time.time() - t0))
