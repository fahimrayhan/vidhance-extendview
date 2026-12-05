import json, os, time
from pathlib import Path
S = '/tmp/claude-1000/s/366157549128/scratchpad'
os.chdir('/home/marco/Code/Uppsala/VidHance/vidhance-extendview/fusion/methods')
os.environ['WORK'] = S + '/fw'
cells = [''.join(c['source']) for c in json.load(open('final_model.ipynb'))['cells'] if c['cell_type'] == 'code']
cell = lambda m, stop=None: (lambda s: s.split(stop)[0] if stop else s)(next(c for c in cells if m in c))
g = {'__name__': 'nb', 'FULL': False}
for s in (cell('SMOKE = '), cell('def free_drive_cache').replace('MIN_FREE_GB = 0 if SMOKE else 12', 'MIN_FREE_GB = 0').rsplit('\nneed_disk()', 1)[0],
          cell('def registration', stop='\nitems, regs = preflight()'), cell('class FFA('), cell('def dehaze_batch', stop='\ndef train('),
          cell('def candidates(', stop='\nfinal_file =').replace('S, O = 512, 64', 'S, O = (4096 if FULL else 512), 64')):
    exec(s, g)
import numpy as np, cv2, torch
g['TTA'] = False
FINAL = torch.load('/home/marco/final_model_results/final_model.pt', map_location='cpu', weights_only=False); W = FINAL['weights']
NETS = g['NETS'] = {}
for n in ('ffa', 'rfn', 'datfuse'):
    m = g['FFA']() if n == 'ffa' else g['build'](n); m.load_state_dict(FINAL['nets'][n]); NETS[n] = m.eval()
b = Path(S + '/b6/batch_6'); reg = None
def load(fr):
    global reg
    I = cv2.cvtColor(cv2.imread(str(b / 'visible_fog' / (fr + '.png'))), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    G = cv2.cvtColor(cv2.imread(str(b / 'visible_no_fog' / (fr + '.png'))), cv2.COLOR_BGR2RGB)
    T = cv2.imread(str(b / 'infrared' / (fr + '.png')), 0); h, w = I.shape[:2]
    if reg is None: reg = g['registration'](b / 'annotations.json', w, h)
    return I, G, g['register'](T, reg, w, h).astype(np.float32) / 255

print('=== timing, one 1280x1024 frame, CPU threads %d, no flips, 512 tiles' % torch.get_num_threads(), flush=True)
I, G, T = load('0161'); ti, tt = torch.from_numpy(I).permute(2, 0, 1)[None], torch.from_numpy(T)[None, None]
def t(f, k=2):
    f(); r = []
    for _ in range(k): s = time.time(); f(); r.append(time.time() - s)
    return min(r)
x = g['run'](NETS['ffa'], ti, tt, False)
for k, f in {'FFA-Net': lambda: g['run'](NETS['ffa'], ti, tt, False), 'RFN-Nest': lambda: g['run'](NETS['rfn'], x, tt, False),
             'DATFuse': lambda: g['run'](NETS['datfuse'], x, tt, False), 'CLAHE': lambda: g['dehaze_batch']('clahe', ti)}.items():
    print('%-16s %7.2f s' % (k, t(f)), flush=True)
for name, pairs in (('FFA + RFN-Nest', ['ffa+rfn']), ('final model', list(W))):
    print('%-16s %7.2f s per frame' % (name, t(lambda: g['candidates'](I, T, pairs, tta=False))), flush=True)

print('=== banding: 512 tiles vs whole frame, no flips', flush=True)
for fr in ('0261', '0161', '0064', '0001'):
    I, G, T = load(fr)
    for full in (False, True):
        g['FULL'] = full; s = time.time()
        c = g['candidates'](I, T, list(W), tta=False)
        o = {'final': sum(v * c[k] for k, v in W.items()), 'ffa+rfn': c['ffa+rfn']}
        r = ['%s PSNR %.2f SSIM %.4f' % (k, g['psnr'](g['u8'](x), G), g['ssim'](g['u8'](x), G)) for k, x in o.items()]
        print(fr, 'whole frame' if full else '512 tiles  ', ' | '.join(r), '%.0f s' % (time.time() - s), flush=True)
        if fr == '0261': cv2.imwrite('/home/marco/final_model_results/qualitative/test_0261_%s.jpg' % ('whole' if full else 'tiles'), cv2.cvtColor(g['u8'](o['final']), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
print('done', flush=True)
