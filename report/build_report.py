"""Builds REPORT.pdf, REPORT_data.pdf and the figures in report/fig from the results below out/ (needs
reportlab; --pages needs pymupdf).

    python report/build_report.py               # charts, picture figures and the two PDFs
    python report/build_report.py --examples    # also renders the example pictures of Figure 2 again (needs the GPU)
    python report/build_report.py --pages       # also writes page previews to out/report_pages, to check the layout

Numbers are read from out/bench/<run>/.../metrics.json and from the tables that edges.py, scorecard.py, detect.py and
video.py wrote to out/bench/*.json. The picture figures are cut from the sheets that crops.py, look.py, scorecard.py and
detect.py wrote to out/look and from the videos in out/video/batch_10.
Sections 7 to 10 also read out/onnx (export_onnx.py) and the fit of prepare_stf.py in data/public/stf.
Numbers that only exist in a log (real drone fog, thermal swap tests) are constants here.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
O, LOOK, FIG, OUT, OUT_B = Path('out/bench'), Path('out/look'), HERE / 'fig', Path('REPORT.pdf'), Path('REPORT_data.pdf')
VIDEO, CLIPS = Path('out/video/batch_10'), Path('data/batch_10')
FONT_DIR = Path('/usr/share/fonts/truetype/liberation')
for f in FONT_DIR.glob('LiberationSans-*.ttf'):
    font_manager.fontManager.addfont(str(f))

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': 8.5, 'text.color': INK, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK, 'axes.edgecolor': AXIS, 'axes.linewidth': .6,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'axes.grid': True, 'axes.grid.axis': 'x', 'grid.color': GRID,
    'grid.linewidth': .6, 'axes.axisbelow': True, 'figure.dpi': 100, 'savefig.dpi': 300, 'legend.frameon': False,
})

# ---------------------------------------------------------------- the runs of the report
SETS = dict(natural='rw2ah', video='revide', night='nighthaze', ihaze='ihaze', ohaze='ohaze', nhhaze='nhhaze', dense='densehaze', hdnh='hdnh',
            ntire='ntire24')                                    # the nine real haze tests
START, REC, RECD, V1N, MIX = ('final_v1/A_fusion/naf_none', 'real_v1w/A_fusion/naf_none', 'real_v1w/A_fusion/naf_dual', 'real_v1nw/A_fusion/naf_dual',
                              'real_mix1/A_fusion/naf_dual')
V1_RUNS = [('v1 only, RGB', START), ('v1 only, thermal encoder', 'pre_v1/A_fusion/naf_dual'),
           ('v1 + all real pairs (natural and haze machine)', MIX), ('v1 + natural pairs, thermal encoder', RECD),
           ('v1 + natural pairs, RGB only', REC), ('v1n (sensor noise) + natural pairs', V1N)]
ARCH_RUNS = [('AOD-Net', '1.8 k', 'arch_v1w/B_arch/aod_rgb'), ('Small physics-based network', '43 k', 'arch_v1w/B_arch/tinyphys_rgb'),
             ('FFA-Net', '0.85 M', 'arch_v1w/B_arch/ffa_rgb'), ('Residual U-Net', '9.6 M', 'arch_v1w/B_arch/res_rgb'), ('NAF U-Net', '4.0 M', REC)]
# thermal swap tests (score.py --ir other, irval.py): model, test, PSNR with the correct thermal frame, with another picture's, with a flat one
THERMAL = [('v1 only, thermal encoder', 'batch_9 subset', 24.45, 24.14, 24.37),
           ('v1 only, thermal encoder', 'Public pairs with v1 fog, 44 unseen scenes', 33.80, 33.71, 32.35),
           ('v1 + natural pairs, thermal encoder', 'Public pairs with v1 fog, 42 unseen scenes', 33.21, 32.98, 32.91),
           ('Transformer, v1 + natural pairs', 'batch_9 subset', 24.28, 24.24, 24.15)]
# the fusion losses, second stages of RECD: label, run, share of the thermal targets shown on the 23 real drone fog frames in % (look.py)
VARIANTS = [('Plain dehazer', 'real_v1w', 6), ('Edge loss: thermal edges + colour term', 'fuse_gmaxc30', 18), ('Edge loss + haze gate', 'fuse_gmaxch30', 8),
            ('Thermal detail', 'fuse_detail', 24), ('Thermal detail + haze gate', 'fuse_detailh', 12), ('Target loss', 'fuse_target', 31)]
# the scorecard: label of scorecard.py, label here, kind, run, real drone fog targets shown in %
SC = [('U-Net, plain', 'Plain dehazer', 'ref', RECD, 6),
      ('U-Net, edge loss', 'Edge loss', 'unet', 'fuse_gmaxc30/A_fusion/naf_dual', 18),
      ('U-Net, edge loss + haze gate', 'Edge loss + haze gate', 'unet', 'fuse_gmaxch30/A_fusion/naf_dual', 8),
      ('U-Net, thermal detail', 'Thermal detail', 'unet', 'fuse_detail/A_fusion/naf_dual', 24),
      ('U-Net, detail + haze gate', 'Thermal detail + haze gate', 'unet', 'fuse_detailh/A_fusion/naf_dual', 12),
      ('U-Net, target loss', 'Target loss', 'unet', 'fuse_target/A_fusion/naf_dual', 31),
      ('U-Net, plain + laplacian_pyramid', 'Plain dehazer + Laplacian pyramid', 'classic', None, 39),
      ('transformer, plain', 'Transformer, plain', 'tf', 'tf_v1w/C_transformer/iassf', 6),
      ('transformer, edge loss', 'Transformer, edge loss', 'tf', 'tf_gmaxc30/C_transformer/iassf', 21),
      ('transformer, target loss', 'Transformer, target loss', 'tf', 'tf_target/C_transformer/iassf', 21)]
# U-Net against transformer, trained the same way: label, U-Net run, transformer run; real drone fog targets shown in %
TF = [('Plain dehazer', RECD, 'tf_v1w/C_transformer/iassf'), ('Edge loss', 'fuse_gmaxc30/A_fusion/naf_dual', 'tf_gmaxc30/C_transformer/iassf'),
      ('Target loss', 'fuse_target/A_fusion/naf_dual', 'tf_target/C_transformer/iassf')]
TF_FOG = [(6, 6), (18, 21), (31, 21)]
# fine-tuning on the renders: four kinds of model, each as a second stage without batch_9, with batch_9 in the mix, on batch_9 alone
FT = [('Plain dehazer, RGB only', ['ft_ctl_plain/A_fusion/naf_none', 'ft_mix_plain/A_fusion/naf_none', 'ft_b9_plain/A_fusion/naf_none']),
      ('Plain dehazer, thermal encoder', ['ft_ctl_plain/A_fusion/naf_dual', 'ft_mix_plain/A_fusion/naf_dual', 'ft_b9_plain/A_fusion/naf_dual']),
      ('Edge loss', ['fuse_gmaxc30/A_fusion/naf_dual', 'ft_mix_gmaxc30/A_fusion/naf_dual', 'ft_b9_gmaxc30/A_fusion/naf_dual']),
      ('Target loss', ['fuse_target/A_fusion/naf_dual', 'ft_mix_target/A_fusion/naf_dual', 'ft_b9_target/A_fusion/naf_dual'])]
FT_DATA = ['No Blender data', '+ batch_9 in the mix', 'batch_9 only']
FT_FOG = [[6, 6, 7], [6, 6, 7], [18, 16, 11], [31, 31, 29]]
IASSF_PAPER, IASSF_CODE = 'https://arxiv.org/abs/2411.12586', 'https://github.com/fangjiaqi0909/IASSF'
# traditional fusion on the output of the plain dehazer (edges.py --classic on every second still of the subset, out/bench/edges_valid.json):
# name in that file, label, how it fuses, thermal targets shown on the 23 real drone fog frames in % (look.py)
CLASSIC = [('thermal_masked_gain', 'Thermal-masked gain', 'Brightens the visible frame where the thermal frame is above a threshold', 13),
           ('guided_filter_fusion', 'Guided filter fusion', 'Base and detail layers, mixed by saliency maps smoothed with a guided filter', 36),
           ('dtcwt', 'Complex wavelet (DTCWT)', 'Wavelet bands: the larger coefficient wins, the base is a weighted mean', 36),
           ('laplacian_pyramid', 'Laplacian pyramid', 'Five bands of detail: each from the frame with more local detail; base 0.6 / 0.4', 39),
           ('saliency_weighted', 'Saliency-weighted mean', 'Weighted mean of the two frames, weights from how far a pixel is from the rest of its frame', 33),
           ('gtf', 'Gradient transfer (GTF)', 'Brightness of the thermal frame with the gradients of the visible frame', 28)]
RW2AH_GITHUB, RW2AH_COPY = 'https://github.com/fiwy0527/AAAI25_SGDN', 'https://huggingface.co/datasets/klay11/dehazing-realworld-resideout'


# ---------------------------------------------------------------- numbers
def js(p):
    return json.loads(p.read_text()) if p.exists() else None


def real(run, key, field='psnr'):
    return js(O / run / ('real_%s_test' % SETS[key]) / 'metrics.json')[field]


def final(run):
    """(psnr, ssim) on the 1,220 held-back stills."""
    m = js(O / run / 'final' / 'metrics.json') or js(O / run / 'metrics.json')
    assert m['n_test'] == 1220, run
    return m['psnr'], m['ssim']


def gain(run):
    """Mean PSNR gain over the hazy input on the nine real haze tests."""
    return float(np.mean([real(run, k) - real(REC, k, 'psnr_hazy') for k in SETS]))


def synthetic(run):
    """PSNR on 289 LLVIP test frames with v1 fog (prepare_public.py --only llvip_test, score.py --tag llvip_v1)."""
    return js(O / run / 'llvip_v1/metrics.json')['psnr']


def held_out_pairs():
    """{run: PSNR} on the 120 public pairs with v1 fog that are held out of training (irval.py, out/bench/synth_heldout.log)."""
    import re
    return {m[1]: float(m[2]) for m in re.finditer(r'fog v1\s+(\S+)\s+hazy \S+ \| real ([\d.]+)/', (O / 'synth_heldout.log').read_text())}


def rank_corr(a, b):
    """Spearman rank correlation, ties get their mean rank."""
    def ranks(v):
        v = np.asarray(v, float); o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(len(v))
        return np.array([r[v == x].mean() for x in v])
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def edge_tables():
    """Rows of edges.py by run: on the 244 stills of the subset, on the 1,220 held-back stills, the transformer and fine-tuning runs."""
    sub, fin = {}, {}
    for f in ('edges_fuse1', 'edges_fuse2', 'edges_studyA', 'edges_studyA2'):
        sub.update(js(O / (f + '.json'))['table'])
    for f in ('edges_final', 'edges_final2', 'edges_final3'):
        fin.update(js(O / (f + '.json'))['table'])
    return sub, fin, js(O / 'edges_tf.json')['table'], js(O / 'edges_ft.json')['table']


def _boot(per, n=4000):
    """Mean of the per-image differences and its 95 % interval, resampling whole groups: per = [(sum, count)] by group."""
    per, rng = np.array(per), np.random.default_rng(0)
    boot = [x[:, 0].sum() / x[:, 1].sum() for x in (per[rng.integers(0, len(per), len(per))] for _ in range(n))]
    return (per[:, 0].sum() / per[:, 1].sum(), *np.percentile(boot, [2.5, 97.5]))


def paired(run, control):
    """Natural haze: PSNR difference run - control over the same images, resampling whole webcam views."""
    load = lambda r: {x['image']: (x['group'], float(x['psnr_real'])) for x in csv.DictReader((O / r / 'real_rw2ah_test/per_image.csv').open())}
    a, c, views = load(run), load(control), {}
    for im, (g, v) in c.items():
        views.setdefault(g, []).append(a[im][1] - v)
    return _boot([(sum(v), len(v)) for v in views.values()])


def held_back(run, cache={}):
    """{still: (psnr, ssim)} on the 1,220 held-back stills, from score.py (--tag final) or from edges.py."""
    p = O / run / 'final/per_image.csv'
    if p.exists():
        return {x['group'] + '/' + x['image']: (float(x['psnr_real']), float(x['ssim_real'])) for x in csv.DictReader(p.open())}
    if not cache:
        for f in ('edges_final', 'edges_final2', 'edges_final3'):
            for q in js(O / (f + '.json')).get('per_image', []):
                for k, v in q['scores'].items():
                    cache.setdefault(k, {})[q['name']] = (v['psnr'], v['ssim'])
    return cache[run]


def paired_final(run, control, field=0):
    """Held-back stills: difference run - control (0 PSNR, 1 SSIM) over the same stills, resampling whole scenarios."""
    a, c, sc = held_back(run), held_back(control), {}
    assert len(a) == len(c) == 1220
    for k, v in c.items():
        sc.setdefault(k.rsplit('/', 1)[0], []).append(a[k][field] - v[field])
    return _boot([(sum(v), len(v)) for v in sc.values()])


def scorecard():
    """{label of scorecard.py: {measure: [value, low, high, difference to the plain U-Net, low, high]}}: the U-Net rows on the 244
    stills, the transformer rows on every second still with the plain U-Net on the same stills as their reference."""
    from bench.scorecard import summary
    out = summary(O / 'scorecard.json', quiet=True)
    out.update({k: v for k, v in summary(O / 'scorecard_tf.json', quiet=True).items() if k.startswith('transformer')})
    return out


def traditional():
    """Rows (label, how, psnr, ssim, shown, real fog %) for the six traditional methods, and (psnr, ssim, shown) of the scorecard models on the
    same 122 stills."""
    v = js(O / 'edges_valid.json'); names = [x['name'] for x in v['per_image']]
    rows = []
    for key, label, how, fog in CLASSIC:
        t = v['table']['%s + %s' % (REC, key)]
        rows.append((label, how, t['psnr'], t['ssim'], t['shown'], fog))
    sp = {x['name']: x['scores'] for x in js(O / 'scorecard.json')['per_image']}
    assert len(names) == 122 and all(n in sp for n in names)
    same = {}
    for label in sp[names[0]]:
        g = [sp[n][label] for n in names]
        same[label] = (float(np.mean([x['psnr'] for x in g])), float(np.mean([x['ssim'] for x in g])), sum(x['shown_n'] for x in g) / sum(x['shown_d'] for x in g))
    assert abs(same['U-Net, plain'][2] - v['table'][RECD]['shown']) < 1e-6          # the same measure on the same stills
    return rows, same


def detection(sets=('llvip', 'm3fd')):
    """{set: dict(frames, groups, table)} from the json files of detect.py; table[class][row] holds ap50, found, wrong and the differences."""
    out = {}
    for name in sets:
        j = js(O / ('detect_%s.json' % name))
        out[name] = dict(frames=len(j['frames']), groups=len({f['group'] for f in j['frames']}), rows=j['rows'], table=j['table'])
    return out


def _jpg(name, im):
    import cv2
    cv2.imwrite(str(FIG / name), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return FIG / name


def _labelled(im, label, scale=.7):
    import cv2
    t = im.copy()
    t[:int(52 * scale)] = 0
    cv2.putText(t, label, (8, int(36 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return t


def _relabel(row, labels, scale=.5):
    """A row of crops.py / scorecard.py tiles with the 26 px label strip of each tile written again (None keeps a label)."""
    import cv2
    row, w = row.copy(), row.shape[1] // len(labels)
    for j, label in enumerate(labels):
        if label:
            row[:26, j * w:(j + 1) * w] = 0
            cv2.putText(row, label, (j * w + 5, 18), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return row


def _rows(sheet, n, keep, labels=None):
    """Rows `keep` of a sheet of `n` rows; `labels` renames the tiles of every row."""
    import cv2
    im = cv2.imread(str(LOOK / sheet)); h = im.shape[0] // n
    rows = [im[k * h:(k + 1) * h] for k in keep]
    return np.vstack([_relabel(r, labels) for r in rows] if labels else rows)


def _panels(sheet, cols, per_row=4):
    """Panels of a look.py sheet (640 px each), with their own labels, in rows of `per_row`."""
    import cv2
    a = cv2.imread(str(LOOK / sheet))
    t = [_labelled(a[:, j * 640:(j + 1) * 640], label) for j, label in cols]
    return np.vstack([np.hstack(t[i:i + per_row]) for i in range(0, len(t), per_row)])


def examples(render=False):
    """Figure 2: two stills of the subset (hazy | v1 + natural pairs | v1n | fog-free, with the PSNR of each) and one real drone fog frame."""
    import cv2
    stills = ['town_summer/0430_dusk_1.png', 'town_summer/0444_night-dark_2.png']
    cache = Path('out/report_examples.npz')                     # the four panels of each still, so that a rebuild needs no GPU
    if render or not cache.exists():
        import torch
        from bench import data as D
        from bench.engine import CL, DEV, predict, psnr, u8
        from bench.models import build
        nets = []
        for r in (REC, V1N):
            net = build(js(O / r / 'metrics.json')['spec']).to(DEV)
            net.load_state_dict(torch.load(O / r / 'best.pt', map_location=DEV))
            nets.append(net.to(memory_format=CL).eval())
        items = {i['hazy'].parent.parent.name + '/' + i['name']: i for i in D.discover('data/batch_9')}
        tiles, scores = [], []
        for name in stills:
            I, T, J = D.Frames([items[name]])[0]
            ims = [u8(I[None])] + [u8(predict(n, I[None].to(DEV), T[None].to(DEV), 256)) for n in nets] + [u8(J[None])]
            scores.append([psnr(x, ims[-1]) for x in ims[:-1]])
            tiles.append([cv2.resize(x[..., ::-1], (640, 512), interpolation=cv2.INTER_AREA) for x in ims])
        np.savez_compressed(cache, tiles=np.array(tiles), scores=np.array(scores))
    z = np.load(cache)
    names = ('hazy input', 'v1 + natural pairs', 'with sensor noise (v1n)')
    rows = [np.hstack([_labelled(t, '%s, %.1f dB' % (n, s)) for t, n, s in zip(tl, names, sc)] + [_labelled(tl[3], 'fog-free render')])
            for tl, sc in zip(z['tiles'], z['scores'])]
    rows.append(_panels('awmm_v1final/12.jpg', ((0, 'real drone fog'), (1, 'thermal frame'), (2, 'v1 + natural pairs'), (5, 'with sensor noise (v1n)'))))
    return _jpg('examples.jpg', np.vstack(rows))


def picture_figures():
    import cv2
    f, gate = {}, 'detail + haze gate'
    f['people'] = _jpg('fusion_people.jpg', _rows('detail_people.jpg', 6, (0, 2, 4, 5), (
        None, None, None, 'edge loss', 'edge loss + haze gate', None, gate, 'target loss', None)))
    f['classic'] = _jpg('traditional_people.jpg', _rows('classic_people.jpg', 6, (0, 2, 4), (None, None, None, None, None, 'Laplacian pyramid', None)))
    return f


# Sections 7 and 8 of REPORT.pdf. The candidates: label in the result files, heading of its column, run folder (None: no training)
CHOICE = [('U-Net, plain', 'Plain dehazer', 'real_v1w'), ('U-Net, edge loss', 'Edge loss', 'fuse_gmaxc30'),
          ('U-Net, edge loss x3', 'Edge loss x 3', 'fuse_gmaxc100'), ('U-Net, thermal detail', 'Thermal detail', 'fuse_detail'),
          ('U-Net, target loss', 'Target loss', 'fuse_target'), ('U-Net, target + edge loss', 'Target + edge', 'fuse_tgmax'),
          ('U-Net, target loss, calm surroundings', 'Target, calm', 'fuse_target_sparse'),
          ('U-Net, target loss, gain 1', 'Target, gain 1', 'fuse_target_gain1'), ('U-Net, plain + laplacian_pyramid', 'Pyramid', None)]
PICKED, ONNX = 'U-Net, target loss, calm surroundings', Path('out/onnx')       # the chosen model; its ONNX files and the checks of export_onnx.py
# stills from the batch_10 videos: clip, frame (cut around the figures), and clip, frame, corner of the cut where the target loss changes most
STILLS = [('03_town_summer_night_low-run', 100), ('06_forest_summer_dusk_low-run', 90), ('02_field_snow_dusk_nadir-transit', 45)]
COSTS = [('05_town_snow_day_climb', 60, (645, 216)), ('07_treeline_snow_night_descent', 60, (256, 658)),
         ('09_town_snow_night-lamps_descent', 60, (1, 498))]


REF_NAF = 'Chen, Chu, Zhang and Sun, "Simple Baselines for Image Restoration", ECCV 2022'       # the NAF U-Net is a smaller version of its network
REF_DA = 'Xu, Shu and Liu, "Depth-agnostic Single Image Dehazing", arXiv 2401.07213, 2024'
REF_FC = ('Ingold et al., "From Fog Chamber to Aircraft Window: Pixel-Registered Imaging and Synthetic Fine-Tuning Enable '
          'Cross-Domain Defogging", arXiv 2606.29093, 2026')

# Section 10 of REPORT.pdf: half-size input and the small networks. Label in the result files, heading of its
# column, run below out/bench (@0.5: on the frame at half size; @0.5d: with the detail of the frame added back, engine.at)
_BIG, _SMALL = 'fuse_target_sparse/A_fusion/naf_dual', 'fast_calm/D_fast/fast_'
SPEED = [('U-Net, plain', 'Plain dehazer', RECD), (PICKED, 'Chosen model', _BIG), (PICKED + ', half size', 'Chosen, half size', _BIG + '@0.5'),
         (PICKED + ', half size + detail', 'Chosen, half size + detail', _BIG + '@0.5d'),
         ('fast w16', 'Fold 4, width 16', _SMALL + 'w16'), ('fast w32', 'Fold 4, width 32', _SMALL + 'w32'),
         ('fast w32, half size', 'Fold 4, width 32, half size', _SMALL + 'w32@0.5'),
         ('fast d2 w8', 'Fold 2, width 8', _SMALL + 'd2_w8'), ('fast d2 w16', 'Fold 2, width 16', _SMALL + 'd2_w16'),
         ('fast d2 w32', 'Fold 2, width 32', _SMALL + 'd2_w32')]
# every small network with both training stages: label in the result files, what it is, run name
SMALL = [('fast w8', 'Fold 4, width 8', 'fast_w8'), ('fast w16', 'Fold 4, width 16', 'fast_w16'), ('fast w32', 'Fold 4, width 32', 'fast_w32'),
         ('fast w64', 'Fold 4, width 64', 'fast_w64'),
         ('fast w16 deep', 'Fold 4, width 16, 14 blocks in place of 6', 'fast_w16_deep'), ('fast w24 deep', 'Fold 4, width 24, 14 blocks', 'fast_w24_deep'),
         ('fast gate w32', 'Fold 4, width 32, 12 blocks of the NAF U-Net without its pooling', 'fast_gate_w32'),
         ('fast w16 lift', 'Fold 4, width 16, with a gain on the thermal contrast', 'fast_w16_lift'),
         ('fast w32 lift', 'Fold 4, width 32, with a gain on the thermal contrast', 'fast_w32_lift'),
         ('fast d2 w8', 'Fold 2, width 8', 'fast_d2_w8'), ('fast d2 w16', 'Fold 2, width 16', 'fast_d2_w16'), ('fast d2 w32', 'Fold 2, width 32', 'fast_d2_w32')]
SMALL_PICK = 'fast d2 w16'                                      # the small network that is exported


def fast_fog():
    """{run below out/bench: thermal targets shown on the 23 real drone fog frames in %}, from the logs of look.py for section 10."""
    import re
    return {m[1]: int(m[2]) for log in ('awmm_fast.log', 'awmm_fast_more.log')
            for m in re.finditer(r'^(\S+) \+ thermal\s.*targets\s+(\d+) %', (LOOK / log).read_text(), re.M)}


def real_fog():
    """{run, or 'laplacian_pyramid': thermal targets shown on the 23 real drone fog frames in %}, from the log of look.py."""
    import re
    out = {}
    for m in re.finditer(r'^(\S+)/A_fusion/naf_dual \+ thermal( \+ laplacian_pyramid)?\s.*targets\s+(\d+) %', (LOOK / 'awmm_choice.log').read_text(), re.M):
        out['laplacian_pyramid' if m[2] else m[1]] = int(m[3])
    return out


def _video_stills(clip, frame, rows, size=(448, 360), at=None):
    """One frame of the full-size videos of video.py for the pictures `rows` (label, file name), cut around the figures or at `at`."""
    import cv2
    import imageio
    w, h = size
    if at is None:
        ann = js(CLIPS / clip / 'annotations.json')['frames'][frame - 1]
        b = np.array([o['bbox_visible'] for o in ann.get('figures', []) if o.get('bbox_visible') and o.get('in_frame', 1) > .5] or [[640, 512, 640, 512]])
        at = (int(np.clip((b[:, 0].min() + b[:, 2].max()) / 2 - w / 2, 0, 1280 - w)), int(np.clip((b[:, 1].min() + b[:, 3].max()) / 2 - h / 2, 0, 1024 - h)))
    x0, y0 = at
    tiles = []
    for label, name in rows:
        r = imageio.get_reader(str(VIDEO / clip / (name + '.mp4')))
        im = r.get_data(frame - 1); r.close()
        tiles.append(_labelled(cv2.cvtColor(np.ascontiguousarray(im[y0:y0 + h, x0:x0 + w]), cv2.COLOR_RGB2BGR), label, .5))
    return np.hstack(tiles)


def fusion_figures():
    """The picture figures of sections 7 to 10 of REPORT.pdf."""
    import cv2
    f = {}
    # look.py: hazy | thermal | every run with the thermal frame and with a flat one | Laplacian pyramid
    cols = ((0, 'hazy input'), (1, 'thermal frame'), (2, 'plain dehazer'), (4, 'edge loss'), (8, 'thermal detail'), (10, 'target loss'),
            (14, 'target, calm'), (16, 'target, gain 1'))
    f['fog'] = _jpg('choice_realfog.jpg', np.vstack([_panels('awmm_choice/%d.jpg' % n, cols, per_row=8) for n in (12, 20, 16)]))
    v = lambda *keys: tuple(dict(hazy=('hazy input', 'hazy_input'), thermal=('thermal frame', 'thermal_frame'), plain=('plain dehazer', 'U-Net_plain'),
                                 edge=('edge loss', 'U-Net_edge_loss'), detail=('thermal detail', 'U-Net_thermal_detail'),
                                 target=('target loss', 'U-Net_target_loss'), tedge=('target + edge', 'U-Net_target_and_edge_loss'),
                                 calm=('target, calm', 'U-Net_target_loss_calm_surroundings'), gain=('target, gain 1', 'U-Net_target_loss_gain_1'),
                                 clear=('fog-free render', 'fog-free_frame'))[k] for k in keys)
    f['video'] = _jpg('choice_video.jpg', np.vstack([_video_stills(clip, frame, v('hazy', 'thermal', 'edge', 'detail', 'target', 'calm', 'gain', 'clear'))
                                                     for clip, frame in STILLS]))
    f['cost'] = _jpg('choice_cost.jpg', np.vstack([_video_stills(clip, frame, v('thermal', 'plain', 'target', 'tedge', 'calm', 'gain', 'clear'), at=at)
                                                   for clip, frame, at in COSTS]))
    # section 10. look.py: hazy | thermal | every row of SPEED with the thermal frame and with a flat one
    cols = ((0, 'hazy input'), (1, 'thermal frame'), (4, 'chosen model'), (6, 'chosen, half size'), (12, 'fold 4, width 32'), (16, 'fold 2, width 8'),
            (18, 'fold 2, width 16'), (20, 'fold 2, width 32'))
    # noinfo.py: the visible frame without information. hidden.jpg: six rows of 282 px; flat.jpg: rows of the heights in noinfo.json
    a = cv2.imread(str(LOOK / 'noinfo/hidden.jpg'))
    f['hidden'] = _jpg('noinfo_hidden.jpg', np.vstack([a[k * 282:(k + 1) * 282] for k in (1, 3, 2)]))
    a, hs = cv2.imread(str(LOOK / 'noinfo/flat.jpg')), [r['height'] for r in js(LOOK / 'noinfo/noinfo.json')['flat']]
    f['flat'] = _jpg('noinfo_flat.jpg', np.vstack([a[sum(hs[:k]):sum(hs[:k + 1])] for k in (4, 5, 6)]))
    f['fast_fog'] = _jpg('fast_realfog.jpg', np.vstack([_panels('awmm_fast/%d.jpg' % n, cols, per_row=8) for n in (12, 20, 16)]))
    return f


DRONE = ('00099', '00169', '00356', '00519')                    # RDDTS: real hazy drone photographs with trees or open land
NATURAL = ('9-0001_real_03', '4-0002_real_01', '3-0010_real_01')    # RW2AH test views in woodland


def real_examples(render=False):
    """The dehazer on real haze: drone photographs without a reference (RDDTS of HazyDet) and natural haze with one (RW2AH)."""
    import cv2
    cache = Path('out/report_real_examples.npz')                # the panels, so that a rebuild needs no GPU
    if render or not cache.exists():
        import torch
        from bench.engine import CL, DEV, predict, psnr, u8
        from bench.models import build
        net = build(js(O / REC / 'metrics.json')['spec']).to(DEV)
        net.load_state_dict(torch.load(O / REC / 'best.pt', map_location=DEV))
        net = net.to(memory_format=CL).eval()

        def read(path):
            rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            k = 1280 / max(rgb.shape[:2])
            return cv2.resize(rgb, (round(rgb.shape[1] * k), round(rgb.shape[0] * k)), interpolation=cv2.INTER_AREA) if k < 1 else rgb

        def dehaze(rgb):
            I = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(DEV)
            with torch.no_grad():
                return u8(predict(net, I, torch.full_like(I[:, :1], .5), 256))

        def fit(rgb, w=640, h=400):                             # the middle of the picture at 640 x 400
            H, W = rgb.shape[:2]
            c = min(W, round(H * w / h)), min(H, round(W * h / w))
            x, y = (W - c[0]) // 2, (H - c[1]) // 2
            return cv2.resize(rgb[y:y + c[1], x:x + c[0]], (w, h), interpolation=cv2.INTER_AREA)[..., ::-1]

        drone, natural, scores = [], [], []
        for n in DRONE:
            rgb = read('data/public/hazydet/rddts/RDDTS/images/%s.jpg' % n)
            drone.append([fit(rgb), fit(dehaze(rgb))])
        for n in NATURAL:
            hazy, ref = read('data/real_haze/rw2ah_test/visible_fog/%s.png' % n), read('data/real_haze/rw2ah_test/visible_no_fog/%s.png' % n)
            out = dehaze(hazy)
            natural.append([fit(hazy), fit(out), fit(ref)])
            scores.append([psnr(hazy, ref), psnr(out, ref)])
        np.savez_compressed(cache, drone=np.array(drone), natural=np.array(natural), scores=np.array(scores))
    z = np.load(cache)
    d = [_labelled(t, l) for pair in z['drone'] for t, l in zip(pair, ('real drone haze', 'dehazed'))]
    n = [np.hstack([_labelled(h, 'natural haze, %.1f dB' % a), _labelled(o, 'dehazed, %.1f dB' % b), _labelled(r, 'the same view without haze')])
         for (h, o, r), (a, b) in zip(z['natural'], z['scores'])]
    return {'drone': _jpg('real_drone.jpg', np.vstack([np.hstack(d[:4]), np.hstack(d[4:])])), 'natural': _jpg('real_natural.jpg', np.vstack(n[::2]))}


# ---------------------------------------------------------------- charts
def save(fig, name):
    fig.savefig(FIG / name, facecolor='white')
    plt.close(fig)
    return FIG / name


def hbar(ax, y, v, color, lw=6.5):
    """A thin horizontal bar from 0 to v: square at the baseline, rounded at the data end. Call after the limits are set."""
    fig = ax.figure
    fig.canvas.draw()
    px = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])          # pixels per data unit
    r, s = lw / 2 * fig.dpi / 72 / px, 1 if v >= 0 else -1
    if abs(v) <= 2.2 * r:                                                                    # too short for a rounded end
        ax.plot([0, v], [y, y], color=color, lw=lw, solid_capstyle='butt')
        return
    ax.plot([0, v - s * r], [y, y], color=color, lw=lw, solid_capstyle='butt')
    ax.plot([v - s * r], [y], marker='o', ms=lw, mew=0, color=color)


def chart_summary(hazy, hazy_final):
    """Gain over the hazy input on four tests for v1 fog alone, v1 fog + natural-haze pairs and the v1n model."""
    tests = [('Natural haze\n(RW2AH, 402 pairs)', 'natural'), ('Hazy video\n(REVIDE, 73 frames)', 'video'), ('Night haze\n(56 pairs)', 'night'),
             ('Renders (batch_9,\n1,220 held-back stills)', None)]
    series = [('v1 fog only', START, AQUA), ('v1 fog + natural-haze pairs', REC, BLUE),
              ('v1 with sensor noise + natural-haze pairs', V1N, ORANGE)]
    fig, ax = plt.subplots(figsize=(6.85, 3.0))
    fig.subplots_adjust(left=.215, right=.97, top=.80, bottom=.13)
    ax.set_xlim(-2, 4.6); ax.set_ylim(len(tests) - .45, -.55)
    ax.axvline(0, color=AXIS, lw=.8)
    for i, (_, key) in enumerate(tests):
        for k, (_, run, c) in enumerate(series):
            g = (final(run)[0] - hazy_final[0]) if key is None else real(run, key) - hazy[key]
            y = i + (k - 1) * .25
            hbar(ax, y, g, c)
            ax.annotate('%+.1f' % g, (g, y), xytext=(4 if g >= 0 else -4, 0), textcoords='offset points', va='center', ha='left' if g >= 0 else 'right',
                        fontsize=7.5, color=INK)
    ax.set_yticks(range(len(tests)), [t for t, _ in tests], fontsize=8.5)
    ax.set_xlabel('PSNR gain over the untouched hazy input (dB)')
    hs = [plt.Line2D([], [], marker='s', ls='', ms=6, mew=0, color=c, label=l) for l, _, c in series]
    ax.legend(handles=hs, loc='lower left', bbox_to_anchor=(-.26, 1.03), ncol=1, handletextpad=.3, borderaxespad=0, fontsize=8, labelcolor=INK2)
    return save(fig, 'summary.png')


def chart_network():
    """The NAF U-Net with its thermal encoder (models.UNet, fusion='dual'): two encoders, four fusion points, one decoder."""
    from matplotlib.patches import Circle, FancyBboxPatch
    tint = {BLUE: '#e6f0fc', ORANGE: '#fdebe1', INK2: '#f2f2f2'}
    fig = plt.figure(figsize=(6.85, 4.75))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(.25, 9.95); ax.set_ylim(2.62, 9.35); ax.set_aspect('equal'); ax.axis('off')
    A, B, C, M, H, R = 1.7, 4.7, 8.5, 6.6, .33, .27         # lanes: thermal encoder, visible encoder, decoder; the middle blocks

    def box(x, y, bold, text, col, w=2.5):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - H), w, 2 * H, boxstyle='round,pad=0,rounding_size=.09', fc=tint[col], ec=col, lw=.9, zorder=3))
        ax.text(x, y + .13, bold, ha='center', va='center', fontsize=7.6, fontweight='bold', color=INK, zorder=4)
        ax.text(x, y - .14, text, ha='center', va='center', fontsize=6.8, color=INK2, zorder=4)

    def node(x, y):
        ax.add_patch(Circle((x, y), R, fc=AQUA, ec='white', lw=1, zorder=5))
        ax.text(x, y - .01, 'F', ha='center', va='center', fontsize=8, fontweight='bold', color='white', zorder=6)

    def arrow(a, b, col=INK2, label=None, off=(0, 0), ls='-', rad=0.):
        ax.annotate('', xy=b, xytext=a, zorder=2, arrowprops=dict(arrowstyle='-|>', color=col, lw=.9, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=8,
                                                                  connectionstyle='arc3,rad=%g' % rad))
        if label:
            ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], label, ha='center', va='center', fontsize=6.5, color=INK2, zorder=4)

    top, ym = 8.95, 3.05
    rows = [(8.0, 7.2, 32, 16, 'full size', 2), (6.4, 5.6, 64, 32, '1/2', 2), (4.8, 4.0, 128, 64, '1/4', 4)]    # encoder stage, its fusion point
    box(A, top, 'Thermal frame', '1 channel, white = warm', ORANGE)
    box(B, top, 'Hazy visible frame', 'RGB, 3 channels', BLUE)
    box(C, top, 'Fused frame', 'RGB, 3 channels', INK2)
    arrow((B, top - H), (B, rows[0][0] + H), label='conv 3x3', off=(.55, 0))
    arrow((A, top - H), (A, rows[0][1] + H), col=ORANGE, label='conv 3x3', off=(.55, 0))
    for i, (ye, yf, c, k, scale, n) in enumerate(rows):
        box(B, ye, '%d NAF blocks' % n, '%d channels, %s' % (c, scale), BLUE)
        box(A, yf, '1 NAF block', '%d channels, %s' % (k, scale), ORANGE)
        box(C, yf, '2 NAF blocks', '%d channels, %s' % (c, scale), BLUE)
        node(B, yf)
        arrow((B, ye - H), (B, yf + R))
        arrow((A + 1.25, yf), (B - R, yf), col=ORANGE)
        arrow((B + R, yf), (C - 1.25, yf), ls=(0, (4, 3)), label=None if i else 'skip, added', off=(0, .17))
        arrow((B, yf - R), (B, rows[i + 1][0] + H if i < 2 else ym + R), label=None if i else 'halve', off=(.42, 0))
        arrow((A, yf - H), (A, (rows[i + 1][1] if i < 2 else ym) + H), col=ORANGE, label=None if i else 'halve', off=(.42, 0))
        if i:
            arrow((C, yf + H), (C, rows[i - 1][1] - H), label=None if i > 1 else 'double', off=(.48, 0))
    box(A, ym, '1 NAF block', '128 channels, 1/8', ORANGE)
    node(B, ym)
    arrow((A + 1.25, ym), (B - R, ym), col=ORANGE)
    box(M, ym, '6 NAF blocks', '256 channels, 1/8', BLUE, w=2.3)
    arrow((B + R, ym), (M - 1.15, ym))
    arrow((M + 1.15, ym), (C, rows[2][1] - H), rad=.28)
    plus = 8.12
    arrow((C, rows[0][1] + H), (C, plus - .2), label='conv 3x3', off=(.55, 0))
    ax.add_patch(Circle((C, plus), .2, fc='white', ec=INK2, lw=.9, zorder=5))
    ax.text(C, plus - .01, '+', ha='center', va='center', fontsize=9, color=INK, zorder=6)
    arrow((C, plus + .2), (C, top - H))
    arrow((B + 1.25, top - .12), (C - .2, plus + .04), ls=(0, (4, 3)))
    ax.text(6.95, 7.97, 'the network gives\nthe change to the input', ha='center', va='center', fontsize=6.5, color=INK2, linespacing=1.3)
    return save(fig, 'network.png')


def chart_fast(points, rate=25):
    """Speed against what is drawn from the thermal frame: frames a second on four CPU threads (log scale) against the share of
    annotated objects that stand out on the 244 stills and the share of thermal targets shown on the real drone fog frames.
    points: (label, kind, frames a second, share on the stills, share on real fog[, offset of the label])."""
    col = dict(big=ORANGE, fold4=BLUE, fold2=AQUA)
    name = dict(big='NAF U-Net (the chosen model)', fold4='Small network, fold 4', fold2='Small network, fold 2')
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.75), sharex=True)
    fig.subplots_adjust(left=.075, right=.985, top=.80, bottom=.16, wspace=.22)
    for ax, k, title in zip(axes, (3, 4), ('Annotated objects that stand out, renders (%)', 'Thermal targets shown, real drone fog (%)')):
        ax.set_xscale('log')
        ax.grid(True, axis='y')
        ax.axvline(rate, color=AXIS, lw=.8, ls=(0, (4, 3)), zorder=1)
        for p in points:
            ax.plot([p[2]], [p[k]], marker='o', ms=6.5, mew=1.2, mec='white', color=col[p[1]], zorder=3)
            ax.annotate(p[0], (p[2], p[k]), xytext=p[5] if len(p) > 5 else (0, 6), textcoords='offset points', ha='center', fontsize=7, color=INK2)
        ax.set_title(title, fontsize=8, fontweight='bold', loc='left', pad=6)
        ax.set_xlabel('Frames a second, 1280 x 1024, four CPU threads')
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%g' % v))
        ax.tick_params(labelsize=7.5)
        ax.margins(x=.08)
        ax.set_ylim(0, 1.2 * max(p[k] for p in points))
    axes[0].annotate('%d a second' % rate, (rate, 0), xytext=(3, 3), textcoords='offset points', fontsize=7, color=INK2)
    hs = [plt.Line2D([], [], marker='o', ls='', ms=6, mew=0, color=col[k], label=name[k]) for k in ('big', 'fold4', 'fold2') if any(p[1] == k for p in points)]
    fig.legend(handles=hs, loc='upper left', bbox_to_anchor=(.005, 1.0), ncol=3, handletextpad=.3, columnspacing=1.4, borderaxespad=.3, fontsize=7.8, labelcolor=INK2)
    return save(fig, 'fast_speed.png')


# ---------------------------------------------------------------- document
def build(render=False):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Flowable, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, CondPageBreak

    for n, f in (('Sans', 'LiberationSans-Regular'), ('Sans-Bold', 'LiberationSans-Bold'), ('Sans-Italic', 'LiberationSans-Italic'),
                 ('Sans-BoldItalic', 'LiberationSans-BoldItalic')):
        pdfmetrics.registerFont(TTFont(n, str(FONT_DIR / (f + '.ttf'))))
    pdfmetrics.registerFontFamily('Sans', normal='Sans', bold='Sans-Bold', italic='Sans-Italic', boldItalic='Sans-BoldItalic')

    ink, ink2, rule, wash = colors.HexColor(INK), colors.HexColor(INK2), colors.HexColor('#d9d9d9'), colors.HexColor('#f4f7fb')
    W = A4[0] - 36 * mm
    P = lambda name, **kw: ParagraphStyle(name, **{**dict(fontName='Sans', textColor=ink, alignment=TA_LEFT), **kw})
    body = P('body', fontSize=9.5, leading=13.5, spaceAfter=5)
    small = P('small', fontSize=8, leading=10.5, textColor=ink2)
    cap = P('cap', fontSize=8, leading=10.5, textColor=ink2, spaceBefore=3, spaceAfter=10)
    h1 = P('h1', fontSize=14, leading=18, spaceBefore=12, spaceAfter=5, keepWithNext=1); h1.fontName = 'Sans-Bold'
    h2 = P('h2', fontSize=10.5, leading=14, spaceBefore=8, spaceAfter=3, keepWithNext=1); h2.fontName = 'Sans-Bold'
    title = P('title', fontSize=21, leading=26, spaceAfter=3); title.fontName = 'Sans-Bold'
    sub_ = P('sub', fontSize=10.5, leading=14, textColor=ink2, spaceAfter=10)
    bul = P('bul', fontSize=9.5, leading=13.5, leftIndent=11, bulletIndent=1, spaceAfter=3)
    cell = P('cell', fontSize=8, leading=10.2)
    cellb = P('cellb', fontSize=8, leading=10.2); cellb.fontName = 'Sans-Bold'
    head = P('head', fontSize=7.6, leading=9.6, textColor=ink2); head.fontName = 'Sans-Bold'

    def B(items):
        return [Paragraph(t, bul, bulletText='•') for t in items]

    def fig(path, caption, width=W):
        from PIL import Image as PI
        w, h = PI.open(path).size
        return KeepTogether([Image(str(path), width=width, height=width * h / w), Paragraph(caption, cap)])

    def table(rows, widths, bold_rows=()):
        widths = [W * x / sum(widths) for x in widths]
        data = [[Paragraph(c, head if i == 0 else cellb if i in bold_rows else cell) for c in r] for i, r in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1)
        style = [('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 3.2), ('BOTTOMPADDING', (0, 0), (-1, -1), 3.2),
                 ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4),
                 ('LINEBELOW', (0, 0), (-1, -2), .4, rule), ('LINEBELOW', (0, -1), (-1, -1), .6, colors.HexColor(AXIS)),
                 ('LINEBELOW', (0, 0), (-1, 0), .8, colors.HexColor(INK2))]
        style += [('BACKGROUND', (0, i), (-1, i), wash) for i in bold_rows]
        t.setStyle(TableStyle(style))
        return t

    def tiles(items):
        """A row of stat tiles: label, value, the value it is compared with."""
        lab = P('tl', fontSize=8, leading=10, textColor=ink2)
        val = P('tv', fontSize=19, leading=22); val.fontName = 'Sans-Bold'
        cells = [[Paragraph(l, lab), Paragraph(v, val), Paragraph(r, lab)] for l, v, r in items]
        t = Table([cells], colWidths=[W / len(items)] * len(items))
        t.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 9), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                               ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
                               ('BACKGROUND', (0, 0), (-1, -1), wash), ('LINEAFTER', (0, 0), (-2, -1), 3, colors.white)]))
        return t

    f = lambda v, n=2: ('%.' + str(n) + 'f') % v
    pc = lambda v: '%.0f %%' % (100 * v)
    ps = lambda r: '%.2f / %.3f' % (r['psnr'], r['ssim'])
    D_ = lambda run: run + '/A_fusion/naf_dual'
    link = lambda url, text=None: '<link href="%s" color="#1a56db">%s</link>' % (url, text or url.split('//')[1])

    hazy = {k: real(REC, k, 'psnr_hazy') for k in ('natural', 'video', 'night', 'ihaze', 'ohaze')}
    m = js(O / REC / 'final/metrics.json'); hazy_final = (m['psnr_hazy'], m['ssim_hazy'])
    sub, fin, tfe, ft = edge_tables()
    sc, pic = scorecard(), picture_figures()
    V = lambda k, key: sc[k][key][0]
    differs = lambda k, key: len(sc[k][key]) > 3 and (sc[k][key][4] > 0 or sc[k][key][5] < 0)
    star = lambda k, key, text: '' if key not in sc[k] else text(V(k, key)) + ('*' if differs(k, key) else '')
    PL, PA, PAH, TD, TDH, PB, LP, TP, TA, TB = [r[0] for r in SC]

    class Anchor(Flowable):
        """Takes no room; notes the page its section starts on, for the contents table of the next pass."""

        def __init__(self, n):
            super().__init__()
            self.n, self.keepWithNext = n, 1

        def wrap(self, w, h):
            return 0, 0

        def draw(self):
            pages[self.n] = self.canv.getPageNumber()

    def H(n, text):
        return [Anchor(n), Paragraph('%d&nbsp;&nbsp;&nbsp;%s' % (n, text), h1)]

    pages = {}
    P_ = lambda n: str(pages.get(n, ''))                        # page of section n, known from the second pass on
    c_sum, c_net, ex = chart_summary(hazy, hazy_final), chart_network(), examples(render)
    pic.update(real_examples(render))

    def story():
        s = []
        fus_rows, fus_body, fus_concl, fus_data = fusion_story()
        # ------------------------------------------------------------ page 1: what was done
        s += [Paragraph('RGB + thermal dehazing and fusion', title),
              Paragraph('The code is in bench/, the commands in bench/README.md.', sub_),
              Paragraph('The question was how well a small network can dehaze drone pictures, and what a thermal camera adds. The work was done in the '
                        'thirteen parts below; each row gives what was done and what came out: the dehazer and the fusion losses (1 to 6), the '
                        'choice of one fusion model, its ONNX file and the faster models beside it (7 to 10), then the papers, the '
                        'conclusions and the data needed to run it again. Everything about data is a report of its own, '
                        'REPORT_data.pdf: which training data improves real haze, what the Blender renders are worth as a test and as training data, '
                        'how well the two cameras must be aligned, and what data is missing.', body), Spacer(1, 4),
              table([['', 'What was done', 'Outcome', 'Page'],
                     ['1', '<b>Test setup.</b> Renders with a fog-free reference, nine sets of real haze, real drone fog with a thermal frame; one '
                           'training setup for every run', 'Every model is scored the same way, on renders and on real haze', P_(1)],
                     ['2', '<b>Dehazing, networks.</b> Five networks trained the same way, from 1,800 to 9.6 million parameters',
                      'The NAF U-Net is the best, on the renders and on real haze', P_(2)],
                     ['3', '<b>The thermal frame in a plain dehazer.</b> Models scored with the correct thermal frame, an unrelated one and a flat one',
                      'It is ignored: an unrelated thermal frame costs 0 to 0.4 dB', P_(3)],
                     ['4', '<b>Fusion losses.</b> Five losses that point at the thermal frame, each trained as a second stage of the dehazer and '
                           'scored under four input conditions, with a person detector and on real drone fog',
                      'One trade-off: showing more of the thermal frame costs PSNR. The target loss shows the most; thermal detail draws '
                      'outlines; a haze gate is not worth its price', P_(4)],
                     ['5', '<b>Learned or traditional fusion.</b> Six traditional fusion methods on the dehazed picture, scored the same way',
                      'Traditional fusion shows more and keeps less of the picture: at the same share of objects shown the learned '
                      'models are 2 dB or more closer to the fog-free frame', P_(5)],
                     ['6', '<b>A transformer in place of the U-Net.</b> The network of IASSF as the inspiration, trained as dehazer, with the edge loss '
                           'and with the target loss', 'No gain, 3.6 times slower: the data, not the network, is the limit', P_(6)],
                     *fus_rows[:-1],
                     ['11', '<b>The papers.</b> What was taken from the six papers that were the starting point for ideas',
                      'One idea from the papers, sensor noise in the fog generator, gave the best render score', P_(11)],
                     ['12', '<b>Conclusions</b>', 'The loss decides what a model does with the thermal frame; the data decide how well it dehazes', P_(12)],
                     fus_rows[-1]],
                    [.04, .46, .44, .06]), Spacer(1, 6)]
        s += [Paragraph('<b>For dehazing</b> the outcome is the small NAF U-Net (4.0 M parameters, RGB only), trained on public fog-free pictures with '
                        "the team's <b>v1</b> fog generator plus 1,219 real pairs of natural haze (RW2AH). It needs no thermal camera. <b>For "
                        'fusion</b> it is the same network with a thermal encoder and the target loss with calm surroundings as a second stage '
                        '(section 8); its speed setting and a small network for embedded hardware are in section 10.', body),
              Paragraph('Every run is one seed and the spread between seeds was not measured. Differences of 0.1 to 0.2 dB between two runs decide '
                        'nothing; the night-haze test (56 pictures of one scene) moved by 1 to 2 dB between otherwise similar runs.', small)]

        # ------------------------------------------------------------ how tested
        s += [*H(1, 'How the models were tested')]
        s += [table([['Test', 'What it is', 'Size'],
                     ['batch_9 subset', 'Renders, scored against the fog-free frame with the same lighting. Used for choosing', '244 stills'],
                     ['batch_9 held-back', 'The other stills of batch_9, scored once at the end', '1,220 stills'],
                     ['Natural haze (RW2AH)', 'Real haze from 465 webcam views, re-split by view because the published split shares views between train and test', '402 pairs'],
                     ['Haze machine, outdoors', 'O-HAZE, NH-HAZE, Dense-Haze, HD-NH-HAZE, NTIRE24', '5 to 40 pairs each'],
                     ['Haze machine, indoors', 'I-HAZE (rooms), night haze (a lamp-lit table), REVIDE (video)', '30, 56, 73 pairs'],
                     ['Real drone fog (AWMM)', 'Real fog and snow from a drone with a registered thermal frame. No reference; inspected by eye', '23 pairs']],
                    [.22, .56, .22]), Spacer(1, 6)]
        s += [Paragraph('The real sets have no thermal frame; models with a thermal input get a flat one there. <b>Training</b> was the same for every run unless '
                        'stated: 20,000 steps of batch 8 on 256 px crops, L1 + SSIM loss, one RTX 4070 SUPER, about 50 minutes. The fog-free visible + thermal '
                        'pairs come from M3FD, SegFly, DroneVehicle, LLVIP and a WiSARD sample (17,000 frames: streets, fields, woodland, drone and ground '
                        'views, day and night), with synthetic fog put on them. <b>v1</b> is the generator of combinations.ipynb: a tilted plane plus smooth '
                        'noise as depth, random exposure, airlight from the scene brightness, Gaussian noise. No range of it comes from batch_9.', body),
              Paragraph('<b>The dehazer</b> that every later step starts from is the NAF U-Net trained on v1 fog plus 1,219 real pairs of natural '
                        'haze: %s dB on natural haze (hazy input %s), %s on the held-back renders (hazy input %s). How that training data was '
                        'chosen is in REPORT_data.pdf.' % (f(real(REC, 'natural')), f(hazy['natural']), '%.2f / %.3f' % final(REC), '%.2f / %.3f' % hazy_final), body),
              Paragraph('What it does on real haze', h2),
              Paragraph('The renders are a test; real haze is the aim. Figure 1 is real haze from a drone, which no test here can score because '
                        'there is no picture of the same scene without haze. Figure 2 is natural haze on wooded views, where there is one.', body),
              fig(pic['drone'], '<b>Figure 1.</b> Real hazy drone photographs (RDDTS of HazyDet, no reference), each next to the output of the '
                                'dehazer. Contrast and colour come back in the near and middle distance; where the haze is thickest, in the far '
                                'distance, little changes, and in the sky of the second photograph the compression of the file comes out as bands.', width=W * .9),
              fig(pic['natural'], '<b>Figure 2.</b> Natural haze (RW2AH test views, none seen in training) with the PSNR against the same view '
                                  'on a clear day. The reference was taken at another time, so light, shadows and snow differ, which caps the score.',
                  width=W * .65)]

        # ------------------------------------------------------------ renders as a test
        ar = sorted(((l, n, final(r), real(r, 'natural'), gain(r)) for l, n, r in ARCH_RUNS), key=lambda x: x[2][0])
        PR = [x[2][0] for x in ar]
        assert ar[-1][0].startswith('NAF') and max(V1_RUNS, key=lambda x: final(x[1])[0])[1] == V1N and min(V1_RUNS, key=lambda x: final(x[1])[0])[1] == MIX
        s += [KeepTogether([*H(2, 'Dehazing: five networks'),
              Paragraph('Four other networks were trained on the same data as the NAF U-Net (v1 fog + natural-haze pairs), each with its own '
                        'learning rate. The NAF U-Net is a smaller NAFNet (%s). It has the same block (a depthwise convolution, a product of the '
                        'two halves of the channels in place of an activation function, a simplified channel attention) and the same '
                        'layout around it, at the same width of 32, with 20 blocks at three scales in place of 36 at four: %s parameters '
                        'against 29 M. The thermal encoder of the fusion models is an addition of this work.' % (REF_NAF, ar[-1][1]), body),
              table([['Network', 'Parameters', 'Held-back renders', 'Natural haze', 'Mean gain over the nine real tests']]
                    + [[l, n, '%.2f / %.3f' % fp, f(nh), '%+.2f' % mg] for l, n, fp, nh, mg in ar], [.32, .13, .19, .14, .22], bold_rows=(5,)), Spacer(1, 6)])]
        s += B(['<b>The NAF U-Net is the best of the five</b> on the renders and on natural haze, and within %.2f dB of the best on the mean gain '
                'over the nine real tests, with less than half the parameters of the residual U-Net.' % (max(x[4] for x in ar) - ar[-1][4]),
                '<b>The order on the renders is the order on natural haze</b> (rank correlation %+.1f). That holds between networks, not between '
                'sets of training data: see REPORT_data.pdf.' % rank_corr(PR, [x[3] for x in ar])])

        # NAFNet elsewhere: the numbers of the two studies are copied from their papers (Papers/), ours are read from the runs
        oh, nh_ = (real(REC, k) for k in ('ohaze', 'nhhaze'))
        res = next(x for x in ar if x[0].startswith('Residual'))
        s += [Paragraph('NAFNet in two other studies', h2),
              Paragraph('Two studies that trained the full NAFNet (29 M parameters) for dehazing rank it first as well, with far larger '
                        'numbers. A: %s. B: %s. PSNR in dB.' % (REF_DA, REF_FC), body),
              KeepTogether([table([['', 'Study A, synthetic haze', 'Study B, fog chamber', 'This work'],
                     ['Tested on', '500 pairs of the generator it trained on', '552 pairs of the recording it trained on',
                      'Renders of another generator; natural haze of views not in training'],
                     ['Hazy input, output', 'not given, 38.94', '11.80, 24.33 (+12.53)',
                      'renders %s, %.2f (%+.2f); natural haze %s, %s (%+.2f)'
                      % (f(hazy_final[0]), final(REC)[0], final(REC)[0] - hazy_final[0], f(hazy['natural']), f(real(REC, 'natural')),
                         real(REC, 'natural') - hazy['natural'])],
                     ['Place', 'First of 14 methods', 'First of 30 networks', 'First of five'],
                     ['Haze-machine haze, O-HAZE / NH-HAZE', '16.49 / 11.99, neither in training', '20.71 on a mix, after training on pairs of them',
                      '%s / %s, neither in training' % (f(oh), f(nh_))]],
                    [.19, .27, .27, .27]), Spacer(1, 6)])]
        s += B(['<b>What carries over is the place, not the size of the gain.</b> Both studies test on the kind of data they trained on, '
                'and their fog is denser, which leaves more to gain. On haze it was not trained on, the network of study A falls from '
                '38.94 dB to 16.49 and 11.99; the NAF U-Net here, with a seventh of the parameters, scores %s and %s there (five pictures '
                'of each; which pictures study A used is not stated).' % (f(oh), f(nh_)),
                '<b>The choice of network moves the score less than the training data.</b> Over the next best network the NAF U-Net '
                'gains %.2f dB on the renders and %.2f dB on natural haze; real hazy pairs in the training data moved natural haze by '
                'more than 1 dB (REPORT_data.pdf).' % (ar[-1][2][0] - res[2][0], ar[-1][3] - res[3])])

        # ------------------------------------------------------------ thermal ignored
        s += [*H(3, 'A plain dehazer ignores the thermal frame'),
              Paragraph('For the thermal frame the NAF U-Net gets a second, smaller encoder (Figure 3): one NAF block per scale at half the '
                        'width. Its features are merged into those of the visible frame after each of the three encoder stages and before '
                        'the middle blocks; the skips carry the merged features to the one decoder. This is the network of every fusion '
                        'model from section 4 on (4.35 M parameters).', body),
              fig(c_net, '<b>Figure 3.</b> The NAF U-Net with its thermal encoder. F: the visible features plus a 1x1 convolution of the '
                         'visible and the thermal features together; that convolution starts at zero, so training starts from the RGB network.',
                  width=W * .9),
              KeepTogether([
              Paragraph('Each model was scored three times: with the correct thermal frame, with the thermal frame of an unrelated picture, and with a '
                        'flat frame. PSNR in dB.', body),
              table([['Model', 'Test', 'Correct', "Another picture's", 'Flat']] + [[a, b] + [f(x) for x in v] for a, b, *v in THERMAL],
                    [.30, .37, .10, .13, .10]), Spacer(1, 6)])]
        s += B(['<b>An unrelated thermal frame costs 0 to 0.4 dB.</b> A model that saw through fog with the thermal camera would lose far more.',
                '<b>The larger drop with a flat frame is not information from the camera.</b> It appears in the model that never saw a flat frame in '
                'training (1.5 dB on the public pairs) and not in the ones trained with a flat frame in a quarter of the batches (0.1 to 0.3 dB).',
                '<b>Why this is plausible:</b> a thermal frame gives edges, not the brightness and colour that PSNR mostly measures. And the public visible '
                '+ thermal pairs are fog-free, so what the thermal camera sees through fog is a guess in the generator.'])

        # ------------------------------------------------------------ fusion losses
        fa = fin
        t1 = [['Model', 'PSNR / SSIM', 'Flat thermal', 'Objects shown', 'Hidden ones', 'People found', 'Real fog', 'Fill', 'Clear frame: change',
               'Gain, real tests']]
        for k, label, kind, run, fog in SC:
            if kind != 'tf':                                    # the transformer rows are in section 6
                t1.append([label, star(k, 'psnr', f) + ' / %.3f' % V(k, 'ssim'), star(k, 'psnr_flat', f), star(k, 'shown', pc), star(k, 'shown_hidden', pc),
                           star(k, 'found', pc), '%d %%' % fog, star(k, 'fill', f), star(k, 'clear_change', lambda v: f(v) + ' %'),
                           '%+.2f' % gain(run) if run else ''])
        r_fog = rank_corr([V(k[0], 'shown') for k in SC], [k[4] for k in SC])
        r_det = rank_corr([V(k[0], 'shown') for k in SC], [V(k[0], 'found') for k in SC])
        s += [*H(4, 'Fusion losses: what makes a model use the thermal frame'),
              Paragraph('PSNR and SSIM cannot reward an output that shows, from the thermal frame, something the fog hid. So the loss has to ask '
                        'for it, and the output has to be judged by more than PSNR. Each loss is a second training stage of 10,000 steps from the '
                        'dehazer with the thermal encoder:', body),
              table([['Loss', 'What it asks for', 'What it draws'],
                     ['Edge loss', 'The fog-free frame, and wherever the thermal frame has a stronger edge than the scene, that edge in the '
                      'brightness. A colour term keeps the new edges from coming out green', 'Filled shapes: a warm object comes out as a light '
                      'patch with a slight colour cast'],
                     ['Thermal detail', 'The fog-free frame with the fine detail of the thermal frame (about 3 px) added to its brightness, '
                      'everywhere', 'Outlines: a light and a dark line along every thermal edge. The inside of an object stays as it was'],
                     ['Target loss', 'The fog-free frame with every object that stands out in the thermal frame (by more than 0.08 of the range '
                      'against its surroundings over 12 px) made lighter or darker as a whole, by 1.5 times its thermal contrast',
                      'Filled shapes without a colour cast, only where the thermal frame has a distinct object'],
                     ['Haze gate, on the edge loss and on thermal detail', 'The thermal part of the loss only counts where the haze hides the '
                      'scene, measured from each training pair', 'The same, in fog only'],
                     ['Versions compared in section 7', 'Edge loss x 3: three times the weight on the edge term. Target + edge: the edge term '
                      'inside the objects of the target loss. Target, gain 1: objects lifted by 1.0 times their contrast. Target, calm '
                      'surroundings: an area counts as an object only where little around it (about 50 px) is marked as well, in full under a '
                      'fifth, not at all above a third', 'Calm surroundings: people and vehicles as with the target loss; patterned ground and '
                      'tree crowns stay as the dehazer has them'],
                     ['Laplacian pyramid (no training)', 'Five bands of detail, each from the frame with more local detail, on the plain '
                      'dehazer\'s output', 'The thermal frame over the whole picture']],
                    [.17, .50, .33]), Spacer(1, 6),
              Paragraph('Each model was run on the 244 stills with the thermal frame, with a flat one, and on the fog-free frame '
                        '(bench/scorecard.py); every value has a 95 % interval from resampling whole scenes. There is no combined score: a '
                        'model that shows more of the thermal frame scores lower against the fog-free frame.', body),
              KeepTogether([table(t1, [.20, .13, .09, .08, .075, .075, .06, .07, .095, .08]),
              Paragraph('* = differs from the plain dehazer on the same stills. Flat thermal: PSNR with a flat thermal frame (for the pyramid, the '
                        'dehazer before fusion). Objects shown: annotated people and shapes that stand out from their surroundings; hidden ones: '
                        'those the fog hides completely. People found: by a COCO person detector (fog-free frame: 17 %). Real fog: thermal targets '
                        'shown on the 23 real drone fog frames. Fill: change inside thermal objects over change on their border, above 1 = filled '
                        'shapes. Clear frame: what the thermal frame changes in a frame without haze, in % of the range.', small)]),
              Spacer(1, 6)]
        s += B(['<b>There is one trade-off, and the models line up along it.</b> Showing more of what the thermal camera sees costs PSNR '
                'against the fog-free frame: the edge loss %s of the objects for %.1f dB, the target loss %s for %.1f dB, the Laplacian pyramid '
                '%s for %.1f dB. The target loss is the cleaner of the two learned ones (white shapes, no cast); the edge loss stays closer to '
                'the dehazed picture.'
                % (pc(V(PA, 'shown')), V(PL, 'psnr') - V(PA, 'psnr'), pc(V(PB, 'shown')), V(PL, 'psnr') - V(PB, 'psnr'), pc(V(LP, 'shown')), V(PL, 'psnr') - V(LP, 'psnr')),
                '<b>Thermal detail draws outlines, and an outline does not make an object stand out.</b> It restores as many of the lost edges '
                'as the edge loss (%s and %s; plain dehazer %s), yet %s of the objects stand out against %s. It keeps a person recognisable: a '
                'detector still finds %s of the people, and %s and %s in the filled shapes. Filled shapes are for a person who has to spot '
                'something quickly, outlines where the scene itself or a detector matters.'
                % (pc(fa[D_('fuse_detail')]['er_lost_th']), pc(fa[D_('fuse_gmaxc30')]['er_lost_th']), pc(fa[D_('real_v1w')]['er_lost_th']),
                   pc(V(TD, 'shown')), pc(V(PA, 'shown')), pc(V(TD, 'found')), pc(V(PA, 'found')), pc(V(PB, 'found'))),
                '<b>The haze gate is not worth its price.</b> It protects a clear frame (change %.1f to %.1f %% for the edge loss) but then '
                'shows %s of the objects in place of %s, and at night it closes altogether: fog hardly shows in a dark frame, and the people '
                'are gone again (lower rows of Figure 4).'
                % (V(PA, 'clear_change'), V(PAH, 'clear_change'), pc(V(PAH, 'shown')), pc(V(PA, 'shown'))),
                '<b>The renders and the real fog agree on the order</b> (rank correlation %.2f), except that real fog ranks thermal detail '
                'above the edge loss. The worst cases of the edge loss and the target loss are light and dark blotches over tree canopies, '
                'where the thermal frame is strongly textured.' % r_fog,
                '<b>With a flat thermal frame every model is the dehazer again</b> (%s to %s dB), and natural haze is unchanged (%s to %s dB).'
                % (f(min(V(k, 'psnr_flat') for k in (PA, PAH, TD, TDH, PB))), f(max(V(k, 'psnr_flat') for k in (PA, PAH, TD, TDH, PB))),
                   f(min(real(D_(r), 'natural') for _, r, _ in VARIANTS[1:])), f(max(real(D_(r), 'natural') for _, r, _ in VARIANTS[1:])))])
        s += [fig(pic['people'], '<b>Figure 4.</b> People in dense fog on the renders, picked by rule (visible transmission below 0.3, standing '
                                 'out in the thermal frame; a random sample). Columns: hazy input, thermal frame, plain dehazer, edge loss, edge '
                                 'loss + haze gate, thermal detail, thermal detail + haze gate, target loss, fog-free render. The two lower rows '
                                 'are night scenes.', width=W * .7)]

        # ------------------------------------------------------------ learned against traditional fusion
        tr, same = traditional()
        e_, t_, lp, gf, mg = same[PA], same[PB], tr[3], tr[1], tr[0]
        s += [*H(5, 'Learned or traditional fusion'),
              Paragraph('The team\'s earlier fusion work has six methods without training. All six were run on the output of the plain dehazer, '
                        'with their parameters as they were, on every second still of the subset and on the real drone fog:', body),
              table([['Method', 'PSNR / SSIM', 'Objects shown', 'Real fog']]
                    + [[n + ' (learned)', '%.2f / %.3f' % v[:2], pc(v[2]), '%d %%' % g] for n, v, g in (('Edge loss', e_, SC[1][4]), ('Target loss', t_, SC[5][4]))]
                    + [[n, '%.2f / %.3f' % (p_, q_), pc(sh), '%d %%' % g] for n, how, p_, q_, sh, g in tr], [.46, .20, .18, .16], bold_rows=(1, 2, 6)),
              Spacer(1, 6)]
        s += B(['<b>For the same share of objects shown, the learned models keep far more of the picture.</b> The target loss shows %s at '
                '%.1f dB. The closest traditional method, guided filter fusion, shows %s at %.1f dB, and every traditional method that shows '
                'more is at %.1f dB or below.' % (pc(t_[2]), t_[0], pc(gf[4]), gf[2], max(r[2] for r in tr if r[4] > t_[2])),
                '<b>Traditional fusion shows more and replaces the picture</b> (Figure 5). The pyramid shows %s of the objects and %d %% of the '
                'real fog targets, the target loss %s and %d %%; it lays the thermal frame over the whole picture, changes a frame without '
                'haze by %.0f %% of the range against %.1f %%, and has no answer when the thermal frame is missing. It is the baseline in the '
                'tables for that reason: of the six it shows the most on real fog.'
                % (pc(lp[4]), lp[5], pc(t_[2]), SC[5][4], V(LP, 'clear_change'), V(PB, 'clear_change')),
                '<b>Answer:</b> learned fusion where the output has to remain a dehazed picture, which is the case here. Limits: only the '
                'pyramid went through the full scorecard, and none of the six was tuned for fog.'])
        s += [fig(pic['classic'], '<b>Figure 5.</b> Three of the people of Figure 4. Columns: hazy input, thermal frame, plain dehazer, edge loss, '
                                  'target loss, Laplacian pyramid on the plain dehazer, fog-free render.', width=W * .6)]

        # ------------------------------------------------------------ transformer
        mU, mT = js(O / TF[0][1] / 'metrics.json'), js(O / TF[0][2] / 'metrics.json')
        rows, dp, dn, gn = [['Loss', 'Network', 'Held-back renders', 'Transformer less U-Net, dB (95 % interval)', 'Flat thermal', 'Natural haze',
                             'Mean gain, nine real tests', 'Hidden objects shown', 'Real fog']], {}, {}, {}
        for (label, u, t), fog in zip(TF, TF_FOG):
            dp[label], dn[label] = paired_final(t, u), paired(t, u)
            for k, r in enumerate((u, t)):
                e, gn[label, k] = (sub if k == 0 else tfe), gain(r)
                rows.append([label if not k else '', ('NAF U-Net', 'Transformer')[k], '%.2f / %.3f' % tuple(np.mean(list(held_back(r).values()), 0)),
                             '%+.2f (%+.2f to %+.2f)' % dp[label] if k else '', f(e[r + ' (flat thermal)']['psnr']), f(real(r, 'natural')), '%+.2f' % gn[label, k],
                             pc(e[r]['shown_hidden']), '%d %%' % fog[k]])
        d0 = dp[TF[0][0]]
        assert abs(d0[0]) < .3 and d0[1] < 0 < d0[2]
        s += [*H(6, 'A transformer in place of the U-Net'),
              Paragraph('If the network were what holds the results back, a network of another family should move them. The NAF U-Net was '
                        'swapped for the transformer of IASSF (Li et al., %s; %.1f M parameters against %.2f M), trained from scratch on the same '
                        'data, in the same two stages and with the same three losses. It is the inspiration, not a reproduction of the paper; its '
                        'code is not in this branch (academic use only; bench/iassf.py fetches it).'
                        % (link(IASSF_PAPER, 'arXiv 2411.12586'), mT['params'] / 1e6, mU['params'] / 1e6), body),
              table(rows, [.14, .105, .12, .19, .075, .075, .1, .1, .065]), Spacer(1, 6)]
        s += B(['<b>No gain as a dehazer, and it ignores the thermal frame in the same way:</b> %+.2f dB on the held-back renders (interval '
                '%+.2f to %+.2f), %+.2f dB on natural haze; %.2f dB with the thermal frame and %.2f dB with a flat one. The loss changes '
                'that, not the network.' % (d0 + (dn[TF[0][0]][0], tfe[TF[0][2]]['psnr'], tfe[TF[0][2] + ' (flat thermal)']['psnr'])),
                '<b>With the fusion losses it shows fewer of the hidden objects</b> (%s against %s with the edge loss, %s against %s with the '
                'target loss) with a colour cast on people, and it costs more: %.1f frames a second for one pass over a frame against %.1f.'
                % (pc(tfe[TF[1][2]]['shown_hidden']), pc(sub[TF[1][1]]['shown_hidden']), pc(tfe[TF[2][2]]['shown_hidden']), pc(sub[TF[2][1]]['shown_hidden']),
                   mT['fps'], mU['fps']),
                '<b>The data, not the network, is the limit.</b> The one change in this report that moved real haze by more than 1 dB was 1,219 '
                'pairs of natural haze in the training data. Limits: one seed; the transformer was not tuned.'])

        # ------------------------------------------------------------ the papers
        front, s = s, []
        s += [*H(11, 'The papers'),
              Paragraph('Six papers were the starting point for ideas. What was taken from each:', body),
              table([['Paper', 'What was taken', 'Result'],
                     ['A Multimodal Intrinsics-Guided Thermal-Aware Framework for RGB Low-Light Image Enhancement (Melcarne &amp; Dugelay)',
                      'Shot and read noise in linear light, as an addition to the fog generator (--fog v1n). Its training set HDRT was not obtained (terms '
                      'to accept); its thermal gate in the decoder was not run, since no plain dehazer uses the thermal frame at all',
                      'The best render score of all runs (25.23 / 0.845); natural haze unchanged, night haze -2.9 dB'],
                     ['Unsupervised Nighttime Dehazing via Layer Decomposition and Fusion (Jiang &amp; Zhang)',
                      'A glow layer around light sources, as an addition to the fog generator. The method itself was not reimplemented',
                      'No gain: 24.25 / 0.781 on the held-back renders against 24.52 / 0.778, night haze -2.1 dB. Not kept'],
                     ['AdaFusion (degradation-aware fusion); DWTA-Net (temporal aggregation for low-light video); TDF-Net (frequency-aware '
                      'fusion); WREN (Retinex low-light enhancement)',
                      'Nothing run. Degrading the thermal input in training (AdaFusion) has no use while the model ignores the thermal frame; '
                      'WREN\'s loss ignores the overall brightness of the output, the largest part of what the models here lose in PSNR', '']],
                    [.34, .44, .22]), Spacer(1, 4),
              Paragraph('The network of all results is built on a seventh paper, which was not among them: the NAF U-Net is a smaller '
                        'NAFNet (%s; section 2). Section 2 also compares with two studies that trained NAFNet for dehazing.' % REF_NAF, body)]

        # ------------------------------------------------------------ conclusions
        s += [*H(12, 'Conclusions')]
        concl = (['<b>Dehazer: the NAF U-Net on v1 fog + natural-haze pairs.</b> RGB only is enough; the thermal encoder is needed only as the base '
                'for a fusion loss.',
                '<b>The other fusion losses.</b> The target loss without calm surroundings shows a little more (%s of the objects on the '
                'stills, %d %% of the real fog targets) and speckles over textured ground. The edge loss is the mild version (%s, %d %%) '
                'with one dial for strength. Thermal detail draws outlines in place of filled shapes. The haze gate is not worth using '
                'as built: it halves what is shown in fog and switches the thermal frame off at night.'
                % (pc(V(PB, 'shown')), SC[5][4], pc(V(PA, 'shown')), SC[1][4]),
                '<b>Learned fusion is ahead of traditional fusion where the picture has to stay a picture</b> (section 5): at the same share '
                'of objects shown it is 2 dB or more closer to the fog-free frame. The Laplacian pyramid shows more and replaces the picture.',
                '<b>The loss decides what a model does with the thermal frame, and the data decide how well it dehazes.</b> Across five networks, a '
                'transformer, six sets of training data and five fusion losses, the one change that moved real haze by more than 1 dB was adding real hazy pairs.',
                '<b>The Blender renders are a test, not training data</b> (REPORT_data.pdf): they rank networks and fusion losses as real data '
                'does, they do not rank training recipes, and training on them did not help on real haze.'])
        concl[1:1] = fus_concl
        s += B(concl)
        return front + fus_body + s + fus_data

    def data_story():
        ar = sorted(((l, n, final(r), real(r, 'natural'), gain(r)) for l, n, r in ARCH_RUNS), key=lambda x: x[2][0])
        vr = sorted(((l, final(r), real(r, 'natural'), gain(r)) for l, r in V1_RUNS), key=lambda x: x[1][0])
        r_net, r_rec = rank_corr([x[2][0] for x in ar], [x[4] for x in ar]), rank_corr([x[1][0] for x in vr], [x[3] for x in vr])
        r_fog = rank_corr([V(k[0], 'shown') for k in SC], [k[4] for k in SC])
        ft_rows, dnat, dg, dr = [['Model', 'Second stage trained on', 'Natural haze', 'Against the control (95 % interval)', 'Mean gain, nine real tests',
                               'Real fog', 'Held-out renders']], {}, {}, {}
        for (label, runs), fog in zip(FT, FT_FOG):
            for k, r in enumerate(runs):
                d = paired(r, runs[0]) if k else None
                dnat[label, k], dg[label, k], dr[label, k] = d, gain(r) - gain(runs[0]), ft[r]['psnr'] - ft[runs[0]]['psnr']
                ft_rows.append([label if not k else '', FT_DATA[k], f(real(r, 'natural')), '%+.2f (%+.2f to %+.2f)' % d if d else '', '%+.2f' % gain(r),
                             '%d %%' % fog[k], ps(ft[r])])
        mixd, b9d = [dnat[l, 1][0] for l, _ in FT], [dnat[l, 2][0] for l, _ in FT]
        nat_gain = real(REC, 'natural') - hazy['natural']
        s = [Paragraph('Training and test data', title),
             Paragraph('Companion to REPORT.pdf, which describes the models, the tests and the terms used here.', sub_),
             Paragraph('What the work on this branch found out about data: what to train a dehazer on, what the Blender renders (batch_9) are '
                       'worth as a test and as training data, how well the thermal frame must be aligned, and what data is missing.', body),
             Spacer(1, 4),
             table([['', 'Question', 'Answer', 'Page'],
                    ['1', 'Which training data improves real haze?', 'Real pairs of natural haze next to the synthetic fog: %+.1f dB on natural haze, '
                     'where synthetic fog alone is below the hazy input. Sensor noise in the fog generator gives the best render score and nothing '
                     'on real haze' % nat_gain, P_(1)],
                    ['2', 'Do scores on the Blender renders agree with tests on real pictures, with real and with synthetic haze?', 'For choosing a '
                     'network, yes. For a fusion loss they give what it shows and what it costs. For choosing training data or a fog generator, no', P_(2)],
                    ['3', 'Does training on the Blender renders help?', 'No: no change on natural haze in the mix, %+.1f to %+.1f dB alone'
                     % (max(b9d), min(b9d)), P_(3)],
                    ['4', 'How well must the thermal frame be aligned?', 'Within a few pixels: moved by 8 px, most of what a fusion model shows '
                     'is no longer at its place', P_(4)],
                    ['5', 'What data is missing?', 'Real fog with a registered thermal frame and a haze-free reference', P_(5)]],
                   [.04, .33, .57, .06]), Spacer(1, 4)]

        # ------------------------------------------------------------ training data
        rows = [['Training data', 'Natural haze', 'Video', 'Night haze', 'I-HAZE', 'O-HAZE', 'Held-back renders'],
                ['Untouched hazy input'] + [f(hazy[k]) for k in ('natural', 'video', 'night', 'ihaze', 'ohaze')] + ['%.2f / %.3f' % hazy_final]]
        rows += [[l] + [f(real(r, k)) for k in ('natural', 'video', 'night', 'ihaze', 'ohaze')] + ['%.2f / %.3f' % final(r)] for l, r in V1_RUNS]
        nat = [real(r, 'natural') for r in (RECD, REC, V1N)]
        s += [*H(1, 'Which training data improves real haze'),
              Paragraph('One network, the NAF U-Net, with six sets of training data. The one every later model starts from is v1 fog plus natural-haze pairs, RGB '
                        'only (bold in the table):', body),
              tiles([('Natural haze, PSNR', f(real(REC, 'natural')) + ' dB', 'hazy input %s dB' % f(hazy['natural'])),
                     ('Renders (held-back), PSNR', f(final(REC)[0]) + ' dB', 'hazy input %s dB' % f(hazy_final[0])),
                     ('Renders (held-back), SSIM', f(final(REC)[1], 3), 'hazy input %s' % f(hazy_final[1], 3)),
                     ('Night haze, PSNR', f(real(REC, 'night')) + ' dB', 'hazy input %s dB' % f(hazy['night']))]),
              Spacer(1, 9),
              fig(c_sum, '<b>Figure 1.</b> Gain over the untouched hazy input, in dB of PSNR. v1 fog + natural-haze pairs improves all four tests. v1 fog '
                         'alone makes natural haze slightly worse; the sensor-noise variant has the best render '
                         'score and falls below the input on night haze.'),
              Paragraph('All six, PSNR in dB; the held-back renders are PSNR / SSIM:', body),
              table(rows, [.37, .105, .09, .10, .09, .09, .155], bold_rows=(6,)), Spacer(1, 6)]
        s += B(['<b>Natural-haze pairs are the one thing that moved natural haze:</b> %s to %s dB with them, %s and %s dB without (hazy input: %s).'
                % (f(min(nat)), f(max(nat)), f(real(START, 'natural')), f(real('pre_v1/A_fusion/naf_dual', 'natural')), f(hazy['natural'])),
                '<b>The thermal encoder is not needed for dehazing.</b> With and without it, v1 + natural pairs is level on every test.',
                '<b>Sensor noise in the fog generator (v1n) gives the best render score:</b> %s against %s. It is shot and read noise in linear light, '
                'an idea from one of the papers; the renders are noisy at night and the Gaussian noise of v1 is too weak to teach denoising. It costs '
                '%.1f dB on the night-haze test, where it leaves the frames too bright, and does not improve natural haze. Use it (--fog v1n) where '
                'the render score is what counts.' % ('%.2f / %.3f' % final(V1N), '%.2f / %.3f' % final(RECD), real(RECD, 'night') - real(V1N, 'night')),
                '<b>Haze-machine pairs help only their own tests</b> (O-HAZE %s dB) and cost %.1f dB on the renders.'
                % (f(real(MIX, 'ohaze')), final(RECD)[0] - final(MIX)[0])])
        s += [fig(ex, '<b>Figure 2.</b> Two stills of the batch_9 subset with the PSNR of each frame against the fog-free render, and one real '
                                    'drone fog frame (AWMM, no reference). In the night still the plain v1 model leaves the sensor noise in; the v1n model '
                                    'removes it. The thermal frame shows the people in the real fog clearly, but no plain dehazer draws on it.', width=W * .68)]

        ho, det = held_out_pairs(), detection()
        an = [(l, n, final(r)[0], synthetic(r), ho['/'.join(r.split('/')[-3:])], real(r, 'natural'), gain(r)) for l, n, r in ARCH_RUNS]
        an.sort(key=lambda x: x[2])
        b9 = [x[2] for x in an]
        vs = [synthetic(r) for l, r in sorted(V1_RUNS, key=lambda x: final(x[1])[0])]
        r_syn = rank_corr([x[1][0] for x in vr], vs)
        r_nat = rank_corr([x[1][0] for x in vr], [x[2] for x in vr])
        fm = [(SC[k][1], SC[k][0]) for k in (0, 1, 3, 5, 6)]    # plain dehazer, edge loss, thermal detail, target loss, Laplacian pyramid
        dl, dm = det['llvip']['table']['people'], det['m3fd']['table']['people']
        r_ap = [rank_corr([V(k, 'shown') for _, k in fm], [t[k]['ap50'] for _, k in fm]) for t in (dl, dm)]
        r_ps = [rank_corr([V(k, 'psnr') for _, k in fm], [t[k]['psnr'] for _, k in fm]) for t in (dl, dm)]
        s += [*H(2, 'The Blender renders as a test'),
              Paragraph('A render score is worth something if it orders models as tests on real pictures do. Two kinds of such tests exist here. '
                        '<b>Real haze:</b> the nine sets with a reference, and for fusion the 23 real drone fog frames. <b>Synthetic haze on real '
                        'pictures:</b> v1 fog on %d frames of the LLVIP test split (seven street cameras at night that no model trained on), on 120 '
                        'public pairs from 42 scenes held out of training (drone and ground views, day and night; the networks only, since the '
                        'training recipes hold out different scenes), and for fusion on the %d held-out M3FD frames with labelled people. The '
                        'table gives the rank correlation between the render score and each test: +1 is the same order, -1 the reverse.'
                        % (det['llvip']['frames'], det['m3fd']['frames']), body),
              KeepTogether([table([['Models compared', 'Render score', 'Against real haze', 'Against synthetic haze on real pictures'],
                     ['Five networks', 'PSNR, held-back renders', '%+.1f natural haze, %+.1f mean gain over the nine real tests'
                      % (rank_corr(b9, [x[5] for x in an]), rank_corr(b9, [x[6] for x in an])),
                      '%+.1f LLVIP, %+.1f held-out pairs' % (rank_corr(b9, [x[3] for x in an]), rank_corr(b9, [x[4] for x in an]))],
                     ['Six sets of training data, one network', 'PSNR, held-back renders', '%+.1f natural haze, %+.1f mean gain over the nine real tests'
                      % (r_nat, r_rec), '%+.1f LLVIP' % r_syn],
                     ['Fusion: plain dehazer, three fusion losses, Laplacian pyramid', 'Objects shown, batch_9 subset',
                      '%+.1f thermal targets on real drone fog (ten rows of the scorecard)' % r_fog,
                      '%+.1f people found by a detector on LLVIP, %+.1f on M3FD' % tuple(r_ap)],
                     ['The same five', 'PSNR against the fog-free frame, batch_9 subset', 'No reference exists',
                      '%+.1f PSNR on LLVIP, %+.1f on M3FD' % tuple(r_ps)]],
                    [.25, .2, .28, .27])]), Spacer(1, 6),
              Paragraph('<b>Between networks the renders agree with both.</b> PSNR in dB:', body),
              table([['Network', 'Held-back renders', 'v1 fog on LLVIP', 'v1 fog on held-out pairs', 'Natural haze', 'Mean gain, nine real tests']]
                    + [[l, f(a), f(b), f(c), f(d), '%+.2f' % e] for l, n, a, b, c, d, e in an], [.28, .15, .13, .16, .12, .16]), Spacer(1, 6),
              Paragraph('<b>Between training recipes of one network they agree with neither.</b> The NAF U-Net with six sets of training data, in '
                        'the order of the render score:', body),
              table([['Training data', 'Held-back renders', 'v1 fog on LLVIP', 'Natural haze', 'Mean gain over the nine real tests']]
                    + [[l, '%.2f / %.3f' % fp, f(sy), f(nh), '%+.2f' % mg] for (l, fp, nh, mg), sy in zip(vr, vs)], [.40, .17, .14, .12, .17]), Spacer(1, 6)]
        s += B(['The best render score (sensor noise in the fog generator, %.2f dB) comes with a mean gain of %+.1f dB on real haze and the '
                'lowest score on synthetic haze (%.2f dB). The largest gain on real haze (all real pairs, %+.1f dB) has the lowest render score. '
                'Over the six, the order on the renders is the reverse of the order of the mean gain on real haze (eight of the nine real tests '
                'are haze-machine scenes; on natural haze alone the recipes with natural pairs are level).'
                % (final(V1N)[0], gain(V1N), synthetic(V1N), gain(MIX)),
                '<b>The synthetic test is not neutral between recipes:</b> its fog is the v1 generator, so the recipes trained on v1 fog alone score '
                'highest there, and its night scenes favour a model with a thermal encoder (v1 only: %.2f dB with the thermal frame, %.2f dB '
                'without the encoder).' % (synthetic('pre_v1/A_fusion/naf_dual'), synthetic(START)),
                '<b>For fusion the renders are the only test with a reference.</b> What they say about cost holds elsewhere: PSNR against the '
                'fog-free frame falls in the same order on the renders, on LLVIP and on M3FD. What they say about how much a model shows holds '
                'on real drone fog and on the night frames of LLVIP, where a detector finds more people the more objects stand out on the '
                'renders. It does not hold on M3FD (day, overcast and night; eight groups of frames, wide intervals): there the edge loss and '
                'thermal detail help the detector most and the two that show most, the target loss and the pyramid, help least. Thermal detail '
                'is underrated by the renders throughout: few objects stand out there (%s), yet real drone fog and the detector rank it with '
                'the edge loss and the target loss (REPORT.pdf, sections 4 and 7).' % pc(V(TD, 'shown')),
                '<b>Consequence:</b> use the renders to choose a network, and to see how much a fusion loss shows and what it costs. Whether what '
                'is shown helps has to be checked on real pictures. A change to the training data or the fog generator should not be accepted '
                'on a render gain alone, and not on a synthetic-haze gain either: real haze has to decide.'])

        s += [*H(3, 'The Blender renders as training data'),
              Paragraph('This is the only place where a model was trained on a Blender render. Four kinds of model were each trained three ways, as a '
                        'second stage of 10,000 steps: on the public mix as before (the control), with batch_9 added as 18 % of the samples, and on '
                        'batch_9 alone. Every fifth scenario of batch_9 was kept out of training (294 stills of 49 scenarios; 1,170 stills to train '
                        'on). The models were then scored on real haze.', body),
              table(ft_rows, [.20, .16, .09, .20, .12, .08, .15]), Spacer(1, 6)]
        s += B(['<b>Adding batch_9 to the training mix did not change natural haze:</b> %+.2f to %+.2f dB against the control, and the interval '
                'includes zero for three of the four kinds of model.' % (min(mixd), max(mixd)),
                '<b>Training on batch_9 alone made real haze worse:</b> %+.1f to %+.1f dB on natural haze for every kind of model, and a smaller gain '
                'over the nine real tests (%+.1f to %+.1f dB against the control).' % (max(b9d), min(b9d), max(dg[l, 2] for l, _ in FT), min(dg[l, 2] for l, _ in FT)),
                '<b>On real drone fog nothing improves,</b> and with batch_9 alone the pictures get darker and flatter.',
                '<b>The fine-tuning itself worked:</b> on the held-out renders the same models gain %+.1f to %+.1f dB. These stills are new scenarios '
                'in the same four Blender worlds, so this shows the models learned the renders, not that they dehaze better.'
                % (min(dr[l, k] for l, _ in FT for k in (1, 2)), max(dr[l, k] for l, _ in FT for k in (1, 2)))])
        s += [Paragraph('<b>Answer: no.</b> Training on the renders did not improve any of the four kinds of model on real haze, and replacing the '
                        'public data with them cost 0.7 to 1 dB. Limits: one seed per run; batch_9 has four worlds; the real haze sets have no thermal '
                        'frame. The batch_9 scores of the fine-tuned models are not blind and are reported nowhere else.', body)]

        # ------------------------------------------------------------ alignment
        s += [KeepTogether([*H(4, 'How well the thermal frame must be aligned'),
              Paragraph('Every fusion model of REPORT.pdf was also run with the thermal frame moved by 8 px (of 1280 x 1024). An object counts as '
                        'shown when it stands out from its surroundings at its true place.', body),
              table([['Model', 'Objects shown, aligned', 'Still at their place, thermal frame moved by 8 px']]
                    + [[label, pc(V(k, 'shown')), pc(V(k, 'shown_shift'))] for k, label, kind, run, fog in SC if 'shown_shift' in sc[k]],
                    [.40, .25, .35]), Spacer(1, 6)])]
        s += B(['<b>Every method needs the two cameras registered.</b> With 8 px of error the edge loss falls from %s to %s and the target loss from '
                '%s to %s, below the plain dehazer; the traditional pyramid falls from %s to %s. The objects are still drawn, next to where '
                'they are.' % (pc(V(PA, 'shown')), pc(V(PA, 'shown_shift')), pc(V(PB, 'shown')), pc(V(PB, 'shown_shift')), pc(V(LP, 'shown')),
                              pc(V(LP, 'shown_shift'))),
                '<b>For training data</b> the same holds: the public visible + thermal pairs used here are registered, and pairs that are not would '
                'teach a fusion loss to draw objects at the wrong place. No model was trained on misaligned pairs, so how much error training '
                'tolerates is not measured.'])

        s += [*H(5, 'What data is missing'),
              Paragraph('No set here has real fog, a registered thermal frame and a haze-free reference together: the real haze sets have no thermal '
                        'frame, the real drone fog (AWMM) has no reference, and the renders do not rank training recipes as real haze does. Eight of the '
                        'nine real tests are haze-machine scenes. The suggestion is one or a few visible + thermal camera pairs at fixed spots that get '
                        'haze or fog from time to time, recording over a longer period: real hazy frames from both cameras, registered once, with the same '
                        'view on a clear day as the reference.', body)]
        s += B(['<b>Match each reference to its hazy frame by time of day and light.</b> In RW2AH the light and shadows differ, which caps any score.',
                '<b>Keep whole views out of training for testing,</b> and prefer natural haze to a haze machine.',
                '<b>Use it first as the missing test</b> for dehazing and fusion with a thermal frame on real fog; for training it would go next to '
                'the public pairs, as the natural-haze pairs do now.'])
        s += [Paragraph('The sets behind the numbers', h2)]
        s += B(['<b>RW2AH</b> is the set behind every "natural haze" number: 1,758 pairs of natural haze with a haze-free reference from 465 fixed webcam '
                'views, published with "Guided Real Image Dehazing using YCbCr Color Space" (AAAI 2025; %s, downloaded from the re-upload %s). The '
                'published split shares views between train and test, so it was split again by view: 1,356 pairs to train on, 402 to test on.'
                % (link(RW2AH_GITHUB), link(RW2AH_COPY))])
        return s

    def fusion_story():
        from bench.scorecard import summary
        det, vid, pf = detection(('llvip', 'm3fd', 'rddts', 'stf')), js(O / 'video_batch10.json'), fusion_figures()
        vt, clips, sc2, rf = vid['table'], list(csv.DictReader(open(CLIPS / 'clips.csv'))), summary(O / 'scorecard_choice.json', quiet=True), real_fog()
        M = [(k, l) for k, l, _ in CHOICE]
        PL, PA, PA3, TD, PB, PBE, PBC, PBG, LP = [k for k, _ in M]
        fog = {k: rf[r or 'laplacian_pyramid'] for k, _, r in CHOICE}
        V = lambda k, key: sc2[k][key][0]
        vv = lambda k, q: vt[k][q][0]
        dt = lambda name, cls, k, q='ap50': det[name]['table'][cls][k].get(q) if k in det[name]['table'][cls] else None

        def line(label, fn, fmt, best=max):
            """A row of the overview: the value of every model, the best of the seven candidates in bold."""
            v = [fn(k) for k, _ in M]
            top = best(x for x in v[1:8] if x is not None)
            return [label] + [('' if x is None else ('<b>%s</b>' if 1 <= i <= 7 and x == top else '%s') % fmt(x)) for i, x in enumerate(v)]
        p1, p0, db, f3 = (lambda x: '%.0f %%' % (100 * x)), (lambda x: '%d %%' % x), (lambda x: '%.2f' % x), (lambda x: '%.3f' % x)
        head = [l for _, l in M]
        widths = [.253] + [.083] * 9
        t_cmp = table([[''] + head,
                       line('PSNR against the fog-free frame, nine clips (dB)', lambda k: vv(k, 'psnr'), db),
                       line('PSNR without a thermal frame, 244 stills (dB)', lambda k: V(k, 'psnr_flat'), db),
                       line('A frame without haze after the model, stills (dB)', lambda k: V(k, 'clear_psnr'), db),
                       line('Annotated objects that stand out, clips', lambda k: vv(k, 'shown'), p1),
                       line('of those the fog hides, stills', lambda k: V(k, 'shown_hidden'), p1),
                       line('Edges of the thermal frame that are shown, clips', lambda k: vv(k, 'er_th'), p1),
                       line('Thermal targets shown on real drone fog', lambda k: fog[k], p0),
                       line('People found by a detector, AP50: LLVIP at night', lambda k: dt('llvip', 'people', k), f3),
                       line('People, AP50: M3FD', lambda k: dt('m3fd', 'people', k), f3),
                       line('Wrong detections of people per frame, LLVIP', lambda k: dt('llvip', 'people', k, 'wrong'), db, min),
                       line('Vehicles on real drone haze without a thermal frame, AP50', lambda k: dt('rddts', 'vehicles', k), f3),
                       line('Objects at their place with the thermal frame moved 8 px, stills', lambda k: V(k, 'shown_shift'), p1),
                       line('Flicker between frames, clips (% of the range)', lambda k: vv(k, 'flicker'), db, min),
                       line('An object appears or disappears, per object and second', lambda k: vv(k, 'flips'), db, min),
                       line('Real fog from a car, weak thermal frame: people, AP50', lambda k: dt('stf', 'people', k), f3),
                       line('the same: wrong detections of people per frame', lambda k: dt('stf', 'people', k, 'wrong'), db, min)], widths)

        mD = js(O / RECD / 'metrics.json')
        iv = lambda t, k='d_first': '%+.3f (%+.3f to %+.3f)' % (t[k], t[k + '_lo'], t[k + '_hi'])
        dv = lambda k, q, m=1: ('%+.0f (%+.0f to %+.0f)' if m == 100 else '%+.2f (%+.2f to %+.2f)') % tuple(m * x for x in vt[k][q][1:4])
        up = lambda k, q: '%d of %d' % tuple(vt[k][q][4:6])
        L, Mp, Mv, R = det['llvip']['table']['people'], det['m3fd']['table']['people'], det['m3fd']['table']['vehicles'], det['rddts']['table']['vehicles']
        Sp, Sv = det['stf']['table']['people'], det['stf']['table']['vehicles']
        pcl = vt['per clip']
        cl = lambda k, q, n: pcl[k][q][n - 1]                   # value of clip number n
        dcl = lambda k, q, n: cl(k, q, n) - cl(PL, q, n)
        PK = PICKED
        ox, om = {k: js(ONNX / ('check_%s.json' % k)) for k in ('stills', 'clips', 'fog')}, js(ONNX / 'fusion_1280x1024.json')
        mb = lambda name: (ONNX / name).stat().st_size / 2 ** 20
        spd = {r['label']: r for r in js(O / 'speed.json')['rows']}     # speed.py: what a frame costs, as the models were tested

        fast = ('%.1f' % spd[PK]['gpu_fps'], '%.1f' % spd[PK + ', half size + detail']['gpu_fps'], spd[SMALL_PICK]['params'] / 1e6,
                spd[SMALL_PICK]['gpu_fps'])
        rows = [['7', '<b>Choosing one fusion model.</b> Seven versions of the NAF U-Net (the edge loss at two weights, thermal detail, four '
                      'versions of the target loss) on stills, clips, a detector, real drone fog and real fog from a car',
                 'The target losses show the most of the thermal frame; taking only objects with calm surroundings removes the speckle '
                 'of the target loss and keeps most objects. With a weak, unregistered thermal frame every fusion model does harm', P_(7)],
                ['8', '<b>The chosen model</b>, and what it gives where the visible frame holds nothing', 'The target loss with calm '
                 'surroundings. On an empty visible frame it marks the warm objects and does not show the thermal picture', P_(8)],
                ['9', '<b>The ONNX file</b> of the chosen model', 'The whole 1280 x 1024 frame with the tiling inside, and the network '
                 'alone. Outputs match the PyTorch model to within rounding', P_(9)],
                ['10', '<b>Faster models.</b> The chosen model on the frame at half size; twelve small networks for a frame in one pass',
                 'Three models. Quality: the chosen model, %s frames a second on a desktop GPU. Its speed setting: half size with the '
                 'detail added back, %s. Embedded: a small network (%.2f M parameters, %.0f frames a second) that shows nearly as much '
                 'of the thermal frame and dehazes about 1 dB less well' % fast, P_(10)]]
        last = ['13', '<b>Data needed to reproduce the results</b>', 'Two Blender batches and five public sets for the comparison; four '
                'more public sets to train the models again', P_(13)]
        concl = ['<b>The fusion model chosen is the target loss with calm surroundings</b> (section 8): %s of the objects stand out in '
                 'the clips and %d %% of the thermal targets on real drone fog, without the speckle of the target loss. Where the visible '
                 'frame holds nothing it marks the warm objects; it does not show the thermal picture.' % (pc(vv(PK, 'shown')), fog[PK]),
                 '<b>Three models are the outcome</b> (section 10): the chosen model for quality (%s frames a second on a desktop GPU), '
                 'its speed setting at half size (%s), and a small network for embedded hardware (%.2f M parameters, %.0f frames a '
                 'second).' % fast]
        s = []

        # ------------------------------------------------------------ choosing one fusion model
        reg = js(Path('data/public/stf/fir_to_rgb.json'))
        fam = (PB, PBE, PBC, PBG)
        rng = lambda fn, ks=fam, fmt='%.3f': '%s to %s' % (fmt % min(fn(k) for k in ks), fmt % max(fn(k) for k in ks))
        s += [*H(7, 'Choosing one fusion model'),
              Paragraph('Seven versions of the fusion losses of section 4 were compared for the choice of one: the edge loss at two weights, '
                        'thermal detail and four versions of the target loss. All are the same network (NAF U-Net with a thermal encoder, '
                        '%.2f M parameters, %.1f frames a second at 1280 x 1024 on the RTX 4070 SUPER, in the %d tiles of the tests). '
                        '<b>Stills:</b> the 244 renders of batch_9. <b>Clips:</b> the nine videos of batch_10, 1,080 frames. <b>Detector:</b> a '
                        'COCO detector on the outputs, against labelled people and vehicles on LLVIP and M3FD frames that were not trained on, '
                        'with v1 fog put on them, and on real drone haze without a thermal frame (RDDTS). <b>Real drone fog:</b> 23 frames with '
                        'a thermal frame and no reference (AWMM). <b>Real fog from a car:</b> %d frames of SeeingThroughFog, where the thermal '
                        'frame is weak and not registered.'
                        % (mD['params'] / 1e6, spd[PK]['gpu_fps'], om['tiles'], det['stf']['frames']), body),
              CondPageBreak(140), t_cmp,
              Paragraph('Bold: the best of the seven candidates. An object stands out when its brightness differs from its surroundings; an '
                        'outline hardly changes that, so this measure counts little of what thermal detail draws. LLVIP, M3FD: %d and %d frames. '
                        'Real drone haze: %d photographs.' % (det['llvip']['frames'], det['m3fd']['frames'], det['rddts']['frames']), small),
              Spacer(1, 4)]
        s += B(['<b>The four target losses and the edge loss at three times the weight show the most of the thermal frame.</b> In the clips '
                '%s of the annotated objects stand out with the target loss, %s with calm surroundings, %s with gain 1 and %s with the '
                'edge loss x 3 (edge loss %s, plain dehazer %s). The target losses are above the plain dehazer in every clip (%s).'
                % (pc(vv(PB, 'shown')), pc(vv(PBC, 'shown')), pc(vv(PBG, 'shown')), pc(vv(PA3, 'shown')), pc(vv(PA, 'shown')), pc(vv(PL, 'shown')),
                   up(PBC, 'shown')),
                '<b>Calm surroundings removes the speckle of the target loss; gain 1 only dims it</b> (Figure 7). The target loss costs most '
                'where the thermal frame is full of contrast: %+.1f dB against the plain dehazer over the tree line in snow at night, with '
                'calm surroundings %+.1f dB, with gain 1 %+.1f dB. Over all clips the target loss costs %.2f dB, calm surroundings %.2f and '
                'gain 1 %.2f, and flicker falls from %.2f %% of the range to %.2f and %.2f (plain dehazer %.2f).'
                % (dcl(PB, 'psnr', 7), dcl(PBC, 'psnr', 7), dcl(PBG, 'psnr', 7), -vt[PB]['psnr'][1], -vt[PBC]['psnr'][1], -vt[PBG]['psnr'][1],
                   vv(PB, 'flicker'), vv(PBC, 'flicker'), vv(PBG, 'flicker'), vv(PL, 'flicker')),
                '<b>What calm surroundings gives up is mostly thermal texture:</b> %s of the edges of the thermal frame against %s, and %d %% '
                'of the thermal targets on real drone fog against %d %%. People and vehicles stay: %s of the objects that the fog hides stand '
                'out (target loss %s), and people at night are found as often. Among trees it takes some objects out as well (forest in '
                'thaw: %s stand out, with the target loss %s).'
                % (pc(vv(PBC, 'er_th')), pc(vv(PB, 'er_th')), fog[PBC], fog[PB], pc(V(PBC, 'shown_hidden')), pc(V(PB, 'shown_hidden')),
                   pc(cl(PBC, 'shown', 4)), pc(cl(PB, 'shown', 4))),
                '<b>The others.</b> The edge loss changes the picture least (%.2f dB in the clips) and its objects come and go the most; at '
                'three times the weight it flickers the most of the seven. Thermal detail draws outlines, which a detector reads well at '
                'night and the eye does not find at a glance. The edge term added to the target loss tints the shapes violet and changes '
                'little.' % -vt[PA]['psnr'][1],
                '<b>The detector prefers the target losses at night and the edge loss on M3FD.</b> On LLVIP all seven are above the plain '
                'dehazer (AP50 %.3f) and above the fog-free frame (%.3f). On M3FD (day, overcast and night; eight groups of frames, wide '
                'intervals) the edge loss gains %s for people; the target losses gain %s, with about twice the wrong detections of the '
                'plain dehazer.'
                % (L[PL]['ap50'], L['fog-free frame']['ap50'], iv(Mp[PA]), rng(lambda k: Mp[k]['d_first'], fmt='%+.3f')),
                '<b>A poor thermal frame does harm, and the cameras have to be registered.</b> On the real fog from a car the thermal frame '
                'uses 36 of its 255 levels in dense fog and is not registered (%s of the labelled pedestrians lie within 16 px of their warm '
                'shape). No fusion model gains there, and each loses in proportion to what it draws: a warm person appears a second time '
                'beside the visible one. Gain 1 and calm surroundings lose least among the target losses. On the renders, with the thermal '
                'frame moved by 8 px, %s to %s of the objects are still at their place.'
                % (pc(reg['fog_check']['within_16px']), pc(min(V(k, 'shown_shift') for k, _ in M[1:8])), pc(max(V(k, 'shown_shift') for k, _ in M[1:]))),
                '<b>Without a thermal frame the target losses and thermal detail are still the dehazer</b> (%s dB on the stills, plain '
                'dehazer %.2f). The edge loss loses %.1f dB.'
                % (rng(lambda k: V(k, 'psnr_flat'), (*fam, TD), '%.2f'), V(PL, 'psnr_flat'), V(PL, 'psnr_flat') - V(PA, 'psnr_flat'))])
        s += [Spacer(1, 6),
              fig(pf['video'], '<b>Figure 6.</b> One frame from three clips of batch_10, cut around the figures: town at night (fog visibility '
                               '145 m), forest at dusk (110 m), field in snow at dusk from straight above (190 m).', width=W),
              fig(pf['cost'], '<b>Figure 7.</b> Where the target loss costs the most, one frame from three clips: town in snow by day, tree line '
                              'in snow at night, town at night with lamps. The target loss draws the pattern of snow patches as speckle; calm '
                              'surroundings leaves it as the dehazer has it and still lifts the car in the top row.', width=W),
              fig(pf['fog'], '<b>Figure 8.</b> Three real drone fog frames (AWMM). No reference exists.', width=W)]

        # ------------------------------------------------------------ the chosen model
        s += [*H(8, 'The chosen model'),
              Paragraph('<b>The target loss with calm surroundings</b> (run fuse_target_sparse). The aim was the most information in one '
                        'picture: what can be read from it about the scene and about what the thermal camera sees.', body),
              tiles([('Objects that stand out, clips', pc(vv(PK, 'shown')), 'plain dehazer %s' % pc(vv(PL, 'shown'))),
                     ('Thermal targets, real drone fog', '%d %%' % fog[PK], 'plain dehazer %d %%' % fog[PL]),
                     ('People at night, AP50 (LLVIP)', '%.3f' % L[PK]['ap50'], 'plain dehazer %.3f' % L[PL]['ap50']),
                     ('PSNR, clips', '%.2f dB' % vv(PK, 'psnr'), 'plain dehazer %.2f dB' % vv(PL, 'psnr'))]), Spacer(1, 8)]
        s += B(['<b>It shows nearly as much of the thermal frame as the target loss, at a lower cost.</b> %s of the objects stand out '
                'in the clips against %s, and people at night are found as often. It costs %.2f dB in the clips where the target loss costs '
                '%.2f, and %.1f dB on a frame without haze where the target loss costs %.1f.'
                % (pc(vv(PK, 'shown')), pc(vv(PB, 'shown')), -vt[PK]['psnr'][1], -vt[PB]['psnr'][1],
                   V(PL, 'clear_psnr') - V(PK, 'clear_psnr'), V(PL, 'clear_psnr') - V(PB, 'clear_psnr')),
                '<b>It draws objects and leaves texture alone.</b> The speckle over snow and trees, the main fault of the target loss, is gone '
                '(Figure 7), it flickers less, and its shapes have no colour cast.',
                '<b>It fails safe.</b> Without a thermal frame it is the unchanged dehazer (%.2f dB on the stills against %.2f), and with the '
                'weak, unregistered thermal frame of the car recordings it loses less than the target loss (people AP50 %.3f against %.3f).'
                % (V(PK, 'psnr_flat'), V(PL, 'psnr_flat'), Sp[PK]['ap50'], Sp[PB]['ap50']),
                '<b>What is given up.</b> Against the target loss: thermal texture, %d points of the thermal targets on real drone fog and '
                'some objects among trees. Against the edge loss: %.2f dB in the clips and the detector\'s gain on M3FD by day. Against the '
                'plain dehazer: %.1f times the flicker. Gain 1 is the alternative where the thermal frame is poor, the edge loss where the '
                'picture has to stay closest to what the visible camera sees.'
                % (fog[PB] - fog[PK], vv(PA, 'psnr') - vv(PK, 'psnr'), vv(PK, 'flicker') / vv(PL, 'flicker')),
                '<b>Limits.</b> One seed per model. Nine clips and eight groups of M3FD frames are few: the differences between the four '
                'target losses on the detector are inside their intervals. No real fog with a registered thermal frame and labels was at '
                'hand: the drone fog frames have no labels, the car recordings no registration.'])

        # where the visible frame holds nothing (noinfo.py; the hidden objects are those of the scorecard of section 10)
        ni, fsc = js(LOOK / 'noinfo/noinfo.json'), js(O / 'fast_scorecard.json')
        assert ni['runs'] == ['plain dehazer', 'quality model', 'embedded model']
        hid = lambda m: '%d of %d' % tuple(sum(r['scores'][m]['shown_hidden_' + q] for r in fsc['per_image']) for q in 'nd')
        kinds = list(ni['sets'])
        three = lambda key, col, fmt: ' / '.join(fmt % ni['sets'][k][key][col] for k in kinds)
        nrow = lambda label, key, case, fmt: [label, three(key, 'thermal frame', fmt)] + [three(key, '%s | %s' % (case, m), fmt) for m in ni['runs']]
        s += [Paragraph('Where the visible frame holds nothing', h2),
              Paragraph('Two checks of what the model gives when only the thermal camera sees anything: the objects that the rendered fog '
                        'hides (less than 10 %% of their light reaches the camera), and whole frames whose visible input was replaced by a '
                        'flat fog-grey frame and by a black one, with the real thermal frame (%d renders / %d LLVIP frames / %d frames of '
                        'real drone fog). The embedded model is that of section 10.' % tuple(ni['sets'][k]['frames'] for k in kinds), body),
              KeepTogether([table([['', 'Thermal frame itself', 'Plain dehazer', 'Quality model', 'Embedded model'],
                     ['Objects hidden by the rendered fog that stand out, 244 stills', '', hid('U-Net, plain'),
                      hid('U-Net, target loss, calm surroundings'), hid('fast d2 w16')],
                     nrow('Flat fog-grey input: thermal targets that stand out (%)', 'shown', 'flat fog', '%.0f'),
                     nrow('Black input: thermal targets that stand out (%)', 'shown', 'black', '%.0f'),
                     nrow('Flat fog-grey input: contrast of the output', 'contrast', 'flat fog', '%.2f')],
                    [.36, .16, .16, .16, .16]), Spacer(1, 6)])]
        s += B(['<b>It marks what stands out in the thermal frame; it does not show the thermal picture.</b> On a flat input the output '
                'has less than a fifth of the contrast of the thermal frame: warm objects, people and some outlines on a frame that is '
                'otherwise empty (Figure 10). Ground, parked cars and buildings are not drawn. That is what the loss asks for. An object '
                'hidden by fog is drawn where the thermal frame shows it clearly and faintly or not at all where it is faint there (Figure 9).',
                '<b>The embedded model passes more of the thermal frame on</b>, as grey patches, and gives a less even picture. '
                '<b>A black input gives less</b>: thin bright marks on black; no model here was trained to brighten a dark frame.',
                '<b>Limits.</b> Neither input occurs in training, and on a flat frame a faint mark already counts as standing out, so these '
                'shares cannot be compared with those on real foggy frames. Where the visible frame is empty, the thermal frame itself '
                'shows more than any of the three.'])
        s += [fig(pf['hidden'], '<b>Figure 9.</b> Three objects that the rendered fog hides, 256 px crops of the stills. From the left: hazy '
                                'input, thermal frame, plain dehazer, quality model, embedded model, fog-free render.', width=W * .7),
              fig(pf['flat'], '<b>Figure 10.</b> The visible input replaced by a flat fog-grey or a black frame. From the left: the scene as '
                              'the visible camera recorded it (not given to the model), the input, the thermal frame, quality model, '
                              'embedded model. Rows: people at night (LLVIP) with a grey and with a black input, real drone fog (AWMM).',
                  width=W * .68)]

        # ------------------------------------------------------------ the ONNX file
        s += [*H(9, 'The ONNX file'),
              Paragraph('bench/export_onnx.py writes the chosen model as two files in out/onnx, opset %d, all values float32 '
                        'in 0 to 1, channels first.' % om['opset'], body),
              table([['File', 'Input: hazy', 'Input: thermal', 'Output: fused', 'What it holds'],
                     ['fusion_1280x1024.onnx (%.0f MB)' % mb('fusion_1280x1024.onnx'), '1 x 3 x 1024 x 1280, RGB',
                      '1 x 1 x 1024 x 1280, white = warm, on the grid of the visible frame', '1 x 3 x 1024 x 1280, RGB',
                      'The model as every test here ran it: the frame in %d tiles of %d px that overlap by %d px, blended inside the graph'
                      % (om['tiles'], om['tile'], om['overlap'])],
                     ['fusion_tile.onnx (%.0f MB)' % mb('fusion_tile.onnx'), 'n x 3 x h x w', 'n x 1 x h x w', 'n x 3 x h x w',
                      'The network alone, for any batch and any size in steps of 8 px; the caller cuts and blends the tiles']],
                    [.19, .15, .2, .15, .31]), Spacer(1, 5),
              Paragraph('<b>The tiling is part of the model.</b> The network weighs its channels by their mean over the picture it is given, '
                        'so its output depends on the size of that picture; it was trained on 256 px crops, and every number in the reports '
                        'comes from 256 px tiles. A whole frame in one pass is faster and is a different, untested model. The thermal frame '
                        'has to be registered to the visible one before it goes in.', body),
              Paragraph('<b>Test.</b> On %d stills, %d frames of the clips and the %d real drone fog frames the ONNX files are %.4f of 255 '
                        'from the PyTorch model in the mean and %.2f at most, and the PSNR against the fog-free frame is the same to two '
                        'decimals (%.2f dB on the stills): the picture of the tested model to well within one step of an 8-bit value. '
                        'onnxruntime ran on the CPU (%.0f s a frame); no speed on a GPU was measured for the ONNX files.'
                        % (ox['stills']['frames'], ox['clips']['frames'], ox['fog']['frames'], max(ox[k]['mean_gap'] for k in ox),
                           max(ox[k]['max_gap'] for k in ox), ox['stills']['psnr_onnx'], ox['stills']['seconds']), body)]

        # ------------------------------------------------------------ faster models: half-size input and small networks
        fs, fvt, ff = summary(O / 'fast_scorecard.json', quiet=True), js(O / 'fast_video.json')['table'], fast_fog()
        fL, fR = js(O / 'fast_detect_llvip.json')['table']['people'], js(O / 'fast_detect_rddts.json')['table']['vehicles']
        HK, HD, W16, W32, W32H, D8, D16, D32 = [k for k, _, _ in SPEED[2:]]
        runs = {k: r for k, _, r in SPEED}
        S_ = lambda k, q: fs[k][q][0]
        C_ = lambda k, q: fvt[k][q][0]
        sp = lambda k: spd[PK if k == PL else k]                # the plain dehazer is the same network as the chosen model
        c4, g_ = lambda k: n1(sp(k)['cpu_fps']['4']), lambda k: n1(sp(k)['gpu_fps'])

        def haze(k):
            """(PSNR, SSIM) on the 402 natural-haze photographs of RW2AH, without a thermal frame."""
            base, at_, tail = runs[k].partition('@')
            r = js(O / base / ('real_rw2ah_test' + at_ + tail) / 'metrics.json')
            return r['psnr'], r['ssim']
        n1 = lambda x: ('%.0f' if x >= 99.5 else '%.1f' if x >= 9.95 else '%.2f') % x
        tr = lambda stage, name: js(O / stage / 'D_fast' / name / 'metrics.json')
        sfog = lambda name: ff['fast_calm/D_fast/' + name]
        PLAIN = [x for x in SMALL if x[2].split('_w')[-1].isdigit() and 'gate' not in x[2]]      # fold 4 and fold 2 at each width, no variants
        t_small = table([['Network', 'Para- meters', 'Cost of a frame (10<super>9</super> mult.)', 'Frames a second, four CPU threads',
                          'RTX 4070 SUPER', 'Dehazing stage alone: PSNR (dB)', 'With the fusion stage: PSNR without a thermal frame',
                          'Objects that stand out, stills', 'of those the fog hides', 'Thermal targets shown, real drone fog'],
                         ['NAF U-Net in 35 tiles: the chosen model', '%.2f M' % (mD['params'] / 1e6), n1(spd[PK]['gmac']), n1(spd[PK]['cpu_fps']['4']),
                          n1(spd[PK]['gpu_fps']), db(S_(PL, 'psnr')), db(S_(PK, 'psnr_flat')), pc(S_(PK, 'shown')), pc(S_(PK, 'shown_hidden')), p0(ff[runs[PK]])],
                         *[[what, '%.2f M' % (tr('fast_v1w', name)['params'] / 1e6), n1(spd[k]['gmac']), n1(spd[k]['cpu_fps']['4']), n1(spd[k]['gpu_fps']),
                            db(tr('fast_v1w', name)['psnr']), db(S_(k, 'psnr_flat')), pc(S_(k, 'shown')), pc(S_(k, 'shown_hidden')), p0(sfog(name))]
                           for k, what, name in PLAIN]],
                        [.225, .075, .09, .09, .075, .09, .105, .085, .08, .085], bold_rows=(2 + [k for k, _, _ in PLAIN].index(SMALL_PICK),))
        pt = lambda label, kind, k, fog, at: (label, kind, sp(k)['cpu_fps']['4'], 100 * S_(k, 'shown'), fog, at)
        off = {'fast w8': (9, -3), 'fast w16': (-10, -3)}        # where a label goes: fold 4 below its point, fold 2 above
        c_fast = chart_fast([pt('NAF U-Net', 'big', PK, ff[runs[PK]], (18, 6)), pt('half size', 'big', HK, ff[runs[HK]], (0, -12)),
                             *[pt(name.split('w')[-1], 'fold2' if '_d2_' in name else 'fold4', k, sfog(name), off.get(k, (0, 6) if '_d2_' in name else (0, -12)))
                               for k, _, name in SMALL if name.split('_w')[-1].isdigit() and 'gate' not in name]])
        hz = js(O / RECD / 'metrics.json')['psnr_hazy']
        hzn = js(O / RECD / 'real_rw2ah_test/metrics.json')
        s += [*H(10, 'Faster models: a speed setting and an embedded model'),
              Paragraph('The chosen model needs %.0f x 10<super>9</super> multiplications for a frame of 1280 x 1024, in %d tiles: %s frames a second on '
                        'the RTX 4070 SUPER and %s on four threads of a desktop CPU. Two ways to a faster model were tested: the same model on '
                        'the frame reduced to half its size, and small networks trained for the task with the same data, the same two stages '
                        'and the same loss. No model trains on a Blender render.'
                        % (spd[PK]['gmac'], om['tiles'], g_(PK), c4(PK)), body)]
        sx, sh = js(ONNX / 'check_small.json'), js(ONNX / 'check_half.json')
        par = lambda k: '%.2f M' % (tr('fast_v1w', dict((a, c) for a, _, c in SMALL)[k])['params'] / 1e6)
        three = (PK, HD, D16)
        trow = lambda label, fn: [label] + [fn(k) for k in three]
        t_three = table([['', 'Quality model', 'Speed setting of the quality model', 'Embedded model'],
                         ['What it is', 'The chosen model: NAF U-Net, target loss with calm surroundings, in %d tiles' % om['tiles'],
                          'The same weights on the frame at half size, the detail of the frame added back', 'A small network, fold 2, width 16: '
                          'the frame in one pass'],
                         ['Where it fits', 'Footage after the flight, on the ground station or a server',
                          'On the ground station: a live view at a reduced frame rate',
                          'On the drone, or on the ground station for a live view at the frame rate of the camera'],
                         ['Parameters', '%.2f M' % (mD['params'] / 1e6), '%.2f M' % (mD['params'] / 1e6), par(D16)],
                         trow('Multiplications for a frame of 1280 x 1024 (10<super>9</super>)', lambda k: n1(sp(k)['gmac'])),
                         trow('Frames a second, RTX 4070 SUPER', g_),
                         trow('Frames a second, four CPU threads', c4),
                         trow('PSNR without a thermal frame, 244 stills (dB)', lambda k: db(S_(k, 'psnr_flat'))),
                         trow('Natural haze, 402 real photographs: PSNR (dB) / SSIM', lambda k: '%.2f / %.3f' % haze(k)),
                         trow('Annotated objects that stand out, stills / clips', lambda k: '%s / %s' % (pc(S_(k, 'shown')), pc(C_(k, 'shown')))),
                         trow('Thermal targets shown on real drone fog', lambda k: p0(ff[runs[k]])),
                         trow('People at night (LLVIP): AP50 / wrong detections a frame', lambda k: '%.3f / %.2f' % (fL[k]['ap50'], fL[k]['wrong'])),
                         trow('Vehicles on real drone haze, AP50', lambda k: f3(fR[k]['ap50'])),
                         ['ONNX file in out/onnx', 'fusion_1280x1024.onnx (%.0f MB)' % mb('fusion_1280x1024.onnx'),
                          'fusion_half_1280x1024.onnx (%.0f MB)' % mb('fusion_half_1280x1024.onnx'),
                          'fusion_small_1280x1024.onnx (%.1f MB)' % mb('fusion_small_1280x1024.onnx')]],
                        [.34, .22, .22, .22])
        s += [Paragraph('The outcome is three models for two cases. <b>Processing on the drone:</b> the model has to fit the board the '
                        'drone carries, which is the embedded model. <b>Transmission and processing on the ground:</b> the drone sends its two '
                        'video streams, and they are processed where the radio link ends, normally the ground station of the pilot (a '
                        'laptop or a small computer); a central server comes after that, for an operations room or for footage after the '
                        'flight. A live picture needs the frame rate of the camera: on the desktop GPU measured here only the embedded '
                        'model keeps it (%s frames a second against 25). Neither case was tested as a system: no embedded board and no laptop '
                        'was measured, and no video that had gone through a radio link and its compression.' % g_(D16), body),
              KeepTogether([t_three]), Spacer(1, 4)]
        s += B(['<b>Quality model: the chosen model as it was tested.</b> It dehazes best, shows the most on real drone fog, marks the '
                'fewest wrong people and gives the cleanest picture on real fog (Figure 12). At %s frames a second it is for recorded footage.'
                % g_(PK),
                '<b>Speed setting: the same weights, %s times as fast, no training.</b> The frame goes through at half size and the detail '
                'the reduction took out is added back to the output. Large objects lose nothing: people at night are found at an AP50 '
                'of %.3f against %.3f. Small objects pay: vehicles on real drone haze %.3f against %.3f, natural haze %.2f dB lower. '
                'Without the detail added back the vehicles fall to %.3f, below the untouched photographs (%.3f), so the detail is '
                'part of the setting. The renders do not show this cost: half size averages out their grain and scores as well as full '
                'size there (%.2f dB without a thermal frame against %.2f).'
                % ('%.1f' % (sp(HD)['gpu_fps'] / sp(PK)['gpu_fps']), fL[HD]['ap50'], fL[PK]['ap50'], fR[HD]['ap50'], fR[PK]['ap50'],
                   haze(PK)[0] - haze(HD)[0], fR[HK]['ap50'], fR['hazy input']['ap50'], S_(HK, 'psnr_flat'), S_(PK, 'psnr_flat')),
                '<b>Embedded model: a network trained for the task, %.0f times fewer multiplications.</b> It shows nearly as much of the '
                'thermal frame as the quality model and finds the vehicles of real drone haze as well. It costs quality in three places: '
                'it dehazes %.1f dB less well on the stills and %.2f dB on natural haze, it draws more freely (%.2f wrong people a frame '
                'at night against %.2f), and on real fog its picture is less even (Figure 12).'
                % (sp(PK)['gmac'] / sp(D16)['gmac'], S_(PK, 'psnr_flat') - S_(D16, 'psnr_flat'), haze(PK)[0] - haze(D16)[0], fL[D16]['wrong'],
                   fL[PK]['wrong'])])
        s += [Paragraph('All three take the inputs and give the output of the files of section 9 and need the thermal frame registered '
                        'to the visible one. On %d stills the ONNX file of the speed setting is %.2f of 255 from the PyTorch model at most, '
                        'that of the embedded model %.2f. Speeds are those of a desktop GPU and CPU (%s); no network with 8-bit weights '
                        'was tested. Every small network was trained once.'
                        % (sh['frames'], sh['max_gap'], sx['max_gap'], js(O / 'speed.json')['cpu']), small),
              Spacer(1, 6)]
        short, taught = 'fast w32, short fusion stage', 'fast w32, taught by the chosen model'
        L16, L32 = 'fast w16 lift', 'fast w32 lift'
        fold4 = [(k, name) for k, _, name in SMALL[:4]]
        d1 = [tr('fast_v1w', name)['psnr'] for _, _, name in PLAIN]
        pars, mult = [tr('fast_v1w', name)['params'] for _, _, name in PLAIN], [spd[k]['gmac'] for k, _, _ in PLAIN]
        s += [Paragraph('The small networks', h2),
              Paragraph('The frame is folded: every block of 4 x 4 pixels (fold 4) or 2 x 2 pixels (fold 2) of the visible and the thermal '
                        'frame becomes one position with all its values as channels, so no pixel is thrown away. A U-Net of plain 3 x 3 '
                        'convolutions and ReLUs works on that grid and two coarser ones and gives a gain and an offset for each colour, '
                        'applied to the frame at full resolution, and a residual for every pixel. No layer looks at the whole picture, so '
                        'the frame goes through in one pass, at any size, with operations every embedded runtime has. Width is the number '
                        'of channels on the first grid. Training is that of the chosen model, with a longer fusion stage (20,000 steps at a '
                        'learning rate of 4e-4): with the 10,000 steps at 1e-4 of the NAF U-Net a small network hardly learns to draw (%s '
                        'of the objects at fold 4, width 32, against %s).' % (pc(S_(short, 'shown')), pc(S_(W32, 'shown'))), body),
              t_small,
              Paragraph('PSNR and objects on the 244 stills; hazy input %.2f dB. Dehazing stage alone: with the thermal frame given, which a '
                        'plain dehazer ignores. One seed per network: a few tenths of a dB and a few points between two rows are within what '
                        'another seed can change.' % hz, small), Spacer(1, 4),
              fig(c_fast, '<b>Figure 11.</b> Speed against what is drawn from the thermal frame. Left: the 244 stills. Right: the 23 real drone '
                          'fog frames. The numbers are the widths of the small networks.', width=W)]
        s += B(['<b>Dehazing does not need a large network.</b> In the dehazing stage the small networks reach %.2f to %.2f dB on the stills, '
                'from %s parameters to %s (hazy input %.2f, NAF U-Net %.2f): about %s of the gain for %s to %s of the '
                'multiplications. On natural haze the larger network is ahead: %.2f dB at fold 2, width 16, against %.2f for the chosen '
                'model (input %.2f).'
                % (min(d1), max(d1), '%.2f M' % (min(pars) / 1e6), '%.1f M' % (max(pars) / 1e6), hz, S_(PL, 'psnr'),
                   pc((float(np.mean(d1)) - hz) / (S_(PL, 'psnr') - hz)), '%.1f' % (100 * min(mult) / spd[PK]['gmac']), pc(max(mult) / spd[PK]['gmac']),
                   haze(D16)[0], haze(PK)[0], hzn['psnr_hazy']),
                '<b>Drawing the thermal objects needs the finer grid, more than width.</b> Objects that stand out on the stills at fold 4: '
                '%s. At fold 2: %s (chosen model %s, plain dehazer %s). On real drone fog, where the targets are a few pixels wide, the '
                'fold 4 networks show %d to %d %% of them and fold 2 shows %d, %d and %d %% (chosen model %d %%, plain dehazer %d %%). '
                'Fold 2 at width 16 is the embedded model; width 8 (%s frames a second on four CPU threads) and width 32 (%s) are its '
                'cheaper and its dearer version.'
                % (', '.join('%s at width %s' % (pc(S_(k, 'shown')), k.split('w')[1]) for k, _ in fold4),
                   ', '.join('%s at width %s' % (pc(S_(k, 'shown')), k.split('w')[1]) for k in (D8, D16, D32)), pc(S_(PK, 'shown')), pc(S_(PL, 'shown')),
                   min(sfog(n) for _, n in fold4), max(sfog(n) for _, n in fold4), ff[runs[D8]], ff[runs[D16]], ff[runs[D32]],
                   ff[runs[PK]], ff[runs[PL]], c4(D8), c4(D32)),
                '<b>The fold 2 networks draw more freely and less cleanly than the chosen model.</b> At width 16 a frame without haze comes '
                'back at %.2f dB against %.2f, flicker in the clips is %.2f %% of the range against %.2f, and an object appears or '
                'disappears %.2f times per object and second against %.2f. On real fog, open fog and sky come out in uneven patches, '
                'with a dark block in a corner of the frame (Figure 12). The scores on real haze do not show it.'
                % (S_(D16, 'clear_psnr'), S_(PK, 'clear_psnr'), C_(D16, 'flicker'), C_(PK, 'flicker'), C_(D16, 'flips'), C_(PK, 'flips')),
                '<b>What did not help</b> (not in the table). More blocks at fold 4 (%s of the objects at width 16 with 14 blocks in '
                'place of 6) and the block of the NAF U-Net (%s at width 32); learning from the outputs of the chosen model in place of '
                'the target (%s against %s at fold 4, width 32, at four times the training time); a further output that adds the '
                'thermal contrast at full resolution with a learned gain (objects come and go %.1f times per object and second in the '
                'clips); half-size input for a small network (fewer targets on real drone fog, %d %% against %d).'
                % (pc(S_('fast w16 deep', 'shown')), pc(S_('fast gate w32', 'shown')), pc(S_(taught, 'shown')), pc(S_(W32, 'shown')),
                   C_(L32, 'flips'), ff[runs[W32H]], ff[runs[W32]])])
        s += [Spacer(1, 4),
              fig(pf['fast_fog'], '<b>Figure 12.</b> The three real drone fog frames of Figure 8 (AWMM, 640 x 480). From the left: hazy input, thermal frame, '
                                  'chosen model, chosen model at half size, fold 4 at width 32, fold 2 at widths 8, 16 and 32.', width=W * .9)]

        # ------------------------------------------------------------ data
        body_s, s = s, []
        s += [KeepTogether([*H(13, 'Data needed to reproduce the results'), Paragraph('For the comparison itself, with the eight trained models in out/bench (in git: the plain dehazer and the chosen model):', body),
                            table([['Data', 'Used for', 'Source', 'Goes to'],
                     ['batch_9', 'Stills: scorecard, example figures, the test of the ONNX file', 'The team\'s Blender dataset, 1,464 stills', 'data/batch_9'],
                     ['batch_10', 'Clips: videos and their scores', 'The team\'s Blender dataset, nine clips of 120 frames', 'data/batch_10'],
                     ['LLVIP', 'Detector, people at night. Its training split is also training data',
                      link('https://huggingface.co/datasets/jsonhash/LLVIP'), 'data/public/llvip/LLVIP.zip'],
                     ['M3FD with its box labels', 'Detector, people and vehicles. Also training data',
                      link('https://huggingface.co/datasets/Frencis/M3FD_RGBT'), 'data/public/m3fd/{train,val}/{images,labels}'],
                     ['RDDTS, the real hazy test set of HazyDet', 'Detector on real drone haze',
                      link('https://huggingface.co/datasets/ironmanfcf/HazyDet') + ' (RDDTS.zip)', 'data/public/hazydet/rddts'],
                     ['AWMM, real frames', 'Real drone fog', link('https://huggingface.co/datasets/Xilai2002/AWMM-100k') + ' (Real/)',
                      'data/public/awmm/Real'],
                     ['SeeingThroughFog', 'Detector on real fog from a car',
                      link('https://www.uni-ulm.de/en/in/driveu/projects/dense-datasets/') + ', after registration. bench/prepare_stf.py fetches '
                      'the 2,735 frame pairs in use (7 GB of the 40 GB of the two camera archives) and fits the mapping between the cameras', 'data/public/stf']],
                    [.21, .24, .35, .20])]), Spacer(1, 6),
              Paragraph('SeeingThroughFog is for research use only and may not be passed on, and people and licence plates in it may not be '
                        'shown recognisably; this report therefore has no picture from it. To train the models again, also: DroneVehicle (%s), '
                        'SegFly (%s), the WiSARD multi-modal sample (%s) and the natural-haze pairs RW2AH (%s). The fog on the public pairs is the '
                        'v1 generator in bench/data.py. The commands for every step are in bench/README.md.'
                        % (link('https://huggingface.co/datasets/nonameplease/DroneVehicleNoBorder', 'nonameplease/DroneVehicleNoBorder'),
                           link('https://huggingface.co/datasets/markus-42/SegFly', 'markus-42/SegFly'),
                           link('https://sites.google.com/uw.edu/wisard', 'sites.google.com/uw.edu/wisard'),
                           link(RW2AH_COPY, 'klay11/dehazing-realworld-resideout')), body)]
        return rows + [last], body_s, concl, s

    def footer(text):
        def page(canvas, doc):
            canvas.saveState()
            canvas.setFont('Sans', 7.5); canvas.setFillColor(ink2)
            canvas.drawString(18 * mm, 10 * mm, text)
            canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, 'Page %d' % doc.page)
            canvas.restoreState()
        return page

    def write(path, name, make, passes=1):
        pages.clear()
        for _ in range(passes):
            doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=17 * mm,
                                    title=name, author='', subject='Report')
            doc.build(make(), onFirstPage=footer(name), onLaterPages=footer(name))
        print('wrote', path)

    write(OUT, 'RGB + thermal dehazing and fusion: what was tested', story, passes=2)      # the second pass has the page numbers in its contents table
    write(OUT_B, 'Training and test data', data_story, passes=2)


def pages(dpi=110):
    """Page previews of the two reports in out/report_pages, for checking the layout."""
    import pymupdf
    out = Path('out/report_pages')
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.png'):
        old.unlink()
    for pdf, stem in ((OUT, 'page'), (OUT_B, 'data')):
        doc = pymupdf.open(str(pdf))
        for i, p in enumerate(doc, 1):
            p.get_pixmap(dpi=dpi).save(str(out / ('%s%d.png' % (stem, i))))
        print(len(doc), 'pages of', pdf)


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    build(render='--examples' in sys.argv)
    if '--pages' in sys.argv:
        pages()
