"""Paired data: (hazy visible, thermal, fog-free visible).

Three folder layouts are found anywhere below a root:

  snapshots  <dir>/{visible_fog, visible_no_fog, infrared}/<name>.png   + <dir>/annotations.json      (batch_3 - 9)
  scenes     <clip>/frames/{visible_haze, visible_clear, thermal_haze}/NNNN.png + <clip>/annotations.json  (batch_1, 2)
  clear      <seq>/{rgb, ir}/<name>.jpg   fog-free pairs with no hazy frame (the public pairs): fog is synthesised

The fog-free target of a snapshot is visible_no_fog_foglit where the batch has it (batch_9 on): the view without fog
but lit as in the fog. visible_no_fog also removes the fog's effect on the light (direct sun, hard shadows), which the
foggy input holds no trace of. Batches without the fog-lit image fall back to visible_no_fog.

The thermal frame is brought onto the visible pixel grid with the linear fit to the annotation boxes that the team's
combinations.ipynb uses; without annotations it is resized.
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch

IMG = ('.png', '.jpg', '.jpeg', '.bmp')


def _real(p):
    return '__MACOSX' not in str(p) and not p.name.startswith('._')


def _images(d):
    return sorted(f for f in d.iterdir() if f.suffix.lower() in IMG and _real(f))


# ---- thermal -> visible registration ----
def _boxes(o):
    if isinstance(o, dict):
        if 'bbox_visible' in o and 'bbox_thermal' in o:
            yield o['bbox_visible'], o['bbox_thermal']
        for v in o.values():
            yield from _boxes(v)
    elif isinstance(o, list):
        for v in o:
            yield from _boxes(v)


def registration(ann, w, h):
    """(ax, bx, ay, by) with x_thermal = ax * x_visible + bx, or None if the file has no box pairs."""
    pairs = list(_boxes(json.loads(Path(ann).read_text())))
    if not pairs:
        return None
    v, t = np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float)
    out = []
    for cols, size in (([0, 2], w), ([1, 3], h)):
        a, b = v[:, cols].ravel(), t[:, cols].ravel()
        keep = (a > .5) & (a < size - .5)                      # boxes cut by the frame edge do not correspond
        a, b = a[keep], b[keep]
        m, c = np.polyfit(a, b, 1)
        ok = np.abs(m * a + c - b) <= 1
        if not ok.all():
            if ok.mean() < .9:
                raise ValueError('thermal registration does not fit: %s' % ann)
            m, c = np.polyfit(a[ok], b[ok], 1)
        out += [float(m), float(c)]
    return tuple(out)


def register(th, reg, w, h):
    if reg is None:
        return th if th.shape[:2] == (h, w) else cv2.resize(th, (w, h), interpolation=cv2.INTER_LINEAR)
    ax, bx, ay, by = reg
    mx = np.tile((ax * (np.arange(w) + .5) + bx - .5).astype(np.float32), (h, 1))
    my = np.tile((ay * (np.arange(h) + .5) + by - .5).astype(np.float32)[:, None], (1, w))
    return cv2.remap(th, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---- discovery ----
def _complete(f):
    """False for a PNG that was cut off in a copy (it does not end with its IEND chunk)."""
    if f.suffix.lower() != '.png':
        return True
    with open(f, 'rb') as h:
        h.seek(0, 2)
        if h.tell() < 12:
            return False
        h.seek(-12, 2)
        return h.read(12)[4:8] == b'IEND'


def discover(root, stride=1):
    """Items below root: dict(group, name, hazy, clear, ir, ann). hazy is None for fog-free pairs.
    `group` is the unit that must not be shared between splits (a clip, or a snapshot scenario)."""
    root, items = Path(root), []
    rel = lambda p: str(p.relative_to(root)) if p != root else root.name
    for d in sorted(filter(_real, root.rglob('visible_fog'))):                       # snapshots
        p = d.parent
        target = 'visible_no_fog_foglit' if (p / 'visible_no_fog_foglit').is_dir() else 'visible_no_fog'
        for f in _images(d):
            scenario = f.stem.rsplit('_', 2)[0] if f.stem.count('_') >= 2 else ''    # <scenario>_<light>_<view>
            items.append(dict(group=rel(p) + ('/' + scenario if scenario else ''), name=f.name, hazy=f,
                              clear=p / target / f.name, ir=p / 'infrared' / f.name if (p / 'infrared').is_dir() else None,
                              ann=p / 'annotations.json'))                    # no infrared/: a test set without thermal
    for d in sorted(filter(_real, root.rglob('visible_haze'))):                      # scenes
        p = d.parent
        for f in _images(d)[::stride]:
            items.append(dict(group=rel(p.parent), name=f.name, hazy=f, clear=p / 'visible_clear' / f.name,
                              ir=p / 'thermal_haze' / f.name, ann=p.parent / 'annotations.json'))
    if not items:                                                                    # fog-free rgb + ir
        for d in sorted(q for q in [root, *root.rglob('*')] if q.is_dir() and (q / 'rgb').is_dir() and (q / 'ir').is_dir()):
            ir = {f.stem: f for f in _images(d / 'ir')}
            for f in _images(d / 'rgb')[::stride]:
                if f.stem in ir:
                    items.append(dict(group=rel(d), name=f.name, hazy=None, clear=f, ir=ir[f.stem], ann=None))
    if not items:
        raise FileNotFoundError('no visible_fog/, visible_haze/ or rgb/ + ir/ folders below %s' % root)
    for it in items:
        for k in ('clear', 'ir'):
            if it[k] is not None and not it[k].exists():
                raise FileNotFoundError(it[k])
        if it['ann'] is not None and not it['ann'].exists():
            it['ann'] = None
    cut = [str(it[k]) for it in items for k in ('hazy', 'clear', 'ir') if it[k] is not None and not _complete(it[k])]
    if cut:
        raise IOError('%d of %d images below %s are cut off (incomplete copy?), e.g. %s'
                      % (len(cut), sum((it['hazy'] is not None) + 1 + (it['ir'] is not None) for it in items), root, cut[0]))
    return items


def split_groups(items, fraction, seed=42):
    """(rest, held_out): whole groups are held out, at least one."""
    groups = sorted({it['group'] for it in items})
    if len(groups) < 2:
        raise ValueError('only one group (%s): a split by frame would leak, pass a separate folder instead' % groups)
    random.Random(seed).shuffle(groups)
    held = set(groups[:max(1, round(fraction * len(groups)))])
    return [it for it in items if it['group'] not in held], [it for it in items if it['group'] in held]


# ---- loading ----
_REG = {}


def load(it):
    """(hazy RGB uint8 or None, thermal uint8 on the visible grid, clear RGB uint8)."""
    rgb = lambda p: cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    clear = rgb(it['clear'])
    h, w = clear.shape[:2]
    reg = None
    if it['ann'] is not None:
        key = (str(it['ann']), w, h)
        if key not in _REG:
            _REG[key] = registration(it['ann'], w, h)
        reg = _REG[key]
    if it['ir'] is None:                                        # no thermal camera: a flat frame, as in the 'flat' ablation
        ir = np.full((h, w), 128, np.uint8)
    else:
        ir = register(cv2.imread(str(it['ir']), cv2.IMREAD_GRAYSCALE), reg, w, h)
    return (None if it['hazy'] is None else rgb(it['hazy'])), ir, clear


# ---- synthetic fog for fog-free pairs: the generator of combinations.ipynb, with one addition from a paper ----
def _smooth_noise(h, w, r):
    n = sum(cv2.resize(r.random((g, g)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) / i
            for i, g in enumerate((3, 6, 12), 1))
    return (n - n.min()) / (np.ptp(n) + 1e-6)


def fog(rgb, ir, r, noise=False):
    """uint8 clear RGB + thermal -> float (foggy, thermal, clear) in [0, 1]. I = J t + A (1 - t), t = exp(-beta d),
    d a random tilted plane plus smooth noise; random exposure, airlight from scene brightness, sensor noise;
    thermal contrast is reduced at random. This is 'v1', the generator of combinations.ipynb. No range of it is taken
    from a render.

    noise ('v1n'): shot and read noise in linear light (gamma 2.2 undone, variance a I + b^2 with a 0.0002-0.01 and
    b 0-0.01, then 8 bit) in place of the Gaussian noise in display space: the low-light model of Melcarne & Dugelay
    (thermal-aware low-light enhancement)."""
    h, w = rgb.shape[:2]
    J = np.clip((rgb.astype(np.float32) / 255) ** r.uniform(.8, 1.4) * np.exp(r.uniform(np.log(.12), np.log(1.15))), 0, 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = r.uniform(0, 2 * np.pi)
    plane = np.cos(a) * xx / w + np.sin(a) * yy / h
    plane = (plane - plane.min()) / (np.ptp(plane) + 1e-6)
    m = r.uniform(0, .7)
    d = .4 + .9 * ((1 - m) * plane + m * _smooth_noise(h, w, r))
    t = np.exp(-r.uniform(.15, 2.2) * d)[..., None]
    A = np.clip(np.percentile(J, 95) * r.uniform(.7, 1.2) * (1 + r.normal(0, .04, 3)), .02, 1).astype(np.float32)
    I = J * t + A * (1 - t)
    if noise:
        L = np.clip(I, 0, 1) ** 2.2
        a, b = np.exp(r.uniform(np.log(2e-4), np.log(1e-2))), r.uniform(0, .01)
        L = L + r.normal(0, 1, L.shape).astype(np.float32) * np.sqrt(a * L + b * b)
        I = np.round(np.clip(L, 0, 1) ** (1 / 2.2) * 255) / 255
    else:
        I = I + r.normal(0, r.uniform(0, .015), I.shape)
    T = ir.astype(np.float32) / 255
    c = r.uniform(.3, 1)
    T = T * c + T.mean() * (1 - c)
    return np.clip(I, 0, 1).astype(np.float32), T.astype(np.float32), J.astype(np.float32)


FOGS = ('v1', 'v1n')


def sample(it, r, crop=None, fog_model='v1'):
    """One float (hazy HxWx3, thermal HxW, clear HxWx3) in [0, 1]; a random crop + flips if crop is given.
    Fog-free pairs get synthetic fog from fog(): 'v1', or 'v1n' = with its sensor-noise model. A real hazy pair is
    returned as it is."""
    if fog_model not in FOGS:
        raise ValueError('fog %r, known: %s' % (fog_model, ', '.join(FOGS)))
    hazy, ir, clear = load(it)
    if crop:
        h, w = clear.shape[:2]
        y, x = r.integers(h - crop + 1), r.integers(w - crop + 1)
        cut = lambda z: None if z is None else z[y:y + crop, x:x + crop]
        hazy, ir, clear = cut(hazy), cut(ir), cut(clear)
        for axis in (1, 0):
            if r.random() < .5:
                flip = lambda z: None if z is None else np.flip(z, axis)
                hazy, ir, clear = flip(hazy), flip(ir), flip(clear)
    c = np.ascontiguousarray
    if hazy is None:
        return fog(c(clear), c(ir), r, fog_model == 'v1n')
    f = lambda z: c(z).astype(np.float32) / 255
    return f(hazy), f(ir), f(clear)


def source(it):
    """The dataset an item comes from: the batch_* folder on its path for a render (also when that folder itself was the
    root), otherwise the start of its group name (llvip_01 -> llvip)."""
    batch = [q for q in (it['hazy'] or it['clear']).parts if q.startswith('batch_')]
    return batch[0] if batch else it['group'].split('/')[0].split('_')[0]


class Crops(torch.utils.data.Dataset):
    """n random training crops; sample i is the same in every run with the same seed.
    mix: None = every frame equally likely (the largest dataset dominates); a dict source -> share (see source(),
    sources left out get share 1) draws the dataset first, then a frame of it."""

    def __init__(self, items, crop, n, seed=42, fog_model='v1', mix=None, first=0):
        self.items, self.crop, self.n, self.seed, self.fog = items, crop, n, seed, fog_model
        self.first = first                                      # samples before this one were used before a restart
        self.by, self.p = None, None
        if mix is not None:
            by = {}
            for it in items:
                by.setdefault(source(it), []).append(it)
            unknown = set(mix) - set(by)
            if unknown:
                raise ValueError('mix names %s, the training data has %s' % (sorted(unknown), sorted(by)))
            self.by = [by[k] for k in sorted(by)]
            p = np.array([float(mix.get(k, 1.)) for k in sorted(by)])
            self.p = p / p.sum()

    def __len__(self):
        return self.n - self.first

    def __getitem__(self, i):
        r = np.random.default_rng([self.seed, i + self.first])
        items = self.items if self.by is None else self.by[r.choice(len(self.by), p=self.p)]
        I, T, J = sample(items[r.integers(len(items))], r, self.crop, self.fog)
        t = lambda z: torch.from_numpy(np.ascontiguousarray(z))
        return t(I).permute(2, 0, 1), t(T)[None], t(J).permute(2, 0, 1)


class Frames(torch.utils.data.Dataset):
    """Whole frames for scoring, in a fixed order (synthetic fog is fixed per frame too)."""

    def __init__(self, items, seed=7, fog_model='v1'):
        self.items, self.seed, self.fog = items, seed, fog_model

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        I, T, J = sample(self.items[i], np.random.default_rng([self.seed, i]), fog_model=self.fog)
        t = lambda z: torch.from_numpy(np.ascontiguousarray(z))
        return t(I).permute(2, 0, 1), t(T)[None], t(J).permute(2, 0, 1)
