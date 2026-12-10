"""SeeingThroughFog (DENSE): fetches the frames the detector test needs and fits where the thermal camera sees in the
frame of the visible camera.

    python -m bench.prepare_stf --fetch "File Download Links with Disclaimers.htm"    # the fog frames, about 6 GB
    python -m bench.prepare_stf --check out/look/stf_register.jpg                     # writes data/public/stf/fir_to_rgb.json

The dataset needs a registration at https://www.uni-ulm.de/en/in/driveu/projects/dense-datasets/ (research use only, no
passing on of the data). After the login its page lists signed links to every archive; save that page (they are
valid for five days, and whoever has the page has the access: keep it out of git). --fetch reads the links from it
and takes only what is needed out of the archives, by byte range, without downloading them whole: the visible camera
alone is 38 GB in 24 parts of a split zip. Fetched are the frames of the fog lists and some in clear weather for the
fit, from cam_stereo_left_lut/ (visible, 1920x1024) and fir_axis/ (thermal, 8 bit), with the boxes
(gt_labels/cam_left_labels_TMP/, KITTI layout). The lists themselves (splits/: dense_fog_day.txt, light_fog_night.txt,
test_clear_day.txt ...) come from the dataset's code repository,
https://github.com/princeton-computational-imaging/SeeingThroughFog. Data unpacked by other means works as well: the
folders may lie at any depth below data/public/stf.

The calibration that comes with the dataset holds no lens data for the thermal camera, so the mapping is fitted on
the frames: over frames in clear weather, the edges of the thermal frame are laid over the edges of the visible
frame, first at every size and position (one size and one shift for all frames), then frame by frame with a small
affine correction, of which the median is kept. The result is one 3x3 matrix from thermal pixels to visible pixels.
The two cameras sit 0.5 m apart, so one matrix fits one distance, and that fit follows the buildings. People and
vehicles are nearer and come out displaced, by more the nearer they are. A second step therefore measures, again in
clear weather, where labelled pedestrians that stand alone are in the thermal frame (a warm figure near its box) and
fits displacement = a + b / distance to it; the matrix is then moved to be right at --distance (35 m). What is left
for an object at another distance is printed, and measured again on the fog frames, which the fit never saw.
--check writes a sheet of visible and registered thermal frames with the labelled boxes drawn on both.
"""
import argparse
import html
import io
import json
import re
import struct
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLEAR = ('test_clear_day', 'val_clear_day', 'train_clear_day', 'test_clear_night')
FOG = ('dense_fog_day', 'dense_fog_night', 'light_fog_day', 'light_fog_night')
NEED = ('cam_stereo_left_lut', 'fir_axis', 'cam_left_labels_TMP', 'splits')
SPLITS = 'https://raw.githubusercontent.com/princeton-computational-imaging/SeeingThroughFog/master/splits/%s.txt'


# ---- fetching: single files out of a split zip behind signed links ----
def links(page):
    """{key: url} of the page with the download links, saved from the browser after the login."""
    t = Path(page).read_text(encoding='utf-8', errors='replace')
    body = html.unescape(re.sub(r'<[^>]+>', ' ', re.sub(r'<(script|style)\b.*?</\1>', ' ', t, flags=re.S | re.I)))
    m = re.search(r'\{\s*"urls"', body)
    if not m:
        raise SystemExit('%s holds no list of links: accept the terms on the page first, then save it' % page)
    return {u['key']: u['url'] for u in json.JSONDecoder().raw_decode(body[m.start():])[0]['urls']}


def _get(url, start=None, end=None, tries=4):
    """Bytes start..end (inclusive) of a link, or all of it; with start < 0 the last -start bytes."""
    req = urllib.request.Request(url)
    if start is not None:
        req.add_header('Range', 'bytes=%d-%s' % (start, '' if end is None else end) if start >= 0 else 'bytes=%d' % start)
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read(), r.headers.get('Content-Range', '')
        except Exception:
            if k == tries - 1:
                raise


class SplitZip:
    """A zip in parts (.z01, .z02 ... .zip) behind links, read by byte range. `names` maps the file name of each
    member to what is needed to fetch it; read(name) returns its bytes."""

    def __init__(self, urls):
        """urls: the links of the parts in order, the .zip last."""
        self.urls = urls
        self.sizes = [int(_get(u, 0, 0)[1].split('/')[1]) for u in urls]
        tail = _get(urls[-1], -min(self.sizes[-1], 70000))[0]
        e = tail.rfind(b'PK\x05\x06')
        n, size, off = struct.unpack('<HII', tail[e + 10:e + 20])
        disk = struct.unpack('<H', tail[e + 6:e + 8])[0]
        loc = tail.rfind(b'PK\x06\x07', 0, e)
        if loc >= 0 and (n == 0xffff or off == 0xffffffff or size == 0xffffffff or disk == 0xffff):         # zip64
            d64, o64 = struct.unpack('<IQ', tail[loc + 4:loc + 16])
            rec = self._range(d64, o64, 56)
            disk, n, size, off = struct.unpack('<I', rec[20:24])[0], *struct.unpack('<QQQ', rec[32:56])
        cd, self.names, i = self._range(disk, off, size), {}, 0
        while cd[i:i + 4] == b'PK\x01\x02':
            method, csize, usize, nlen, elen, clen, d, lho = *struct.unpack('<H', cd[i + 10:i + 12]), *struct.unpack('<II', cd[i + 20:i + 28]), \
                *struct.unpack('<HHHH', cd[i + 28:i + 36]), *struct.unpack('<I', cd[i + 42:i + 46])
            name, extra = cd[i + 46:i + 46 + nlen].decode('utf-8', 'replace'), cd[i + 46 + nlen:i + 46 + nlen + elen]
            j = 0
            while j + 4 <= len(extra):                          # zip64: the fields that did not fit, in this order
                tag, ln = struct.unpack('<HH', extra[j:j + 4])
                if tag == 1:
                    f, q = extra[j + 4:j + 4 + ln], 0
                    if usize == 0xffffffff: usize, q = struct.unpack('<Q', f[q:q + 8])[0], q + 8
                    if csize == 0xffffffff: csize, q = struct.unpack('<Q', f[q:q + 8])[0], q + 8
                    if lho == 0xffffffff: lho, q = struct.unpack('<Q', f[q:q + 8])[0], q + 8
                    if d == 0xffff: d = struct.unpack('<I', f[q:q + 4])[0]
                j += 4 + ln
            if not name.endswith('/'):
                self.names[Path(name).name] = (d, lho, csize, method, nlen)
            i += 46 + nlen + elen + clen

    def _range(self, disk, off, n):
        """n bytes from `off` of part `disk`, going on into the next parts."""
        out = b''
        while n > 0:
            take = min(n, self.sizes[disk] - off)
            if take > 0:
                out, n = out + _get(self.urls[disk], off, off + take - 1)[0], n - take
            disk, off = disk + 1, 0
        return out

    def read(self, name):
        d, lho, csize, method, nlen = self.names[name]
        guess = 30 + nlen + 64                                  # the local header: its extra field may differ from the directory's
        b = self._range(d, lho, guess + csize)
        if b[:4] != b'PK\x03\x04':
            raise IOError('no member at the place the directory gives for %s' % name)
        start = 30 + sum(struct.unpack('<HH', b[26:30]))
        if start > guess:
            b += self._range_after(d, lho, guess + csize, start - guess)
        data = b[start:start + csize]
        return data if method == 0 else zlib.decompressobj(-15).decompress(data)

    def _range_after(self, disk, off, skip, n):
        off += skip
        while off >= self.sizes[disk]:
            disk, off = disk + 1, off - self.sizes[disk]
        return self._range(disk, off, n)


def fetch(page, root, clear=120, workers=8, log=print):
    """The frames of the FOG lists and `clear` frames in clear weather, visible and thermal, with labels and lists."""
    root, L = Path(root), links(page)
    (root / 'splits').mkdir(parents=True, exist_ok=True)
    for n in FOG + CLEAR:
        if not (root / 'splits' / (n + '.txt')).exists():
            (root / 'splits' / (n + '.txt')).write_bytes(_get(SPLITS % n)[0])
    for k in L:
        if k.endswith('.json'):
            (root / Path(k).name).write_bytes(_get(L[k])[0])
    lab = root / 'gt_labels/cam_left_labels_TMP'
    if not lab.is_dir():
        z = zipfile.ZipFile(io.BytesIO(_get(L['SeeingThroughFog/gt_labels/cam_left_labels_TMP.zip'])[0]))
        lab.mkdir(parents=True)
        for m in z.namelist():
            if m.endswith('.txt'):
                (lab / Path(m).name).write_bytes(z.read(m))
        log('%d label files' % len(list(lab.glob('*.txt'))))
    ids = lambda n: [x.strip().replace(',', '_') for x in (root / 'splits' / (n + '.txt')).read_text().splitlines() if x.strip()]
    want = [i for n in FOG for i in ids(n)]
    for n, share in (('test_clear_day', .6), ('test_clear_night', .4)):
        c = ids(n)
        want += c[::max(1, round(len(c) / (clear * share)))]
    want = list(dict.fromkeys(want))
    for folder in ('cam_stereo_left_lut', 'fir_axis'):
        parts = sorted((k for k in L if k.startswith('SeeingThroughFog/%s/' % folder) and re.search(r'\.z\d+$', k)))
        z = SplitZip([L[k] for k in parts + ['SeeingThroughFog/%s/%s.zip' % (folder, folder)]])
        (root / folder).mkdir(exist_ok=True)
        member = {Path(n).stem: n for n in z.names}
        todo = [i for i in want if not _file(root / folder, i)]
        missing = [i for i in todo if i not in member]
        todo = [i for i in todo if i in member]
        log('%s: %d members in %d parts; %d frames to fetch, %d of the lists are not in the archive' % (folder, len(z.names), len(z.urls), len(todo), len(missing)))

        def one(i, z=z, folder=folder, member=member):
            tmp = root / folder / (i + '.part')
            tmp.write_bytes(z.read(member[i]))
            tmp.rename(root / folder / member[i])
        with ThreadPoolExecutor(workers) as ex:
            for k, _ in enumerate(ex.map(one, todo)):
                if (k + 1) % 200 == 0:
                    log('  %d / %d' % (k + 1, len(todo)))


def folders(root):
    """{name: folder} for the folders of NEED, wherever the archives were unpacked to below root."""
    root, found = Path(root), {}
    for n in NEED:
        hits = sorted((p for p in [root / n, *root.rglob(n)] if p.is_dir()), key=lambda p: len(p.parts))
        if not hits:
            raise FileNotFoundError('no %s/ below %s (see python -m bench.prepare_stf --help)' % (n, root))
        found[n] = hits[0]
    return found


def split(dirs, names):
    """Frame names of the split lists, e.g. 2018-02-06_14-25-51_00400, that have a visible and a thermal frame."""
    out = []
    for n in names:
        f = dirs['splits'] / (n + '.txt')
        if f.exists():
            out += [line.strip().replace(',', '_') for line in f.read_text().splitlines() if line.strip()]
    return [n for n in dict.fromkeys(out) if _file(dirs['cam_stereo_left_lut'], n) and _file(dirs['fir_axis'], n)]


def _file(folder, name):
    """The picture of a frame in a folder: the visible camera comes as .png, the thermal camera as .tiff."""
    for ext in ('.png', '.tiff', '.tif'):
        if (folder / (name + ext)).exists():
            return folder / (name + ext)


def read(dirs, name):
    """(visible RGB uint8, thermal uint8 as stored)."""
    rgb = cv2.cvtColor(cv2.imread(str(_file(dirs['cam_stereo_left_lut'], name)), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    th = cv2.imread(str(_file(dirs['fir_axis'], name)), cv2.IMREAD_UNCHANGED)
    if th.ndim == 3:
        th = th[..., 0]
    if th.dtype != np.uint8:                                    # more than 8 bit: stretched over its own range
        lo, hi = np.percentile(th, (.5, 99.5))
        th = np.clip((th.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    return rgb, th


def edges(gray, sigma=2.):
    """Edge strength in [0, 1]: what the two cameras share is where the outlines are, not how bright a surface is."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    e = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return np.minimum(e / max(float(np.percentile(e, 97)), 1e-6), 1)


def _small(pairs, down):
    return [edges(cv2.resize(cv2.cvtColor(v, cv2.COLOR_RGB2GRAY), None, fx=1 / down, fy=1 / down, interpolation=cv2.INTER_AREA)) for v, _ in pairs]


def coarse(pairs, down=3, scales=np.geomspace(1.2, 5., 60)):
    """One size and one shift for all frames, as a 3x3 matrix from thermal to visible pixels: the peak of the summed
    correlation of the edge maps, over `scales` (visible pixels per thermal pixel)."""
    V, T = _small(pairs, down), [t for _, t in pairs]
    h, w = V[0].shape
    best = (-np.inf, None)
    for s in scales:
        k = s / down
        th, tw = round(T[0].shape[0] * k), round(T[0].shape[1] * k)
        H, W = cv2.getOptimalDFTSize(h + th), cv2.getOptimalDFTSize(w + tw)
        acc = np.zeros((H, W), np.float32)
        for v, t in zip(V, T):
            e = edges(cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR))
            a, b = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
            a[:h, :w], b[:th, :tw] = v - v.mean(), e - e.mean()
            acc += np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=(H, W))
        dy, dx = np.indices(acc.shape)
        dy, dx = np.where(dy > H // 2, dy - H, dy), np.where(dx > W // 2, dx - W, dx)
        ox, oy = np.minimum(dx + tw, w) - np.maximum(dx, 0), np.minimum(dy + th, h) - np.maximum(dy, 0)
        # at least a third of the smaller picture must overlap; per overlapping pixel, so that a large overlap of
        # weak agreement does not win
        score = np.where((ox > min(w, tw) / 3) & (oy > min(h, th) / 3), acc / np.sqrt(np.maximum(ox * oy, 1)), -np.inf)
        i = int(score.argmax())
        if score.flat[i] > best[0]:
            best = (float(score.flat[i]), (s, float(dx.flat[i]) * down, float(dy.flat[i]) * down))
    s, tx, ty = best[1]
    return np.array([[s, 0, tx], [0, s, ty], [0, 0, 1]], np.float64)


def fit(pairs, down=3, log=print):
    """3x3 matrix from thermal pixels to visible pixels. pairs: [(visible RGB, thermal)], frames in clear weather."""
    M0 = coarse(pairs, down)
    log('coarse: %.2f visible px per thermal px, shift %.0f, %.0f px' % (M0[0, 0], M0[0, 2], M0[1, 2]))
    # frame by frame: a small affine correction on the edge maps (ECC, which maps visible to thermal pixels)
    D = np.diag([1 / down, 1 / down, 1.])
    start, got = np.linalg.inv(D @ M0)[:2].astype(np.float32), []
    for v, (_, t) in zip(_small(pairs, down), pairs):
        try:
            got.append(cv2.findTransformECC(v, edges(t), start.copy(), cv2.MOTION_AFFINE,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5))
        except cv2.error:
            pass
    if len(got) < max(3, len(pairs) // 4):
        log('fine: only %d of %d frames converged, the coarse fit is kept' % (len(got), len(pairs)))
        return M0
    cut = np.median([c for c, _ in got])
    A = np.median([a for c, a in got if c >= cut], 0)           # the half of the frames that agree best
    log('fine: %d of %d frames converged, median agreement %.2f' % (len(got), len(pairs), cut))
    return np.linalg.inv(D) @ np.linalg.inv(np.vstack([A, [0, 0, 1]]))


def figures(dirs, names, M, reach=44, step=2, tall=30, alone=(110, 150)):
    """[(distance in m, dx, dy)]: where the pedestrians of the labels are in the thermal frame registered with M, as the
    shift of their box that holds the most warmth against its surroundings. Only pedestrians of at least `tall` px
    with no other labelled object within `alone` px, and only where a warm figure is clear."""
    x0, y0, x1, y1, out = None, None, None, None, []
    for n in names:
        labs = [l.split() for l in (dirs['cam_left_labels_TMP'] / (n + '.txt')).read_text().splitlines() if len(l.split()) > 13]
        every = [[float(v) for v in f[4:8]] for f in labs if f[0] != 'DontCare']
        near = lambda b: sum(1 for q in every if abs(q[0] + q[2] - b[0] - b[2]) < 2 * alone[0] and abs(q[1] + q[3] - b[1] - b[3]) < 2 * alone[1])
        peds = [([int(float(v)) for v in f[4:8]], float(f[13])) for f in labs if f[0] == 'Pedestrian' and float(f[7]) - float(f[5]) >= tall]
        peds = [(b, z) for b, z in peds if near(b) == 1]
        if not peds:
            continue
        rgb, th = read(dirs, n)
        if x0 is None:
            x0, y0, x1, y1 = footprint(M, th.shape[1], th.shape[0], rgb.shape[1], rgb.shape[0])
        ii = cv2.integral(register(th, M, rgb.shape[1], rgb.shape[0]).astype(np.float32))
        mean = lambda a, b, c, d: (ii[d, c] - ii[b, c] - ii[d, a] + ii[b, a]) / max((c - a) * (d - b), 1)
        for (a, b, c, d), z in peds:
            w, h = c - a, d - b
            if a - reach - w < x0 or c + reach + w > x1 or b - reach - h // 2 < y0 or d + reach + h // 2 > y1:
                continue
            best = max((mean(a + dx, b + dy, c + dx, d + dy) - mean(a + dx - w // 2, b + dy - h // 4, c + dx + w // 2, d + dy + h // 4), dx, dy)
                       for dy in range(-reach, reach + 1, step) for dx in range(-reach, reach + 1, step))
            if best[0] > 6 and max(abs(best[1]), abs(best[2])) < reach:      # a clear warm figure, not at the edge of the search
                out.append((z, best[1], best[2]))
    return np.array(out, float).reshape(-1, 3)


def parallax(obj):
    """(ax, bx, ay, by) of displacement = a + b / distance, fitted to the rows of figures() without the far outliers."""
    A, out = np.stack([np.ones(len(obj)), 1 / obj[:, 0]], 1), []
    for col in (1, 2):
        keep = np.ones(len(obj), bool)
        for _ in range(3):
            c = np.linalg.lstsq(A[keep], obj[keep, col], rcond=None)[0]
            r = np.abs(obj[:, col] - A @ c)
            keep = r <= max(2.5 * np.median(r[keep]), 4)
        out += list(c)
    return out


def left(obj, at=(15, 25, 35, 50, 80)):
    """A line per range of distances: how far the figures are from their boxes."""
    lines = []
    for lo, hi in zip(at[:-1], at[1:]):
        k = (obj[:, 0] >= lo) & (obj[:, 0] < hi)
        if k.sum() >= 3:
            lines.append('  %2d-%2d m: %3d figures, off by %+.0f px across and %+.0f px down (median); within 8 px: %.0f %%'
                         % (lo, hi, k.sum(), np.median(obj[k, 1]), np.median(obj[k, 2]), 100 * (np.abs(obj[k, 1:]).max(1) <= 8).mean()))
    return '\n'.join(lines + ['  all: %d figures, within 8 px: %.0f %%, within 16 px: %.0f %%'
                              % (len(obj), 100 * (np.abs(obj[:, 1:]).max(1) <= 8).mean(), 100 * (np.abs(obj[:, 1:]).max(1) <= 16).mean())])


def register(th, M, w, h):
    """The thermal frame on the grid of the visible frame; outside its field of view the nearest edge pixel repeats."""
    return cv2.warpPerspective(th, np.asarray(M, np.float64), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def footprint(M, tw, th, w, h):
    """(x0, y0, x1, y1): the upright rectangle of the visible frame that the thermal camera covers in full."""
    c = cv2.perspectiveTransform(np.float32([[[0, 0]], [[tw, 0]], [[tw, th]], [[0, th]]]), np.asarray(M, np.float64))[:, 0]
    x0, x1 = max(c[0, 0], c[3, 0], 0), min(c[1, 0], c[2, 0], w)
    y0, y1 = max(c[0, 1], c[1, 1], 0), min(c[2, 1], c[3, 1], h)
    return int(np.ceil(x0)), int(np.ceil(y0)), int(np.floor(x1)), int(np.floor(y1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/public/stf')
    ap.add_argument('--fetch', metavar='PAGE', help='the saved page with the signed download links: fetch the frames, labels and lists, then stop')
    ap.add_argument('--frames', type=int, default=60, help='frames in clear weather to fit on')
    ap.add_argument('--distance', type=float, default=35., help='the distance in m at which the registration is to be right')
    ap.add_argument('--check', help='write a sheet: visible and registered thermal frames with the labelled boxes on both')
    a = ap.parse_args()
    if a.fetch:
        return fetch(a.fetch, a.root)
    dirs = folders(a.root)
    names = split(dirs, CLEAR)
    if not names:
        raise SystemExit('no frame of %s has both a visible and a thermal picture' % ', '.join(CLEAR))
    names = names[::max(1, len(names) // a.frames)][:a.frames]
    pairs = [read(dirs, n) for n in names]
    M = fit(pairs)
    (th, tw), (h, w) = pairs[0][1].shape, pairs[0][0].shape[:2]
    out = dict(thermal_size=[tw, th], visible_size=[w, h], frames=len(pairs), scene_fit=M.tolist())
    obj = figures(dirs, split(dirs, CLEAR), M)
    if len(obj) >= 20:
        ax, bx, ay, by = parallax(obj)
        print('%d pedestrians alone in clear weather, with the fit on the scene:\n%s' % (len(obj), left(obj)))
        print('displacement: %+.1f %+.0f / distance px across, %+.1f %+.0f / distance px down' % (ax, bx, ay, by))
        M = np.array([[1, 0, -(ax + bx / a.distance)], [0, 1, -(ay + by / a.distance)], [0, 0, 1]]) @ M      # the figure goes back onto its box
        out.update(parallax=[ax, bx, ay, by], distance=a.distance)
        fog = figures(dirs, split(dirs, FOG), M)
        print('moved to be right at %.0f m. Clear weather again:\n%s' % (a.distance, left(figures(dirs, split(dirs, CLEAR), M))))
        if len(fog):
            print('the fog frames, which the fit did not see:\n%s' % left(fog))
            out['fog_check'] = dict(figures=len(fog), within_8px=float((np.abs(fog[:, 1:]).max(1) <= 8).mean()), within_16px=float((np.abs(fog[:, 1:]).max(1) <= 16).mean()))
    else:
        print('only %d pedestrians alone in the clear frames: the fit on the scene is kept' % len(obj))
    out.update(fir_to_rgb=M.tolist(), footprint=footprint(M, tw, th, w, h))
    (Path(a.root) / 'fir_to_rgb.json').write_text(json.dumps(out, indent=1))
    print('%s: the thermal camera covers x %d-%d, y %d-%d of the %d x %d visible frame' % (Path(a.root) / 'fir_to_rgb.json', *np.array(out['footprint'])[[0, 2, 1, 3]], w, h))
    if a.check:
        x0, y0, x1, y1 = out['footprint']
        fog, rows = split(dirs, ('dense_fog_day', 'dense_fog_night')), []
        boxes = lambda n: [[int(float(v)) for v in f[4:8]] for f in (l.split() for l in (dirs['cam_left_labels_TMP'] / (n + '.txt')).read_text().splitlines())
                           if f[0] in ('Pedestrian', 'PassengerCar', 'LargeVehicle', 'Vehicle')]
        count = lambda names: sorted(names, key=lambda n: -len(boxes(n)))[:60:20]      # three frames with many labelled objects
        for n in count(split(dirs, CLEAR)) + count(fog):
            v, t = read(dirs, n)
            r = register(t, M, w, h)[y0:y1, x0:x1].astype(np.float32)
            lo, hi = np.percentile(r, (.5, 99.5))
            pair = [np.ascontiguousarray(v[y0:y1, x0:x1]), np.dstack([np.clip((r - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)] * 3)]
            for im in pair:
                for bx in boxes(n):
                    cv2.rectangle(im, (bx[0] - x0, bx[1] - y0), (bx[2] - x0, bx[3] - y0), (255, 220, 0), 2)
            rows.append(cv2.resize(np.hstack(pair), None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA))
        Path(a.check).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.check, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print('%s: visible | thermal as registered, with the labelled boxes on both; three clear frames, three in dense fog' % a.check)


if __name__ == '__main__':
    main()
