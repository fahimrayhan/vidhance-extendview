"""Traditional fusion without training, for scoring next to the networks: the Laplacian pyramid fusion of the team's
fusion notebooks (laplacian_pyramid.ipynb), with its parameters.

    fuse = classic.load('laplacian_pyramid')        # fuse(visible_bgr uint8, thermal_bgr uint8) -> fused bgr uint8

Only the luminance is fused; the colour of the visible frame is kept.
"""
import cv2
import numpy as np

NAMES = ('laplacian_pyramid',)
LEVELS, BASE_WEIGHT, ENERGY_KSIZE = 5, 0.6, 5


def _laplacian(img):
    g = [img]
    for _ in range(LEVELS):
        g.append(cv2.pyrDown(g[-1]))
    return [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0])) for i in range(LEVELS)] + [g[-1]]


def _fuse_gray(yv, t):
    """Each detail band from the frame with more local detail energy, the low-pass base as a weighted mean."""
    lv, lt, k = _laplacian(yv), _laplacian(t), (ENERGY_KSIZE, ENERGY_KSIZE)
    img = BASE_WEIGHT * lv[-1] + (1 - BASE_WEIGHT) * lt[-1]
    for a, b in zip(reversed(lv[:-1]), reversed(lt[:-1])):
        band = np.where(cv2.GaussianBlur(np.abs(a), k, 0) >= cv2.GaussianBlur(np.abs(b), k, 0), a, b)
        img = cv2.pyrUp(img, dstsize=(band.shape[1], band.shape[0])) + band
    return np.clip(img, 0, 1)


def laplacian_pyramid(visible_bgr, thermal_bgr):
    ycc = cv2.cvtColor(visible_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32) / 255.0
    ycc[..., 0] = _fuse_gray(ycc[..., 0], cv2.cvtColor(thermal_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)
    return cv2.cvtColor((np.clip(ycc, 0, 1) * 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def load(name):
    if name not in NAMES:
        raise ValueError('fusion method %r, known: %s' % (name, ', '.join(NAMES)))
    return laplacian_pyramid
