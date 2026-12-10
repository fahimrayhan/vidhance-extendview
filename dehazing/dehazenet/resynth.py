import cv2
import numpy as np

V_RENDER = 196.0          #fog_visibility_m of every Forest batch 1 clip


def estimate_tA(hazy, gt, r=15):
    #hazy, gt: float32 HxWx3 in [0, 1]; I = J*t + A*(1-t) with t roughly constant in a (2r+1)^2 window
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mI, mJ = box(hazy), box(gt)
    cov = (box(hazy * gt) - mI * mJ).sum(2)
    var = (box(gt * gt) - mJ * mJ).sum(2)
    t = cov / (var + 1e-6)
    b = mI - t[..., None] * mJ
    ok = (var > np.percentile(var, 50)) & (t > 0.05) & (t < 0.9)
    A = np.median(b[ok] / (1 - t[ok][:, None]), axis=0) if ok.sum() > 100 else hazy.reshape(-1, 3).max(0)
    A = np.clip(A, 0, 1).astype(np.float32)
    #A fixed: least-squares t per window over the 3 channels
    num = box(((hazy - A) * (gt - A)).sum(2))
    den = box(((gt - A) ** 2).sum(2))
    t = np.clip(num / (den + 1e-6), 0.05, 1).astype(np.float32)
    return t, A


def synth(gt, t, A, v=V_RENDER):
    #new visibility v: beta scales by V_RENDER / v, so t' = t ** (V_RENDER / v)
    tk = (t ** (V_RENDER / v))[..., None]
    return gt * tk + A * (1 - tk)
