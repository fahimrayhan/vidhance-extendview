import cv2
import numpy as np

#steps after the ONNX network: refine t and invert the scattering model I = J * t + A * (1 - t)
T_MIN = 0.1            #lower clamp on t in the recovery
GF_RADIUS = 60         #guided filter radius (pixels, full resolution)
GF_EPS = 1e-3          #guided filter regularisation


def guided_filter(guide, src, r=GF_RADIUS, eps=GF_EPS):
    #edge-preserving smoothing of src, following the edges of guide (He et al., 2013)
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mean_I, mean_p = box(guide), box(src)
    a = (box(guide * src) - mean_I * mean_p) / (box(guide * guide) - mean_I * mean_I + eps)
    b = mean_p - a * mean_I
    return box(a) * guide + box(b)


def refine_t(t_small, I):
    #upsample t to full size and refine it with the grey input as guide
    H, W = I.shape[:2]
    t = cv2.resize(t_small, (W, H), interpolation=cv2.INTER_LINEAR)
    grey = cv2.cvtColor((I * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255   #same grey as the evaluated version
    return guided_filter(grey, t)


def t_lower_bound(t, I, A):
    #t >= 1 - min_c(I_c / A_c), so the recovered image never goes below 0 (no black clipping)
    return np.maximum(t, 1 - (I / np.maximum(A, 1e-3)).min(2))


def recover(I, t, A):
    #J = (I - A) / t + A, clipped to [0, 1]
    return np.clip((I - A) / np.maximum(t, T_MIN)[..., None] + A, 0, 1)


def rgb_float_to_bgr(J):
    #RGB float in [0, 1] -> OpenCV frame (uint8, BGR)
    return np.ascontiguousarray((J * 255 + 0.5).astype(np.uint8)[..., ::-1])


def postprocess(t_net, A_net, I):
    #t_net: 1 x 1 x h x w, A_net: 1 x 3 (network outputs); I: full-size RGB float image -> dehazed BGR frame
    A = A_net[0]
    t = t_lower_bound(refine_t(t_net[0, 0], I), I, A)
    return rgb_float_to_bgr(recover(I, t, A))
