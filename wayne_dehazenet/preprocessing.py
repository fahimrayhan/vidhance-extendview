import cv2
import numpy as np

#steps before the ONNX network
LONG_SIDE = 512        #t and A are estimated at this size (long side), whatever the input size


def bgr_to_rgb_float(bgr):
    #OpenCV frame (H x W x 3, uint8, BGR) -> RGB float32 in [0, 1]
    return bgr[..., ::-1].astype(np.float32) / 255


def resize_long_side(img, long_side=LONG_SIDE):
    #downscale so the longer side is long_side (bilinear), keeps the aspect ratio
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)


def to_nchw(img):
    #H x W x 3 -> 1 x 3 x H x W, the ONNX input layout
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None])


def preprocess(bgr):
    #returns (full-size RGB float image, network input)
    I = bgr_to_rgb_float(bgr)
    return I, to_nchw(resize_long_side(I))
