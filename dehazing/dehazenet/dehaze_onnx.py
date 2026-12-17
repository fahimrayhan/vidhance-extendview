import argparse, glob, os, time
import cv2
import numpy as np
import onnxruntime as ort

#DehazeNet v19a inference with ONNX Runtime + OpenCV (no PyTorch): same steps as dehaze_full(..., t_lb=True)
LONG_SIDE, T_MIN, GF_RADIUS, GF_EPS = 512, 0.1, 60, 1e-3


def guided_filter(guide, src, r=GF_RADIUS, eps=GF_EPS):
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mean_I, mean_p = box(guide), box(src)
    a = (box(guide * src) - mean_I * mean_p) / (box(guide * guide) - mean_I * mean_I + eps)
    b = mean_p - a * mean_I
    return box(a) * guide + box(b)


class Dehazer:
    def __init__(self, onnx_path, providers=None):
        providers = providers or [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()   #cores this job may use
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = n, 1
        cv2.setNumThreads(n)
        self.sess = ort.InferenceSession(onnx_path, so, providers=providers)

    def __call__(self, rgb):
        #rgb: HxWx3 uint8 -> dehazed HxWx3 uint8
        H, W = rgb.shape[:2]
        s = LONG_SIDE / max(H, W)
        I = rgb.astype(np.float32) / 255
        small = cv2.resize(I, (int(W * s), int(H * s)), interpolation=cv2.INTER_LINEAR)
        t, A = self.sess.run(None, {"image": small.transpose(2, 0, 1)[None]})
        A = A[0]
        t = cv2.resize(t[0, 0], (W, H), interpolation=cv2.INTER_LINEAR)
        t = guided_filter(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, t)
        t = np.maximum(t, 1 - (I / np.maximum(A, 1e-3)).min(2))     #lower bound: J never below 0
        J = np.clip((I - A) / np.maximum(t, T_MIN)[..., None] + A, 0, 1)
        return (J * 255 + 0.5).astype(np.uint8)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default="checkpoints/dehazenet_v19a.onnx")
    p.add_argument("--input", required=True)      #folder of images (searched recursively) or a video file
    p.add_argument("--out", required=True)
    p.add_argument("--side", action="store_true") #video: write input | output side by side
    args = p.parse_args()
    dh = Dehazer(args.onnx)
    print("providers:", dh.sess.get_providers(), "| threads:", len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
    times = []
    if os.path.isfile(args.input):
        cap = cv2.VideoCapture(args.input)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        writer = None
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t0 = time.time()
            out = dh(bgr[..., ::-1].copy())[..., ::-1]
            times.append(time.time() - t0)
            frame = np.hstack([bgr, out]) if args.side else out
            if writer is None:
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
            writer.write(np.ascontiguousarray(frame))
        writer.release()
    else:
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        files = sorted(f for f in glob.glob(f"{args.input}/**/*", recursive=True) if f.lower().endswith(exts))
        for f in files:
            bgr = cv2.imread(f, cv2.IMREAD_COLOR)
            t0 = time.time()
            out = dh(bgr[..., ::-1].copy())[..., ::-1]
            times.append(time.time() - t0)
            dst = os.path.join(args.out, os.path.relpath(f, args.input))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not cv2.imwrite(dst, out):
                raise IOError(f"could not write {dst} (disk full?)")
    dt = np.mean(times[1:]) if len(times) > 1 else times[0]
    print(f"{args.out} | {len(times)} frames | {dt:.3f} s/frame | {1 / dt:.1f} fps")
