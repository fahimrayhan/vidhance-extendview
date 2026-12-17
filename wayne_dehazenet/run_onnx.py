import argparse, glob, os, time
import cv2
import numpy as np
import onnxruntime as ort
from preprocessing import preprocess
from postprocessing import postprocess

#DehazeNet v19a with ONNX Runtime: video, folder of images or single image -> dehazed output (no PyTorch)
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class Dehazer:
    def __init__(self, onnx_path, cpu=False, threads=None):
        avail = ort.get_available_providers()
        providers = ["CPUExecutionProvider"] if cpu else [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        n = threads or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = n, 1
        cv2.setNumThreads(n)
        self.sess = ort.InferenceSession(onnx_path, so, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.threads = n

    def __call__(self, bgr):
        #one BGR uint8 frame -> dehazed BGR uint8 frame of the same size
        I, x = preprocess(bgr)
        t, A = self.sess.run(None, {self.input_name: x})
        return postprocess(t, A, I)


def label(img, text):
    cv2.rectangle(img, (0, 0), (14 * len(text) + 20, 36), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def maybe_resize(bgr, size):
    return bgr if size is None else cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)


def run_video(dh, src, dst, side, size, max_frames):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError(f"cannot open video {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    writer, times = None, []
    while max_frames is None or len(times) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        bgr = maybe_resize(bgr, size)
        t0 = time.time()
        out = dh(bgr)
        times.append(time.time() - t0)
        frame = np.hstack([label(bgr.copy(), "input"), label(out.copy(), "dehazed")]) if side else out
        if writer is None:
            writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
            if not writer.isOpened():
                raise IOError(f"cannot write video {dst}")
        writer.write(frame)
    cap.release()
    if writer is not None:
        writer.release()
    return times


def run_images(dh, files, root, dst, size):
    times = []
    for f in files:
        bgr = cv2.imread(f, cv2.IMREAD_COLOR)
        if bgr is None:
            print("skipped (not readable):", f)
            continue
        bgr = maybe_resize(bgr, size)
        t0 = time.time()
        out = dh(bgr)
        times.append(time.time() - t0)
        out_path = os.path.join(dst, os.path.relpath(f, root)) if root else dst
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        if not cv2.imwrite(out_path, out):
            raise IOError(f"could not write {out_path}")
    return times


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Dehaze a video, a folder of images or one image with DehazeNet v19a (ONNX).")
    p.add_argument("--input", required=True, help="video file, image file or folder of images (searched recursively)")
    p.add_argument("--out", required=True, help="output video / image file, or output folder for a folder input")
    p.add_argument("--onnx", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dehazenet_v19a.onnx"))
    p.add_argument("--side", action="store_true", help="video: write input | dehazed side by side")
    p.add_argument("--resize", type=int, nargs=2, metavar=("W", "H"), default=None, help="resize every frame first, e.g. 640 512")
    p.add_argument("--max_frames", type=int, default=None, help="video: stop after this many frames")
    p.add_argument("--cpu", action="store_true", help="force CPU even if a GPU provider is available")
    p.add_argument("--threads", type=int, default=None, help="CPU threads (default: all cores this process may use)")
    args = p.parse_args()

    dh = Dehazer(args.onnx, args.cpu, args.threads)
    print("providers:", dh.sess.get_providers(), "| threads:", dh.threads)
    size = tuple(args.resize) if args.resize else None
    src = args.input
    if os.path.isdir(src):
        files = sorted(f for f in glob.glob(f"{src}/**/*", recursive=True) if f.lower().endswith(IMAGE_EXTS))
        times = run_images(dh, files, src, args.out, size)
    elif src.lower().endswith(VIDEO_EXTS):
        times = run_video(dh, src, args.out, args.side, size, args.max_frames)
    else:
        times = run_images(dh, [src], None, args.out, size)
    if not times:
        raise SystemExit("no frames processed")
    dt = np.mean(times[1:]) if len(times) > 1 else times[0]   #first frame is warm-up
    print(f"{args.out} | {len(times)} frames | {dt:.3f} s/frame | {1 / dt:.1f} fps (pre + network + post)")
