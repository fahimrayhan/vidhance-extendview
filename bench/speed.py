"""What a trained model costs for one frame, run as it was tested.

    python -m bench.speed "U-Net, target loss=out/bench/fuse_target/A_fusion/naf_dual" "fast=out/bench/fast_calm/D_fast/fast_w32" \\
        --size 1280 1024 --size 640 512 --threads 1 4 --out out/bench/speed.json
    python -m bench.speed --summary out/bench/speed.json

Each run is given as label=folder; folder@0.5 is the run on the frame reduced to half its size, the output enlarged
again (the two resizes are part of what is timed), folder@0.5d the same with the fine detail of the frame added back
(engine.at). For every frame size:

    GMAC      multiplications of the convolutions for one frame, in 10^9: a measure that does not depend on the machine.
              A model scored in tiles (the NAF U-Net: 256 px tiles that overlap by 64 px) pays for every tile
    GPU       frames a second on this GPU in half precision, with PyTorch, as engine.predict runs the model
    CPU       frames a second of the ONNX file with onnxruntime on this CPU, for each number of threads in --threads
              (4 threads stand for a laptop). The file is the one export_onnx.py writes: the whole frame, tiling included

Times are the median over repeats after a warm-up, the frame already in memory: reading, colour conversion and
display are not in them.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .engine import CL, DEV, at, predict
from .export_onnx import load, whole


def _median(run, least=5, seconds=3.):
    """Median time of run() over at least `least` calls and `seconds` in all, after two calls to warm up."""
    run(), run()
    ts, t0 = [], time.perf_counter()
    while len(ts) < least or (time.perf_counter() - t0 < seconds and len(ts) < 200):
        t = time.perf_counter()
        run()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def measure(run, w, h, threads=(1, 4), cpu=True):
    folder, scale, detail = at(run)
    net, m = load(folder)
    tile = m['cfg']['tile']
    row = dict(run=str(run), size=[w, h], tile=tile, scale=scale, detail=detail, params=sum(p.numel() for p in net.parameters()))
    I, T = torch.rand(1, 3, h, w), torch.rand(1, 1, h, w)
    macs = [0]

    def count(mod, _, out):
        macs[0] += out.shape[0] * out.shape[1] * out.shape[2] * out.shape[3] * mod.weight.shape[1] * mod.weight.shape[2] * mod.weight.shape[3]
    hooks = [x.register_forward_hook(count) for x in net.modules() if isinstance(x, torch.nn.Conv2d)]
    dev = DEV
    net = net.to(dev).to(memory_format=CL)
    predict(net, I.to(dev), T.to(dev), tile, scale=scale, detail=detail)
    row['gmac'] = macs[0] / 1e9
    for x in hooks:
        x.remove()
    if dev == 'cuda':
        a, b = I.to(dev), T.to(dev)

        def gpu():
            predict(net, a, b, tile, scale=scale, detail=detail)
            torch.cuda.synchronize()
        row['gpu_fps'] = 1 / _median(gpu)
    if cpu:
        import onnxruntime as ort
        net = net.cpu().float().to(memory_format=torch.contiguous_format)
        frame = whole(net, h, w, tile, scale, detail)
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / 'm.onnx')
            torch.onnx.export(frame, (I, T), None, input_names=['hazy', 'thermal'], output_names=['fused'], opset_version=18,
                              dynamo=True, verbose=False).save(f)
            feed, row['cpu_fps'] = dict(hazy=I.numpy(), thermal=T.numpy()), {}
            for n in threads:
                o = ort.SessionOptions()
                o.intra_op_num_threads = n
                s = ort.InferenceSession(f, o, providers=['CPUExecutionProvider'])
                row['cpu_fps'][str(n)] = 1 / _median(lambda: s.run(None, feed), least=3)
    return row


def summary(j):
    for size in sorted({tuple(r['size']) for r in j['rows']}, reverse=True):
        rows = [r for r in j['rows'] if tuple(r['size']) == size]
        th = sorted({t for r in rows for t in r.get('cpu_fps', {})}, key=int)
        print('\n%d x %d' % size)
        print('%-44s %10s %8s %9s' % ('', 'parameters', 'GMAC', 'GPU fps') + ''.join('%14s' % ('CPU, %s thr.' % t) for t in th))
        for r in rows:
            print('%-44s %10d %8.2f %9s' % (r['label'][:44], r['params'], r['gmac'], '%.1f' % r['gpu_fps'] if 'gpu_fps' in r else '')
                  + ''.join('%14s' % ('%.1f' % r['cpu_fps'][t] if t in r.get('cpu_fps', {}) else '') for t in th))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='*', help='label=run folder')
    ap.add_argument('--size', type=int, nargs=2, action='append', metavar=('W', 'H'), help='frame size; may be given more than once (default 1280 1024)')
    ap.add_argument('--threads', type=int, nargs='+', default=[1, 4], help='CPU threads for onnxruntime')
    ap.add_argument('--no-cpu', action='store_true', help='leave out the ONNX file on the CPU')
    ap.add_argument('--out', help='write the numbers to this json file')
    ap.add_argument('--summary', help='print the table of a json file written before and stop')
    a = ap.parse_args()
    if a.summary:
        return summary(json.loads(Path(a.summary).read_text()))
    rows = []
    for spec in a.runs:
        label, _, run = spec.rpartition('=')
        for w, h in a.size or [[1280, 1024]]:
            rows.append(dict(label=label or run, **measure(run, w, h, a.threads, not a.no_cpu)))
            print('%-40s %d x %d done' % (label, w, h), flush=True)
    import platform
    cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), platform.processor()) if Path('/proc/cpuinfo').exists() else platform.processor()
    j = dict(rows=rows, gpu=torch.cuda.get_device_name(0) if DEV == 'cuda' else None, cpu=cpu)
    if a.out:
        Path(a.out).write_text(json.dumps(j, indent=1))
    summary(j)


if __name__ == '__main__':
    main()
