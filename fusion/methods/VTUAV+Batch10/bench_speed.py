"""Can the pipeline run at 30 fps? Cost (MACs) and latency of each stage: FFA-Net, RFN-Nest, thermal post-processing.

From the repo root, on the device to test (weights are random: speed does not depend on them):
    python fusion/methods/VTUAV+Batch10/bench_speed.py [--res 1280x720,640x360] [--ov GPU]
--cuda also times the networks on an NVIDIA GPU (e.g. the L40s of UPPMAX, as an upper bound for any iGPU).
--ov GPU also runs the networks with OpenVINO on an Intel integrated GPU (pip install openvino; needs the Intel
compute runtime, intel-opencl-icd on Ubuntu). Timings are per frame, without TTA (TTA multiplies the network cost by 4)
and without tiling. 30 fps = 33 ms for the whole pipeline.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / '_vendor' / 'imagefusion-rfn-nest'))


# ---------------------------------------------------------------- networks (as in VTUAV+Batch6/combinations.ipynb)
class PALayer(nn.Module):
    def __init__(s, c):
        super().__init__(); s.pa = nn.Sequential(nn.Conv2d(c, c // 8, 1), nn.ReLU(True), nn.Conv2d(c // 8, 1, 1), nn.Sigmoid())
    def forward(s, x): return x * s.pa(x)
class CALayer(nn.Module):
    def __init__(s, c):
        super().__init__(); s.ca = nn.Sequential(nn.Conv2d(c, c // 8, 1), nn.ReLU(True), nn.Conv2d(c // 8, c, 1), nn.Sigmoid())
    def forward(s, x): return x * s.ca(x.mean((2, 3), keepdim=True))
class Block(nn.Module):
    def __init__(s, d):
        super().__init__(); s.conv1, s.conv2 = nn.Conv2d(d, d, 3, padding=1), nn.Conv2d(d, d, 3, padding=1)
        s.act1 = nn.ReLU(True); s.calayer, s.palayer = CALayer(d), PALayer(d)
    def forward(s, x): return s.palayer(s.calayer(s.conv2(s.act1(s.conv1(x)) + x))) + x
class Group(nn.Module):
    def __init__(s, d, n):
        super().__init__(); s.gp = nn.Sequential(*[Block(d) for _ in range(n)], nn.Conv2d(d, d, 3, padding=1))
    def forward(s, x): return s.gp(x) + x
class FFA(nn.Module):
    def __init__(s, d=64, n=19):
        super().__init__(); s.g1, s.g2, s.g3 = Group(d, n), Group(d, n), Group(d, n)
        s.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(d * 3, d // 16, 1), nn.ReLU(True), nn.Conv2d(d // 16, d * 3, 1), nn.Sigmoid())
        s.palayer = PALayer(d); s.pre = nn.Sequential(nn.Conv2d(3, d, 3, padding=1))
        s.post = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.Conv2d(d, 3, 3, padding=1))
    def forward(s, x):
        r1 = s.g1(s.pre(x)); r2 = s.g2(r1); r3 = s.g3(r2)
        w = s.ca(torch.cat([r1, r2, r3], 1)).view(-1, 3, 64)[..., None, None]
        return s.post(s.palayer(w[:, 0] * r1 + w[:, 1] * r2 + w[:, 2] * r3)) + x
class RFN(nn.Module):
    def __init__(s):
        super().__init__()
        from net import NestFuse_light2_nodense, Fusion_network
        nb = [64, 112, 160, 208, 256]; s.nest, s.rfn = NestFuse_light2_nodense(nb, 1, 1, deepsupervision=False), Fusion_network(nb, 'res')
    def forward(s, x, ir):
        h, w = x.shape[-2:]; pad = (0, -w % 16, 0, -h % 16); x, ir = F.pad(x, pad), F.pad(ir, pad)   # as in the notebook
        y = .299 * x[:, :1] + .587 * x[:, 1:2] + .114 * x[:, 2:3]
        return x + s.nest.decoder_train(s.rfn(s.nest.encoder(ir), s.nest.encoder(y)))[0] - y


def macs(net, inputs):
    """Multiply-accumulates of the conv / linear layers for one forward pass."""
    tot = [0]
    def hook(m, i, o):
        if isinstance(m, nn.Conv2d): tot[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear): tot[0] += o.numel() * m.in_features
    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad(): net(*inputs)
    for h in hs: h.remove()
    return tot[0]


def timeit(fn, n, warm=1, sync=lambda: None):
    for _ in range(warm): fn()
    sync(); t = time.perf_counter()
    for _ in range(n): fn()
    sync(); return (time.perf_counter() - t) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='1280x1024,640x512,320x256')
    ap.add_argument('--ov', help='OpenVINO device, e.g. GPU (Intel iGPU) or CPU')
    ap.add_argument('--cuda', action='store_true', help='also time the networks on the CUDA GPU (fp32 and fp16 autocast)')
    ap.add_argument('--no_cpu', action='store_true', help='skip the (slow) CPU timing of the networks')
    ap.add_argument('--n', type=int, default=3, help='timed runs per measurement')
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    nets = {'ffa': FFA().eval(), 'rfn': RFN().eval()}
    print('torch %s, %d CPU threads' % (torch.__version__, torch.get_num_threads()))
    for k, m in nets.items(): print('%-4s %.2f M params' % (k, sum(p.numel() for p in m.parameters()) / 1e6))
    if a.ov:
        import openvino as ov
        core = ov.Core(); print('OpenVINO devices:', core.available_devices)
    import thermal_post as tp
    rows = []
    for r in a.res.split(','):
        W, H = map(int, r.split('x'))
        x, t = torch.rand(1, 3, H, W), torch.rand(1, 1, H, W)
        ins = {'ffa': (x,), 'rfn': (x, t)}
        res = {}
        for k, m in nets.items():
            res[k + '_GMAC'] = macs(m, ins[k]) / 1e9
            if not a.no_cpu: res[k + '_torch_ms'] = timeit(lambda: m(*ins[k]), a.n)
            if a.cuda:
                mc, ic, sync = m.cuda(), [z.cuda() for z in ins[k]], torch.cuda.synchronize
                res[k + '_cuda32_ms'] = timeit(lambda: mc(*ic), a.n, 2, sync)
                with torch.autocast('cuda', torch.float16):
                    res[k + '_cuda16_ms'] = timeit(lambda: mc(*ic), a.n, 2, sync)
                m.cpu(); torch.cuda.empty_cache()
            if a.ov:
                cm = core.compile_model(ov.convert_model(m, example_input=ins[k]), a.ov, {'INFERENCE_PRECISION_HINT': 'f16'} if a.ov == 'GPU' else {})
                req = cm.create_infer_request(); feed = [z.numpy() for z in ins[k]]
                res[k + '_ov_ms'] = timeit(lambda: req.infer(feed), a.n)
        O, T, F_ = (np.random.rand(H, W, 3).astype(np.float32), np.random.rand(H, W).astype(np.float32),
                    np.random.rand(H, W, 3).astype(np.float32))
        res['trans_ms'] = timeit(lambda: tp.transmission(F_), a.n)
        tr = tp.transmission(F_)
        res['post_ms'] = timeit(lambda: tp.apply(O, T, tr, fill=.7, hp=1, fc0=.015), a.n)
        print('\n%dx%d' % (W, H))
        for k, v in res.items(): print('  %-14s %10.1f' % (k, v))
        dev = '_ov_ms' if a.ov else '_cuda16_ms' if a.cuda else '_torch_ms'
        if 'ffa' + dev not in res: continue
        tot = res['ffa' + dev] + res['rfn' + dev] + res['trans_ms'] + res['post_ms']
        print('  total %.0f ms -> %.2f fps (30 fps = 33 ms)' % (tot, 1000 / tot))


if __name__ == '__main__':
    main()
