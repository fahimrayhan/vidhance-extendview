import argparse, os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dehazenet import DehazeNet, recover
from resynth import estimate_tA, synth

p = argparse.ArgumentParser()
p.add_argument("--cache", default="data/train_cache_6scenes_step5_512.npz")
p.add_argument("--ckpt", default="checkpoints/dehazenet_v11.pth")
p.add_argument("--p_synth", type=float, default=0.5)      #share of samples with re-synthesised haze
p.add_argument("--v_min", type=float, default=100)
p.add_argument("--v_max", type=float, default=1000)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--crop", type=int, default=256)
p.add_argument("--w_phys", type=float, default=0.5)        #weight of the t/A supervision from the estimated haze
p.add_argument("--tint", type=float, default=0.0)          #max warm/cool tint of the scene light on synthetic samples (v12)
p.add_argument("--dim_min", type=float, default=1.0)       #min brightness scale of the scene light on synthetic samples (v12)
p.add_argument("--w_ssim", type=float, default=0.0)        #weight of 1 - SSIM on the recovered image (v14)
p.add_argument("--w_lpips", type=float, default=0.0)       #weight of LPIPS on the recovered image (v14)
p.add_argument("--lpips_y", action="store_true")         #LPIPS on luminance only, so it cannot shift colour (v15)
p.add_argument("--init", default=None)                    #start from these weights (fine-tuning)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(args.seed); np.random.seed(args.seed)
data = np.load(args.cache)
hazy_all = data["hazy"].astype(np.float32) / 255
gt_all = data["gt"].astype(np.float32) / 255
print(len(gt_all), "pairs")

#t map and A per frame, estimated once from the rendered pair
tA = [estimate_tA(h, g) for h, g in zip(hazy_all, gt_all)]
psnr = [10 * np.log10(1 / np.mean((synth(g, t, A) - h) ** 2)) for (t, A), h, g in zip(tA, hazy_all, gt_all)]
print(f"re-synthesis check at V=196: PSNR vs rendered hazy {np.mean(psnr):.2f} dB (min {np.min(psnr):.2f})")
print("A first frame of each 60:", [np.round(tA[i][1], 3).tolist() for i in range(0, len(tA), 60)])

os.makedirs("outputs/synth_examples", exist_ok=True)
i = len(gt_all) // 2
row = [hazy_all[i]] + [synth(gt_all[i], *tA[i], v) for v in (50, 196, 1000)] + [gt_all[i]]
cv2.imwrite("outputs/synth_examples/rendered_v50_v196_v1000_gt.png",
            cv2.cvtColor((np.concatenate(row, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


class PairDataset(torch.utils.data.Dataset):
    #random crop + flip; with prob p_synth the haze is re-synthesised at a random visibility and airlight
    def __len__(self):
        return len(gt_all)

    def __getitem__(self, i):
        hazy, gt = hazy_all[i], gt_all[i]
        t, A = tA[i]
        y = np.random.randint(0, gt.shape[0] - args.crop + 1)
        x = np.random.randint(0, gt.shape[1] - args.crop + 1)
        sl = (slice(y, y + args.crop), slice(x, x + args.crop))
        hazy, gt, t = hazy[sl], gt[sl], t[sl]
        if np.random.rand() < args.p_synth:
            v = np.exp(np.random.uniform(np.log(args.v_min), np.log(args.v_max)))
            A = np.clip(A * np.random.uniform(0.8, 1.2, 3), 0, 1).astype(np.float32)
            if args.tint > 0 or args.dim_min < 1:
                #same light for scene and airlight: warm/cool (R vs B), slight green/magenta, dimming
                a, b = np.random.uniform(-args.tint, args.tint), np.random.uniform(-args.tint / 3, args.tint / 3)
                k = np.exp(np.random.uniform(np.log(args.dim_min), 0))
                g = (k * np.array([1 + a, 1 + b, 1 - a])).astype(np.float32)
                gt = np.clip(gt * g, 0, 1)
                A = np.clip(A * g, 0, 1).astype(np.float32)
            hazy = synth(gt, t, A, v)
            t = t ** (196.0 / v)
        if np.random.rand() < 0.5:
            hazy, gt, t = hazy[:, ::-1], gt[:, ::-1], t[:, ::-1]
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float()
        return to_t(hazy), to_t(gt), to_t(t[..., None]), torch.from_numpy(A)


loader = torch.utils.data.DataLoader(
    PairDataset(), batch_size=args.batch, shuffle=True, num_workers=4, persistent_workers=True, drop_last=True,
    worker_init_fn=lambda w: np.random.seed((torch.initial_seed() + w) % 2 ** 32))

def ssim(x, y, k=11):
    #mean SSIM with a k x k box window
    pool = lambda a: F.avg_pool2d(a, k, 1, k // 2, count_include_pad=False)
    mx, my = pool(x), pool(y)
    vx, vy, cxy = pool(x * x) - mx ** 2, pool(y * y) - my ** 2, pool(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))).mean()


lpips = None
if args.w_lpips > 0:
    import pyiqa
    lpips = pyiqa.create_metric("lpips", as_loss=True, device=device)


#same architecture and init as v8, trained from scratch
net = DehazeNet().to(device)
#A starts at the mean estimated airlight (about 0.3), not 0.88: a bright A on dark frames pushed t to 1 (collapse)
A_mean = np.mean([A for _, A in tA], axis=0)
net.a_head[-2].bias.data = torch.logit(torch.from_numpy(A_mean)).to(device)
nn.init.zeros_(net.t_body[-1].weight)
nn.init.zeros_(net.t_body[-1].bias)
if args.init:
    net.load_state_dict(torch.load(args.init, map_location=device))

opt = torch.optim.Adam(net.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
for epoch in range(args.epochs):
    net.train()
    total = 0
    for hazy, gt, t_ref, A_ref in loader:
        hazy, gt, t_ref, A_ref = hazy.to(device), gt.to(device), t_ref.to(device), A_ref.to(device)
        t, A = net(hazy)
        #image loss + direct supervision of t and A with the estimated (or re-synthesised) haze
        J = recover(hazy, t, A)
        loss = F.l1_loss(J, gt) + args.w_phys * (F.l1_loss(t, t_ref) + F.l1_loss(A, A_ref))
        if args.w_ssim > 0:
            loss = loss + args.w_ssim * (1 - ssim(J, gt))
        if lpips is not None:
            if args.lpips_y:
                y = lambda a: (0.299 * a[:, :1] + 0.587 * a[:, 1:2] + 0.114 * a[:, 2:]).expand(-1, 3, -1, -1)
                loss = loss + args.w_lpips * lpips(y(J), y(gt)).mean()
            else:
                loss = loss + args.w_lpips * lpips(J, gt).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        total += loss.item()
    sched.step()
    #mean t close to 1 means the model collapsed to J = I
    print(f"epoch {epoch + 1}/{args.epochs} | L1 {total / len(loader):.4f} | t mean {t.mean().item():.3f}", flush=True)

torch.save(net.state_dict(), args.ckpt)
