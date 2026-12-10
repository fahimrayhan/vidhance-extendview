import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LONG_SIDE = 512
T_MIN = 0.1
GF_RADIUS = 60
GF_EPS = 1e-3


class DehazeNet(nn.Module):
    #v8: larger t branch (32 ch, dilated 1/2/4/8/16); A branch from v2
    def __init__(self, c=32):
        super().__init__()
        layers = [nn.Conv2d(3, c, 3, padding=1), nn.ReLU()]
        for d in (2, 4, 8, 16):
            layers += [nn.Conv2d(c, c, 3, padding=d, dilation=d), nn.ReLU()]
        layers += [nn.Conv2d(c, 1, 3, padding=1)]
        self.t_body = nn.Sequential(*layers)
        self.a_head = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32, 3), nn.Sigmoid())

    def forward(self, x):
        return torch.sigmoid(self.t_body(x)), self.a_head(x)


def recover(I, t, A):
    A = A[:, :, None, None]
    return ((I - A) / t.clamp(min=T_MIN) + A).clamp(0, 1)


def guided_filter(guide, src, r=GF_RADIUS, eps=GF_EPS):
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mean_I, mean_p = box(guide), box(src)
    a = (box(guide * src) - mean_I * mean_p) / (box(guide * guide) - mean_I * mean_I + eps)
    b = mean_p - a * mean_I
    return box(a) * guide + box(b)


def _box_w(x, r):
    #mean over a 2r+1 window along the last axis, window clipped at the border (integral image)
    W = x.shape[-1]
    c = F.pad(x.cumsum(-1), (1, 0))
    i = torch.arange(W, device=x.device)
    hi, lo = (i + r + 1).clamp(max=W), (i - r).clamp(min=0)
    return (c[..., hi] - c[..., lo]) / (hi - lo)


def box_t(x, r):
    return _box_w(_box_w(x, r).transpose(-1, -2), r).transpose(-1, -2)


def guided_filter_t(guide, src, r=GF_RADIUS, eps=GF_EPS):
    #same as guided_filter, on GPU tensors
    mean_I, mean_p = box_t(guide, r), box_t(src, r)
    a = (box_t(guide * src, r) - mean_I * mean_p) / (box_t(guide * guide, r) - mean_I * mean_I + eps)
    b = mean_p - a * mean_I
    return box_t(a, r) * guide + box_t(b, r)


@torch.no_grad()
def dehaze_fast(net, rgb, device, t_lb=True):
    #final model inference, all on GPU: t and A at long side 512, guided filter + t lower bound at full size
    I = torch.from_numpy(rgb).to(device).permute(2, 0, 1)[None].float().div(255)
    H, W = I.shape[2:]
    I_small = F.interpolate(I, scale_factor=LONG_SIDE / max(H, W), mode='bilinear')
    t_small, A = net(I_small)
    t = F.interpolate(t_small, size=(H, W), mode='bilinear')
    gray = (0.299 * I[:, 0] + 0.587 * I[:, 1] + 0.114 * I[:, 2])[:, None]
    t = guided_filter_t(gray, t)
    if t_lb:
        t = torch.maximum(t, 1 - (I / A[:, :, None, None].clamp(min=1e-3)).amin(1, keepdim=True))
    J = recover(I, t, A)
    return J[0].permute(1, 2, 0).mul(255).add(0.5).byte().cpu().numpy(), t


@torch.no_grad()
def dehaze_full(net, rgb, device, t_max=1.0, res=None, t_lb=False, a_net=None, a_grey=False):
    #t and A at long side 512, t upsampled + guided filter, then capped at t_max
    I = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().div(255).to(device)
    H, W = I.shape[2:]
    I_small = F.interpolate(I, scale_factor=LONG_SIDE / max(H, W), mode='bilinear')
    t_small, A = net(I_small)
    if a_net is not None:
        A = a_net(I_small)[1]                                      #A from another model (e.g. v8), t from net
    if a_grey:
        A = A.mean(1, keepdim=True).expand_as(A)                   #colourless airlight
    t = F.interpolate(t_small, size=(H, W), mode='bilinear')[0, 0].cpu().numpy()
    t = guided_filter(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, t)
    t = np.minimum(t, t_max)
    if t_lb:
        #lower bound so that J = (I - A) / t + A never goes below 0: t >= 1 - min_c(I_c / A_c)
        a = A[0].cpu().numpy()
        t = np.maximum(t, 1 - (rgb.astype(np.float32) / 255 / np.maximum(a, 1e-3)).min(2))
    J = recover(I, torch.from_numpy(t).to(device)[None, None], A)
    if res is not None:
        #residual at the training scale (long side 512), then upsampled
        R = res(I_small, recover(I_small, t_small.clamp(max=t_max), A))
        J = (J + F.interpolate(R, size=(H, W), mode='bilinear')).clamp(0, 1)
    return (J[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8), t


class HighPassResidual(nn.Module):
    #v10: detail-only residual, R - blur(R) has zero local mean so brightness stays with the physics branch
    def __init__(self, c=16, max_gain=0.1, blur=15):
        super().__init__()
        self.max_gain, self.blur = max_gain, blur
        self.body = nn.Sequential(
            nn.Conv2d(6, c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, I, Jp):
        R = self.max_gain * torch.tanh(self.body(torch.cat([I, Jp], dim=1)))
        return R - F.avg_pool2d(R, self.blur, stride=1, padding=self.blur // 2, count_include_pad=False)
