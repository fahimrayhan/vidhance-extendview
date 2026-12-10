"""The networks. Every model is `net(x, ir) -> J`: x hazy RGB (B, 3, H, W) and ir thermal (B, 1, H, W) in [0, 1], J the
unclamped fog-free estimate. `build(spec)` takes a dict, see experiments.py.

  unet      the NAF U-Net of the results (block='naf': the block and the layout of NAFNet with fewer blocks and
            scales, Chen, Chu, Zhang and Sun, "Simple Baselines for Image Restoration", ECCV 2022) or a residual
            U-Net (block='res'). fusion='none': RGB only;
            fusion='dual': a second, smaller encoder for the thermal frame, added to the RGB features at every scale.
            The fusion layers start as the identity, so the model starts from the same function as its RGB-only twin.
            The U-Net gives a residual: J = I + f
  aod, tinyphys, ffa   three smaller published dehazers, RGB only, for the comparison of networks
  fast      a small network for a whole frame in one pass, for embedded hardware (Fast): works at 1/4 of the resolution,
            gives a gain and an offset for every pixel plus a residual. fusion='early': the thermal frame is a fourth
            input channel
  iassf     the transformer of IASSF for joint dehazing and fusion (Joint)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- blocks ----
class LayerNorm2d(nn.Module):
    """Layer norm over the channels of each pixel. F.layer_norm stays in float32 under autocast (the variance
    underflows in fp16) and is the fastest of the variants tried, with the network in channels-last memory format."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.w, self.b, self.c, self.eps = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c)), c, eps

    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), (self.c,), self.w, self.b, self.eps).permute(0, 3, 1, 2)


class NAFBlock(nn.Module):
    """NAFNet block (Chen, Chu, Zhang and Sun, "Simple Baselines for Image Restoration", ECCV 2022): depthwise conv,
    SimpleGate, simplified channel attention."""

    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = LayerNorm2d(c), LayerNorm2d(c)
        self.c1, self.dw = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.sca, self.c3 = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.c4, self.c5 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        self.beta, self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1)), nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        a, b = self.dw(self.c1(self.n1(x))).chunk(2, 1)
        y = a * b
        x = x + self.c3(y * self.sca(y.mean((2, 3), keepdim=True))) * self.beta
        a, b = self.c4(self.n2(x)).chunk(2, 1)
        return x + self.c5(a * b) * self.gamma


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(x)))


BLOCKS = dict(naf=NAFBlock, res=ResBlock)


def _zero(conv):
    nn.init.zeros_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    return conv


class FuseCat(nn.Module):
    """RGB features x (c channels) plus a 1x1 convolution of [x, thermal features f (k channels)]; starts as x."""

    def __init__(self, c, k):
        super().__init__()
        self.p = _zero(nn.Conv2d(c + k, c, 1))

    def forward(self, x, f):
        return x + self.p(torch.cat([x, f], 1))


# ---- U-Net backbone ----
class UNet(nn.Module):
    def __init__(self, block='naf', width=32, enc=(2, 2, 4), mid=6, dec=(2, 2, 2), fusion='none', in_ch=3, out_ch=3):
        super().__init__()
        assert fusion in ('none', 'dual'), fusion
        B, self.dual = BLOCKS[block], fusion == 'dual'
        stack = lambda c, n: nn.Sequential(*[B(c) for _ in range(n)])
        self.intro = nn.Conv2d(in_ch, width, 3, padding=1)
        self.encs, self.downs, self.ups, self.decs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc:
            self.encs.append(stack(c, n))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            c *= 2
        self.mid = stack(c, mid)
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decs.append(stack(c, n))
        self.out = nn.Conv2d(width, out_ch, 3, padding=1)
        if self.dual:                                           # thermal encoder at half the width, one block per scale
            c, k = width, width // 2
            self.ir_intro = nn.Conv2d(1, k, 3, padding=1)
            self.ir_encs, self.ir_downs, self.fuse = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            for _ in enc:
                self.ir_encs.append(B(k))
                self.fuse.append(FuseCat(c, k))
                self.ir_downs.append(nn.Conv2d(k, 2 * k, 2, 2))
                c, k = 2 * c, 2 * k
            self.ir_mid, self.fuse_mid = B(k), FuseCat(c, k)

    def forward(self, x, ir):
        h, w = x.shape[-2:]
        m = 2 ** len(self.encs)
        pad = (0, -w % m, 0, -h % m)
        x, ir = F.pad(x, pad, mode='reflect'), F.pad(ir, pad, mode='reflect')
        z = self.intro(x)
        f = self.ir_intro(ir) if self.dual else None
        skips = []
        for i, (e, d) in enumerate(zip(self.encs, self.downs)):
            z = e(z)
            if f is not None:
                f = self.ir_encs[i](f)
                z = self.fuse[i](z, f)
                f = self.ir_downs[i](f)
            skips.append(z)
            z = d(z)
        if f is not None:
            z = self.fuse_mid(z, self.ir_mid(f))
        z = self.mid(z)
        for u, d, s in zip(self.ups, self.decs, reversed(skips)):
            z = d(u(z) + s)
        return self.out(z)[..., :h, :w]


# ---- output: the network gives the change to the input ----
class Direct(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, ir):
        return x + self.net(x, ir).float()


class Airlight(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(in_ch, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1),
                               nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 3), nn.Sigmoid())

    def forward(self, x):
        return self.f(x)[:, :, None, None]


# ---- small published architectures, RGB only ----
class AOD(nn.Module):
    """AOD-Net (Li et al., ICCV 2017): J = K I - K + 1."""

    def __init__(self):
        super().__init__()
        C = nn.Conv2d
        self.c1, self.c2, self.c3 = C(3, 3, 1), C(3, 3, 3, padding=1), C(6, 3, 5, padding=2)
        self.c4, self.c5 = C(6, 3, 7, padding=3), C(12, 3, 3, padding=1)
        nn.init.ones_(self.c5.bias)                             # K starts near 1 (J = I); at K = 0 the ReLU is dead and J = 1

    def forward(self, x, ir):
        a = F.relu(self.c1(x))
        b = F.relu(self.c2(a))
        c = F.relu(self.c3(torch.cat([a, b], 1)))
        d = F.relu(self.c4(torch.cat([b, c], 1)))
        k = F.relu(self.c5(torch.cat([a, b, c, d], 1))).float()
        return k * x - k + 1


class TinyPhys(nn.Module):
    """The team's small physics-based DehazeNet: a dilated branch for the transmission t and a global airlight A,
    J = (I - A) / t + A."""

    def __init__(self, c=32):
        super().__init__()
        layers = [nn.Conv2d(3, c, 3, padding=1), nn.ReLU()]
        for d in (2, 4, 8, 16):
            layers += [nn.Conv2d(c, c, 3, padding=d, dilation=d), nn.ReLU()]
        self.t, self.air = nn.Sequential(*layers, nn.Conv2d(c, 1, 3, padding=1)), Airlight(3)

    def forward(self, x, ir):
        t = torch.sigmoid(self.t(x).float()).clamp(min=.1)
        A = self.air(x).float()
        return (x - A) / t + A


class _CA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c // 8, 1), nn.ReLU(True), nn.Conv2d(c // 8, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x.mean((2, 3), keepdim=True))


class _PA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c // 8, 1), nn.ReLU(True), nn.Conv2d(c // 8, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x)


class _FFABlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b, self.att = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1), nn.Sequential(_CA(c), _PA(c))

    def forward(self, x):
        return self.att(self.b(F.relu(self.a(x)) + x)) + x


class FFA(nn.Module):
    """FFA-Net (Qin et al., AAAI 2020) at a reduced size: full resolution throughout, channel + pixel attention.
    The published model is dim 64, 3 groups of 19 blocks."""

    def __init__(self, dim=48, groups=3, blocks=6):
        super().__init__()
        self.dim = dim
        self.pre = nn.Conv2d(3, dim, 3, padding=1)
        self.g = nn.ModuleList(nn.Sequential(*[_FFABlock(dim) for _ in range(blocks)], nn.Conv2d(dim, dim, 3, padding=1))
                               for _ in range(groups))
        self.w = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim * groups, dim // 16, 1), nn.ReLU(True),
                               nn.Conv2d(dim // 16, dim * groups, 1), nn.Sigmoid())
        self.pa, self.post = _PA(dim), nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.Conv2d(dim, 3, 3, padding=1))

    def forward(self, x, ir):
        z, rs = self.pre(x), []
        for g in self.g:
            z = g(z) + z
            rs.append(z)
        w = self.w(torch.cat(rs, 1)).view(-1, len(rs), self.dim, 1, 1)
        return x + self.post(self.pa(sum(w[:, i] * r for i, r in enumerate(rs)))).float()


# ---- a small network for embedded hardware ----
class FastBlock(nn.Module):
    """conv 3x3, ReLU, conv 3x3, added to the input. No normalisation layer: the second convolution starts at zero."""

    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, padding=1), _zero(nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.b(F.relu(self.a(x)))


class GateBlock(nn.Module):
    """The NAF block without its channel attention, the one part of it that looks at the whole picture: normalisation
    over the channels of each pixel, 1x1 to 2c, depthwise 3x3, a product of the two halves in place of an activation,
    1x1; then the same without the depthwise convolution. A third of the multiplications of FastBlock."""

    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = LayerNorm2d(c), LayerNorm2d(c)
        self.c1, self.dw, self.c3 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c), nn.Conv2d(c, c, 1)
        self.c4, self.c5 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        self.beta, self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1)), nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        a, b = self.dw(self.c1(self.n1(x))).chunk(2, 1)
        x = x + self.c3(a * b) * self.beta
        a, b = self.c4(self.n2(x)).chunk(2, 1)
        return x + self.c5(a * b) * self.gamma


class Fast(nn.Module):
    """A small U-Net that never works at the resolution of the frame, for a whole frame in one pass.

    The frame is folded to 1/`down` of its size (pixel unshuffle: every pixel is kept, as channels), a U-Net of plain
    convolutions and ReLUs runs there and at 1/2 and 1/4 of that, and its last layer gives, at 1/`down`:
      a gain a and an offset b for each colour, enlarged bilinearly. Haze is I = J t + A (1 - t), so removing it is
        a gain 1 / t and an offset, both as smooth as the haze; the detail of the frame passes at full resolution
      a residual r for every pixel, unfolded again (pixel shuffle), for what the frame does not hold: an object drawn
        from the thermal frame
    J = I (1 + a) + b + r. lift adds a gain c on the thermal contrast, enlarged bilinearly as well:
    J = ... + c (T - T blurred), with T blurred the mean of each 16 x 16 block of the thermal frame, enlarged.
    No layer looks at the whole picture (no pooling, no normalisation), so the output at a pixel does not depend on the
    size of the frame and no tiling is needed; only convolutions, ReLU, resize, add and multiply, which every runtime
    for embedded hardware has. block: 'res' (FastBlock) or 'gate' (GateBlock, which adds a normalisation over the
    channels of a pixel and a product). enc, mid, dec: blocks at each scale; one more entry in enc and dec is one more
    halving."""

    def __init__(self, width=32, down=4, enc=(1, 1), mid=2, dec=(1, 1), block='res', thermal=False, lift=False):
        super().__init__()
        B = dict(res=FastBlock, gate=GateBlock)[block]
        stack = lambda c, n: nn.Sequential(*[B(c) for _ in range(n)])
        assert not lift or thermal, 'lift needs the thermal frame'
        self.down, self.thermal, self.lift = down, thermal, lift
        self.stem = nn.Conv2d((4 if thermal else 3) * down * down, width, 3, padding=1)
        self.encs, self.downs, self.ups, self.decs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc:
            self.encs.append(stack(c, n))
            self.downs.append(nn.Conv2d(c, 2 * c, 3, stride=2, padding=1))
            c *= 2
        self.mid = stack(c, mid)
        for n in dec:
            self.ups.append(nn.Conv2d(c, c // 2, 1))
            c //= 2
            self.decs.append(stack(c, n))
        self.out = _zero(nn.Conv2d(width, 6 + lift + 3 * down * down, 3, padding=1))

    def forward(self, x, ir):
        h, w = x.shape[-2:]
        m = max(self.down * 2 ** len(self.encs), 16 * self.lift)
        pad = (0, -w % m, 0, -h % m)
        x, ir = F.pad(x, pad, mode='reflect'), F.pad(ir, pad, mode='reflect')
        z = F.relu(self.stem(F.pixel_unshuffle(torch.cat([x, ir], 1) if self.thermal else x, self.down)))
        skips = []
        for e, d in zip(self.encs, self.downs):
            z = e(z)
            skips.append(z)
            z = F.relu(d(z))
        z = self.mid(z)
        for u, d, s in zip(self.ups, self.decs, reversed(skips)):
            z = d(F.interpolate(u(z), scale_factor=2, mode='nearest') + s)
        o = self.out(z).float()
        g = F.interpolate(o[:, :6], scale_factor=self.down, mode='bilinear', align_corners=False)
        J = x * (1 + g[:, :3]) + g[:, 3:] + F.pixel_shuffle(o[:, 6 + self.lift:], self.down)
        if self.lift:
            c = F.interpolate(o[:, 6:7], scale_factor=self.down, mode='bilinear', align_corners=False)
            J = J + c * (ir - F.interpolate(F.avg_pool2d(ir, 16), scale_factor=16, mode='bilinear', align_corners=False))
        return J[..., :h, :w]


# ---- the transformer ----
class Joint(nn.Module):
    """The transformer for joint dehazing and fusion of IASSF (Li et al., arXiv 2411.12586), built from the classes of its
    repository (iassf.py fetches it to data/pretrained/fusion/IASSF; academic use only, so it is not copied
    here). Two parts, both trained here from scratch: a restoration network with window attention that replaces visible
    features by thermal ones where a dark-channel estimate finds dense haze, and a small fusion network with prompts that
    takes the restored picture and the thermal features. forward() returns the output of the second; `aux` holds the
    restored picture of the first, which the paper trains towards the clear frame (engine.train adds that term).
    Changed against the paper only at the edges: pictures in 0..1 (the paper: -1..1), a one-channel thermal frame."""

    def __init__(self):
        super().__init__()
        from .iassf import networks
        m = networks()
        self.restore, self.fuse, self.aux = m.iassf(), m.RestormerUNet(), None

    def to(self, *args, **kw):
        kw.pop('memory_format', None)                           # the prompts are 5-D parameters: no channels_last for them
        return super().to(*args, **kw) if args or kw else self

    def forward(self, I, T):
        d, t = self.restore(I * 2 - 1, T.expand(-1, 3, -1, -1) * 2 - 1)
        self.aux = d * .5 + .5
        return self.fuse(d, t) * .5 + .5


# ---- registry ----
def build(spec):
    """spec: dict(arch=..., fusion='none', **architecture options)."""
    s = dict(spec)
    arch, fusion = s.pop('arch'), s.pop('fusion', 'none')
    if arch == 'iassf':
        assert fusion == 'dual' and not s, spec
        return Joint()
    if arch in ('aod', 'tinyphys', 'ffa'):
        assert fusion == 'none', '%s is RGB only' % arch
        return dict(aod=AOD, tinyphys=TinyPhys, ffa=FFA)[arch](**s)
    if arch == 'fast':
        assert fusion in ('none', 'early'), fusion
        return Fast(thermal=fusion == 'early', **s)
    assert arch == 'unet', arch
    return Direct(UNet(fusion=fusion, **s))


def uses_ir(spec):
    return spec.get('fusion', 'none') != 'none'
