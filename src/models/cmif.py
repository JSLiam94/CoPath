"""Multi-scale alignment, CE initialization, spatial and frequency fusion."""

import math
import torch
from torch import nn
import torch.nn.functional as F


def dct4():
    ix = torch.arange(4, dtype=torch.float64)
    c = torch.cos(math.pi / 4 * ix[:, None] * (ix[None] + 0.5)) * math.sqrt(0.5)
    c[0] *= math.sqrt(0.5)
    kernel = torch.einsum("ux,vy->uvxy", c, c).reshape(16, 1, 4, 4)
    rr = (ix[:, None].square() + ix[None].square()).flatten()
    bands = torch.stack([(rr > 0) & (rr <= 2), (rr > 2) & (rr <= 9), rr > 9]).to(
        torch.float64
    )
    assert torch.equal(bands.sum(0), (rr > 0).double())
    return kernel.contiguous(), bands.contiguous()


def coefficients(z, k):
    b, c, h, w = z.shape
    assert (h, w) == (28, 28)
    return F.conv2d(z.reshape(b * c, 1, h, w), k, stride=4).reshape(b, c, 16, 49)


def frequencies(a, mask):
    b, c, _, t = a.shape
    avg = a[:, :, 0, :] * 0.25
    power = torch.einsum("kf,bcft->bkct", mask / mask.sum(1, keepdim=True), a.square())
    rms = (power + 1.0e-5).sqrt()
    return torch.cat([avg[:, None], rms], 1).permute(0, 3, 1, 2)


def std_channels(x):
    return F.layer_norm(x.float(), (x.shape[-1],))


def covariance_pool(m, z):
    # Diagonal of the square of the covariance, calculated through the 49-by-49 token Gram matrix.
    with torch.autocast("cuda", enabled=False):
        v, mu = torch.var_mean(z.float(), dim=1, correction=0)
        x = (z.float() - mu[:, None, :]) * torch.rsqrt(0.18 + v).unsqueeze(1)
        g = (x @ x.transpose(1, 2)) / x.shape[2]
        energy = (x * (g @ x)).mean(1)
        power = std_channels(torch.log1p(energy.clamp_min(0.0)))
        return m.norm(mu + 0.42 * torch.sqrt(v + 0.0001) + 0.26 * power)


def head_domain(mod, args):
    # RMS normalization with smooth saturation, no fitted statistics and no new parameters.
    z = args[0].float()
    scaled = z * torch.rsqrt(0.34 + 0.75 * z.square().mean(-1, keepdim=True))
    return (1.62 * torch.tanh(scaled / 1.62),)


def temperature(mod, args, out):
    return 2.35 * out


def mix(x, gain):
    v = x.float()
    var, mu = torch.var_mean(v, 1, correction=0, keepdim=True)
    s = (var + 1.0e-4).sqrt().detach()
    mu = mu.detach()
    idx = torch.randperm(len(v), device=x.device)
    q = torch.rand(len(v), 1, 1, device=x.device) * gain
    return (v + q * ((v - mu) * (s[idx] / s - 1) + mu[idx] - mu)).to(x.dtype)


def local_detail(a):
    # Match local dynamic range before per-stage projection. Filtering is shared by all aligned variants.
    v = a.float()
    detail = v - F.avg_pool2d(v, 3, 1, 1, count_include_pad=False)
    rms = detail.square().mean((2, 3), keepdim=True)
    return 0.70 * v + 0.77 * detail * torch.rsqrt(rms + 0.065)


def fuse(self, x):
    x, h, w = self.patch_embed(x)
    x = self.pos_drop(x)
    if self.training:
        x = mix(x, self.style)
    fs = []
    for i, layer in enumerate(self.layers):
        x, h, w = layer(x, h, w)
        if i < 3 and hasattr(self, "align"):
            v = std_channels(x)
            a = v.transpose(1, 2).reshape(len(v), -1, h, w)
            a = local_detail(a) * self.stage_weights[i].pow(self.power)
            if i:
                a = F.interpolate(
                    a, size=fs[0].shape[-2:], mode="bilinear", align_corners=True
                )
            fs.append(self.align[i](a))
    deep = std_channels(x)
    if fs:
        z = (
            self.cd_fa(fs[2], fs[0], fs[1])
            if hasattr(self, "cd_fa")
            else self.linear_ce(torch.cat(fs, 1))
        )
        with torch.autocast("cuda", enabled=False):
            v = z.float()
            spectral = frequencies(coefficients(v, self.freq_kernel), self.freq_mask)
            area = F.avg_pool2d(F.pixel_unshuffle(v, 2), 2).flatten(2).transpose(1, 2)
            short = 0.37 * std_channels(area) + 0.59 * std_channels(spectral).flatten(2)
            assert short.shape == deep.shape
            # Keep the deep stage gain observable across CBR normalizations.
            deep = deep + short * self.stage_weights[2].pow(self.power)
    if self.variant == "mini":
        var, mu = torch.var_mean(deep, 1, correction=0)
        return self.norm(mu + 0.43 * torch.sqrt(var + 1.0e-4))
    return covariance_pool(self, deep)


@torch.no_grad()
def initialize_ce(m):
    z = m.cd_fa
    # Structured initialization within each existing 9x9 projection, without changing the softmax order.
    z.scale = 1.0
    t = torch.arange(3, device=z.attn_fg.weight.device, dtype=torch.float32) - 1.0
    y, x = torch.meshgrid(t, t, indexing="ij")
    x = x.flatten()
    y = y.flatten()
    dist = (x[:, None] - x[None, :]).square() + (y[:, None] - y[None, :]).square()
    for lev, p in enumerate([z.attn_fg, z.attn_bg]):
        b = p.bias.view(z.num_heads, 9, 9)
        w = p.weight.view(z.num_heads, 9, 9, -1)
        for j in range(z.num_heads):
            angle = math.pi * (j + 0.5 * lev) / z.num_heads
            u = x * math.cos(angle) + y * math.sin(angle)
            delta = u[:, None] - u[None, :]
            prior = -0.42 * dist + 1.65 * torch.eye(9, device=z.attn_fg.weight.device)
            b[j].copy_(prior - prior.mean(1, keepdim=True))
            # Translation-consistent and center-versus-neighbour components at initialization.
            base = w[j].clone()
            key = F.normalize(base[0].mean(0), dim=0)
            peak = F.normalize(base[1].mean(0), dim=0)
            ring = torch.eye(9, device=z.attn_fg.weight.device) - 1 / 9.0
            w[j].copy_(
                0.58 * base
                + 0.98 * delta[:, :, None] * key
                + 1.2 * ring[:, :, None] * peak
            )
    for h in (z.input_cbr[0], z.output_cbr[0]):
        w = h.conv[0].weight
        old = w.flatten(1).norm(dim=1)
        w.sub_(0.69 * w.mean((2, 3), keepdim=True))
        w.mul_((old / w.flatten(1).norm(dim=1))[:, None, None, None])
        h.conv[1].momentum = 0.035
    for a in z.modules():
        if isinstance(a, nn.BatchNorm2d):
            a.momentum = 0.035


@torch.no_grad()
def configure(m):
    c = m.embed_dim
    if m.ablation == "cmif":
        del m.cd_fa
    else:
        m.align = nn.ModuleList(
            nn.Conv2d(i * c, 2 * c, 1, bias=False) for i in (2, 4, 8)
        )
        if m.ablation == "mdwa":
            m.register_buffer("stage_weights", torch.ones(3))
        else:
            m.stage_weights = nn.Parameter(torch.ones(3))
        if m.ablation == "ce":
            del m.cd_fa
            m.linear_ce = nn.Conv2d(6 * c, 2 * c, 1)
        kernel, mask = dct4()
        m.register_buffer("freq_kernel", kernel.float(), persistent=False)
        m.register_buffer("freq_mask", mask.float(), persistent=False)
    if m.ablation == "kan":

        def mlp(d, o):
            return nn.Sequential(nn.Linear(d, 16), nn.GELU(), nn.Linear(16, o))

        for layer in m.layers:
            for block in layer.blocks:
                block.kan = mlp(block.dim, block.dim)
        m.head = mlp(8 * c, m.num_classes)
    m.style = 0.18 if m.variant == "mini" else 0.175
    m.power = 1
    reset(m)
    if not isinstance(m.head, nn.Identity):
        if hasattr(m.head, "layers"):
            layer = m.head.layers[1]
        else:
            layer = m.head[-1]
        layer.register_forward_pre_hook(head_domain)
        m.head.register_forward_hook(temperature)


@torch.no_grad()
def reset(m):
    for a in m.modules():
        if isinstance(a, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(
                a.weight,
                mode="fan_in",
                nonlinearity="relu"
                if isinstance(a, nn.Conv2d) and a.kernel_size == (3, 3)
                else "linear",
            )
            if a.bias is not None:
                nn.init.zeros_(a.bias)
    w = m.patch_embed.proj.weight
    original = w.flatten(1).norm(dim=1)
    w.sub_(w.mean((2, 3), keepdim=True) * (0.76 if m.variant == "mini" else 0.77))
    w.mul_((original / w.flatten(1).norm(dim=1))[:, None, None, None])
    m.norm.weight.fill_(0.68)
    for j, l in enumerate(m.layers):
        for b in l.blocks:
            b.attn.proj.weight.mul_(0.275)
            b.norm2.weight.fill_(0.69)
    for a in m.modules():
        if type(a).__name__ == "KANLinear":
            nn.init.kaiming_normal_(a.base_weight, nonlinearity="linear")
            a.spline_scaler.fill_(0.37)
    if hasattr(m, "cd_fa"):
        initialize_ce(m)
    if hasattr(m.head, "layers"):
        m.head.layers[1].spline_scaler.fill_(1.15 if m.variant == "mini" else 1.18)


def enable_fused_cubic(model):
    """Opt in only on CUDA with the original uniform cubic grid."""
    from src.efficient_kan.cubic import Cubic as _Cubic  # noqa: F401

    modules = [m for m in model.modules() if type(m).__name__ == "KANLinear"]
    for layer in modules:
        if layer.grid_size != 5 or layer.spline_order != 3:
            raise ValueError("The CUDA kernel requires order 3 and grid size 5.")
        grid = layer.grid.detach().cpu()
        torch.testing.assert_close(
            grid, (torch.arange(-3, 9) * 0.4 - 1).expand_as(grid)
        )
    for layer in modules:
        layer.fused_cubic = True
    return model
