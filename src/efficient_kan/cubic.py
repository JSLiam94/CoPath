"""Uniform cubic grid only. Fused value and derivative, unchanged learned coefficients."""

import torch, triton, triton.language as tl


@triton.jit
def _basis(X, Y, D, N, BACK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, mask=i < N, other=0.0).to(tl.float32)
    j = tl.arange(0, 8)
    t = x[:, None] * 2.5 + 3.5 - j[None, :].to(tl.float32)
    a = tl.abs(t)
    b = tl.maximum(2.0 - a, 0.0)
    off = i[:, None] * 8 + j[None, :]
    if BACK:
        dy = tl.load(D + off, mask=i[:, None] < N, other=0.0).to(tl.float32)
        deriv = tl.where(a < 1.0, a * (1.5 * a - 2.0), -0.5 * b * b) * tl.where(
            t < 0.0, -2.5, 2.5
        )
        tl.store(Y + i, tl.sum(dy * deriv, 1), mask=i < N)
    else:
        v = tl.where(a < 1.0, (4.0 + a * a * (3.0 * a - 6.0)) / 6.0, b * b * b / 6.0)
        tl.store(Y + off, v, mask=i[:, None] < N)


class Cubic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        ctx.save_for_backward(x)
        y = x.new_empty((*x.shape, 8))
        _basis[(triton.cdiv(x.numel(), 256),)](x, y, y, x.numel(), False, 256)
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        _basis[(triton.cdiv(x.numel(), 256),)](
            x, dx, dy.contiguous(), x.numel(), True, 256
        )
        return dx
