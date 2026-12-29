"""W4A8 grouped expert products. Each expert owns a contiguous interval of rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_mm(x, w, offsets, out, N: tl.constexpr, K: tl.constexpr,
                M_TILE: tl.constexpr, N_TILE: tl.constexpr, K_TILE: tl.constexpr):
    expert = tl.program_id(1)
    start = tl.load(offsets + expert) + tl.program_id(2) * M_TILE
    stop = tl.load(offsets + expert + 1)
    if start >= stop:
        return
    rows = start + tl.arange(0, M_TILE)
    cols = tl.program_id(0) * N_TILE + tl.arange(0, N_TILE)
    acc = tl.full((M_TILE, N_TILE), 0, dtype=tl.int32)
    for i in range(0, K, K_TILE):
        k = i + tl.arange(0, K_TILE)
        a = tl.load(x + rows[:, None] * K + k[None, :], rows[:, None] < stop, other=0)
        p = tl.load(w + (expert * N + cols[:, None]) * (K // 2) + (k[None, :] // 2))
        # Left-align the selected nibble, then sign-extend.
        b = ((p.to(tl.int32) << (4 - 4 * (k[None, :] % 2))).to(tl.int8) >> 4).to(tl.int8)
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
    tl.store(out + rows[:, None] * N + cols[None, :], acc, mask=rows[:, None] < stop)


def grouped_mm(x, w, offsets, tokens):
    experts, n, half_k = w.shape
    if (experts != 256 or n % 64 or half_k % 32 or x.shape[1] != half_k * 2
            or x.dtype != torch.int8 or w.dtype != torch.int8 or not w.is_contiguous()
            or offsets.shape != (experts + 1,) or not offsets.is_contiguous()):
        raise ValueError("invalid grouped product")
    out = torch.empty((x.shape[0], n), dtype=torch.int32, device=x.device)
    # Each token visits an expert at most once. Empty tiles exit before any dot.
    grid = (n // 64, experts, triton.cdiv(tokens, 16))
    _grouped_mm[grid](x.contiguous(), w, offsets, out, n, half_k * 2, 16, 64, 64)
    return out
