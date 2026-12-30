"""CUDA bit commitments for the large, dense Qwen4 weight columns."""

from pathlib import Path

import cupy as cp
import numpy as np


class PackedCommit:
    def __init__(self, key, twiddles):
        if key.dtype != np.uint64 or key.ndim != 3 or key.shape[1:] != (7, 256):
            raise ValueError("expected rank-seven NTT key")
        if twiddles.dtype != np.uint64 or twiddles.shape != (256,):
            raise ValueError("expected 256 twiddles")
        self.rings = len(key)
        if not 0 < self.rings <= 65536 or self.rings % 64:
            raise ValueError("expected whole tiles of 64 rings")
        self.key = cp.asarray(key)
        self.twiddles = cp.asarray(twiddles)
        mod = cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text())
        self.partial = mod.get_function("partial_commit")
        self.combine = mod.get_function("combine_commit")

    def __call__(self, bits):
        if (bits.dtype != np.uint32 or bits.ndim != 3 or bits.shape[1:] != (self.rings, 8)
                or not 1 <= len(bits) <= 128):
            raise ValueError("packed column geometry")
        columns, tiles = len(bits), self.rings // 64
        partial = cp.empty((columns, tiles, 7, 256), dtype=cp.uint64)
        out = cp.empty((columns, 7, 256), dtype=cp.uint64)
        packed = cp.ascontiguousarray(cp.asarray(bits))
        self.partial((columns, tiles), (128,), (packed, self.key, self.twiddles, partial))
        self.combine((7, columns), (256,), (partial, np.int32(tiles), out))
        return cp.asnumpy(out)
