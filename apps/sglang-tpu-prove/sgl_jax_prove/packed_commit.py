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
        digits = bits.dtype == np.int16
        width = 256 if digits else 8
        if (bits.dtype not in (np.uint32, np.int16) or bits.ndim != 3 or bits.shape[1:] != (self.rings, width)
                or not 1 <= len(bits) <= 128):
            raise ValueError("packed column geometry")
        columns, tiles = len(bits), self.rings // 64
        partial = cp.empty((columns, tiles, 7, 256), dtype=cp.uint64)
        out = cp.empty((columns, 7, 256), dtype=cp.uint64)
        packed = cp.ascontiguousarray(cp.asarray(bits))
        self.partial((columns, tiles), (128,), (packed, self.key, self.twiddles, np.int32(digits), partial))
        self.combine((7, columns), (256,), (partial, np.int32(tiles), out))
        return cp.asnumpy(out)


class PackedBitness:
    """One pass of a masked bitness sumcheck. Each input is at most 8 MiB."""

    def __init__(self, s, lo, hi, table):
        if s not in (0, 4, 6, 8, 10, 12, 14, 16) or len(table) != (0 if s == 0 else 4 << s):
            raise ValueError("invalid bitness pass")
        if any(len(v) == 0 or len(v) & (len(v) - 1) for v in (lo, hi)):
            raise ValueError("invalid equality factors")
        self.s = s
        self.capacity = len(lo) * len(hi)
        self.split = np.int32(len(lo).bit_length() - 1)
        self.lo, self.hi = cp.asarray(lo), cp.asarray(hi)
        self.table = cp.asarray(table)
        self.offset = 0
        if not s:
            self.hist = cp.zeros((65536, 3, 2), cp.uint64)
        self.mod = cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text())

    def __call__(self, offset, count, packed):
        width = 2 if not self.s else 1 << (self.s - 3)
        n = len(packed) // width
        if (offset != self.offset or not 0 < len(packed) <= 8 << 20 or len(packed) % 8192
                or offset // width + n > self.capacity):
            raise ValueError("invalid packed bitness range")
        self.offset += len(packed)
        args = (cp.asarray(packed), self.lo, self.hi, self.split)
        start = np.uint64(offset // width)
        kernel = self.mod.get_function
        if self.s == 0:
            if count not in (0, 65536):
                raise ValueError("invalid histogram length")
            kernel("histogram16")((n // 256,), (256,), (*args, start, np.int32(n), self.hist))
            if not count:
                return b""
            out = cp.empty((count, 3), cp.uint64)
            kernel("histogram_end")((count * 3 // 256,), (256,), (self.hist, out))
        elif self.s == 16:
            if count != 2 * n:
                raise ValueError("invalid tail length")
            out = cp.empty((count, 3), cp.uint64)
            kernel("bitness_tail")((n,), (256,), (*args, self.table, start, out))
        else:
            if count != 16:
                raise ValueError("invalid cross table length")
            blocks = min(1024, (n + 63) // 64)
            partial = cp.empty((blocks, 16, 3), cp.uint64)
            out = cp.empty((16, 3), cp.uint64)
            kernel("cross4")((blocks,), (256,), (*args, self.table, np.int32(width),
                                                  start, np.int32(n // 4), partial))
            kernel("combine_cross")((1,), (16,), (partial, np.int32(blocks), out))
        return cp.asnumpy(out).tobytes()


class ColumnFold:
    def __init__(self, rings, twiddles):
        if not 0 < rings <= 65536 or twiddles.shape != (256,):
            raise ValueError("invalid fold geometry")
        self.twiddles = cp.asarray(twiddles)
        self.out = cp.zeros((rings, 256), dtype=cp.uint64)
        self.fold = cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text()).get_function("fold_columns")

    def update(self, packed, challenges):
        columns, rings, _ = packed.shape
        if not (1 <= columns <= 256 and columns * rings <= 32 * 65536 and rings == len(self.out) and challenges.shape == (columns, 256)):
            raise ValueError("invalid fold batch")
        self.fold((rings,), (128,), (cp.asarray(packed), cp.asarray(challenges),
                                      self.twiddles, np.int32(columns), self.out))
        cp.cuda.get_current_stream().synchronize()

    def finish(self):
        return cp.asnumpy(self.out).tobytes()
