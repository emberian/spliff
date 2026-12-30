"""Optional exact host contractions. Build with make or set MXU_CPU to a shared library."""
import ctypes as ct
import os
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np


class Kernels:
    def __init__(self, path):
        self.lib = ct.CDLL(path)
        if not hasattr(self.lib, "pm60_mul"):
            raise RuntimeError("Rebuild the CPU kernels with make -B")
        word = np.ctypeslib.ndpointer(dtype=np.uint64, flags=("C_CONTIGUOUS", "ALIGNED"))
        signed = np.ctypeslib.ndpointer(dtype=np.int64, flags=("C_CONTIGUOUS", "ALIGNED"))
        edge = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
        raw = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        n = ct.c_int
        for name, args in {
            "eq": [n, word, word],
            "dot": [n, word, word, word],
            "mle_eval": [n, word, word, word],
            "idot": [n, n, n, signed, word, word],
            "pull": [n, edge, word],
            "io": [n, n, raw, word, word, word, word],
            "pm60_mul": [n, n, n, word, word, word],
            "pm60_fold": [n, n, signed, word, word],
            "pm60_mix": [n, n, word, word, word],
            "image": [n, word, signed, word],
            "shake": [n, ct.c_char_p, n, raw],
            "projection": [n, raw, word, word, word, word],
            "geometric": [n, n, signed, word, word],
        }.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = n if name == "shake" else None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.tables = {}
        try:
            size = ct.c_uint32.in_dll(self.lib, "mxu_tables")
        except ValueError:
            return  # bare kernel build
        self.start = ct.addressof(size)
        tables = json.loads(ct.string_at(self.start+4, size.value))
        # An older installed setup must never override changed circuit definitions.
        if tables["source"] == hashlib.sha256(Path(__file__).with_name("tpu_mxu_prover.py").read_bytes()).hexdigest():
            self.tables = tables

    def array(self, name):
        offset, dtype, shape = self.tables[name]
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        buf = (ct.c_uint8 * size).from_address(self.start + offset)
        return np.frombuffer(memoryview(buf).toreadonly(), dtype=dtype).reshape(shape)

    def xof(self, label, n):
        buf = np.empty(n, np.uint8)
        if self.lib.shake(len(label), label, n, buf) != 1:
            raise RuntimeError("SHAKE-256 failed")
        return buf

    def scalar(self, name, *args):
        out = np.empty(3, np.uint64)
        getattr(self.lib, name)(*args, out)
        return tuple(map(int, out))

    def eq(self, point):
        out = np.empty((1 << len(point), 3), np.uint64)
        self.lib.eq(len(point), np.asarray(point, np.uint64).reshape(-1, 3), out)
        return out

    def project(self, stream, point, weights):
        blocks = 1 << (len(point) - 6)
        planes = stream.result()
        assert planes.size == blocks * 4096 and weights.shape == (256, 3)
        return self.scalar("projection", blocks, planes, self.eq(point[:6]), self.eq(point[6:]), weights)


_path = os.environ.get("MXU_CPU", os.path.expanduser("~/.cache/spliff/mxu_pm60.so"))
cpu = Kernels(_path) if _path and os.path.isfile(_path) else None
