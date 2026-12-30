"""Private projection trace and reproducible post-commitment challenges."""

import hashlib
import struct

import numpy as np
import torch


class Trace:
    """Record the active execution, then compare the selected gated rows in order."""

    def __init__(self, file=None):
        self.file = file
        self.state = hashlib.sha256()
        self.put(b"Q4ROWS01")

    def put(self, data):
        self.state.update(data)
        if self.file is not None:
            self.file.write(data)

    def record(self, name, *values):
        label = name.encode("ascii")
        self.put(struct.pack("<HH", len(label), len(values)) + label)
        for v in values:
            a = v.detach().contiguous().cpu().numpy()
            if a.dtype not in (np.int8, np.uint8, np.int32, np.float32):
                raise ValueError("unexpected trace dtype")
            self.put(a.dtype.str.encode("ascii") + struct.pack("<B", a.ndim))
            self.put(struct.pack(f"<{a.ndim}I", *a.shape))
            self.put(memoryview(a).cast("B"))

    def projection(self, name, q, scale, product):
        # Expert rows occur once in (token, rank) order. The selector is
        # one here. Every omitted (expert, token) row reconstructs to zero.
        self.record(name, q.to(torch.uint8) + 128, scale, product)


def seed(model, request, trace):
    state = hashlib.sha256(b"qwen4/text/private Freivalds/v1")
    for data in (model, request, trace):
        state.update(struct.pack("<Q", len(data)))
        state.update(data)
    return state.digest()


def challenges(key, name, start, shape, device):
    if key is None:
        return torch.randint(-128, 128, shape, dtype=torch.int8, device=device)
    label = name.encode("ascii")
    stream = hashlib.shake_256(key + struct.pack("<II", start, len(label)) + label)
    data = bytearray(stream.digest(int(np.prod(shape))))
    return torch.frombuffer(data, dtype=torch.int8).reshape(shape).to(device)
