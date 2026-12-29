"""Compile constant circuit transposes and SHAKE keys into the CPU library.

Only the fixed workload parameters are inputs. No public batches, proofs,
transcript challenges or witness data are read during compilation.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

import tpu_mxu_prover as mx


def prepare(path):
    tables = {"source": hashlib.sha256(Path(mx.__file__).read_bytes()).hexdigest()}
    with path.open("wb") as out:
        out.seek(65536)

        def store(name, values):
            a = np.ascontiguousarray(values)
            out.seek((-out.tell()) % 64, 1)
            tables[name] = (out.tell(), a.dtype.str, a.shape)
            out.write(a)

        for work, (name, _) in mx.WORKLOADS.items():
            for k in (256, 1024):
                cfg = mx.Cfg(work, "spliff", k)
                if name not in tables:
                    t = cfg.tape
                    t.compile_pullback()
                    mx.io_weights(cfg, mx.f_const(mx.ZERO, (len(t.ties)*t.width,)),
                                  mx.f_const(mx.ZERO, (len(t.pub)*t.width,)))
                    tables[name] = (t.width, len(t.ops))
                    store(name + "/edges", t.edges)
                    for i, (wires, io) in enumerate(zip(t.wires, t.io, strict=True)):
                        store(f"{name}/wire{i}", wires)
                        store(f"{name}/io{i}", io)
                tag = f"{cfg.h}/{cfg.h1}/{cfg.heights}"
                if "block/" + tag not in tables:
                    keys = mx.Keys(cfg)
                    for label, a in zip(("block", "record", "projection", "tail0", "tail1", "tail2"),
                                        (keys.a0, keys.a1, keys.a1y, *keys.tail), strict=True):
                        store(label + "/" + tag, a)
        header = json.dumps(tables).encode()
        assert len(header) + 4 <= 65536
        out.seek(0)
        out.write(struct.pack("<I", len(header)) + header)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
