"""Check the complete forward graph against the Rust file sizes without data.

    python -B tests/test_qwen4_layout.py BINARY

PyTorch's meta device stores only shapes and dtypes. No model values,
inference, routing decisions, or benchmark measurements are produced.
"""

from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from qwen4_checkpoint import PLE, SHARD
from qwen4_forward import Checkpoint, forward, ngram_ids


class Shapes(Checkpoint):
    def __init__(self, binary):
        table = subprocess.check_output([binary, "qwen4-layout"], text=True)
        self.files = {name: int(n) for n, name in (line.split() for line in table.splitlines())}
        self.used = set()
        self.check_products = False
        self.products = 0

    def get(self, name):
        assert torch.empty(0).is_meta
        n = self.files[name]
        self.used.add(name)
        scale = name + ".scale"
        if scale in self.files:
            self.used.add(scale)
            rows = self.files[scale] // 4
            assert n % rows == 0
            shape = (rows, n // rows)
            if ".mlp.experts." in name:
                shape = (256, rows // 256, n // rows)
            return torch.empty(shape, dtype=torch.int8), torch.empty(shape[:-1])
        if name.startswith(PLE):
            return torch.empty(n // 8, dtype=torch.int64), None
        if "conv1d" in name:
            return torch.empty(n // 16, 1, 4), None
        return torch.empty(n // 4), None

    def ngrams(self, ids):
        positions = ngram_ids(ids, self.param(PLE + "layer_multipliers"),
                              self.param(PLE + "ngram_heads_vocab_sizes"),
                              self.param(PLE + "ngram_heads_offsets"))
        assert positions.shape == (len(ids), 16)
        rows = 0
        for i in range(128):
            q, scale = self.get(SHARD + f"{i}.weight")
            assert q.shape == (len(scale), 64)
            rows += len(q)
        assert rows == 160003584
        return torch.empty(len(ids), positions.shape[1] * 128)

    def grouped_mm(self, x, w, offsets, tokens):
        assert offsets.shape == (257,) and w.shape[0] == 256
        assert x.shape[1] == w.shape[-1] * 2 and x.is_meta and w.is_meta
        assert len(x) == tokens * (256 if self.gated else 8)
        self.products += 1
        return torch.empty(len(x), w.shape[1], dtype=torch.int32)


def main(binary):
    with torch.device("meta"):
        for gated in (False, True):
            shapes = Shapes(binary)
            shapes.gated = gated
            out = forward(shapes, torch.empty(64, dtype=torch.long), gated=gated)
            assert out.is_meta and out.shape == (64, 248320)
            assert shapes.products == 80
            assert shapes.used == set(shapes.files)
    print("PASS both 40-layer graph layouts on the meta device")


if __name__ == "__main__":
    main(sys.argv[1])
