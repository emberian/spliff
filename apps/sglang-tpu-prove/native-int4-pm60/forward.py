"""Stream the pinned CPU forward pass to q4-native over stdout.

The Rust reader independently checks selected products, choices and the
verification key. This producer executes the checkpoint's FP32 operators.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import qwen4_checkpoint as ck
import qwen4_forward as graph
from qwen4_cpu import request, winners
from qwen4_trace import Trace

DTYPES = dict(BF16=torch.bfloat16, F16=torch.float16, F32=torch.float32,
              I32=torch.int32, I64=torch.int64)


def metadata(root, name):
    b = (root / name).read_bytes()
    if hashlib.sha256(b).hexdigest() != ck.DIGESTS[name]:
        raise ValueError("checkpoint metadata disagrees with pinned source")
    return json.loads(b)


class Shards(graph.Checkpoint):
    """Load selected expert intervals and n-gram rows without a disk cache."""

    def __init__(self, root):
        self.cpu = True
        self.check_products = False
        self.active = None
        self.info = {}
        files = ck.inventory(metadata(root, ck.CONFIG), metadata(root, ck.INDEX))
        for shard, names in files.items():
            path = root / shard
            with path.open("rb") as f:
                n, = struct.unpack("<Q", f.read(8))
                if n > 16 << 20:
                    raise ValueError("oversized header")
                header = json.loads(f.read(n))
            for key in names:
                item = header[key]
                start, stop = item["data_offsets"]
                shape = item["shape"]
                dtype = DTYPES[item["dtype"]]
                if not (0 <= start < stop <= path.stat().st_size - 8 - n
                        and stop - start == math.prod(shape) * dtype.itemsize):
                    raise ValueError("tensor bounds")
                self.info[key.removeprefix(ck.BASE)] = (path, 8 + n + start, shape, dtype)

    def read(self, name, first=0, count=None):
        path, base, shape, dtype = self.info[name]
        stride = dtype.itemsize * math.prod(shape[1:])
        count = shape[0] - first if count is None else count
        if not 0 <= first < first + count <= shape[0]:
            raise ValueError("row interval")
        data = bytearray(count * stride)
        with path.open("rb") as f:
            f.seek(base + first * stride)
            if f.readinto(data) != len(data):
                raise ValueError("short tensor")
        return torch.frombuffer(data, dtype=dtype).view(count, *shape[1:])

    def param(self, name):
        x = self.read(name)
        return x.float() if x.is_floating_point() else x.long()

    def project(self, x, name):
        y = super().project(x, name)
        if name.endswith(".mlp.gate"):
            ids = y.softmax(-1).argsort(dim=-1, descending=True, stable=True)[:, :8]
            self.active = ids.unique().tolist()
        return y

    def get(self, name):
        shape = self.info[name][2]
        if ".mlp.experts." in name:
            if self.active is None or shape[0] != 256:
                raise ValueError("missing routing decision")
            q = torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.int8)
            s = torch.empty(shape[:-1])
            for e in self.active:
                block, scale = ck.quantize(self.read(name, e, 1)[0].float(), 4)
                q[e].copy_(block)
                s[e].copy_(scale.squeeze(-1))
            return q, s
        # Bound raw storage for the vocabulary projection.
        q = torch.empty(shape, dtype=torch.int8)
        s = torch.empty(shape[:-1])
        for i in range(0, shape[0], 8192):
            rows = self.read(name, i, min(8192, shape[0] - i)).float()
            block, scale = ck.quantize(rows, 8)
            q[i:i + len(rows)].copy_(block)
            s[i:i + len(rows)].copy_(scale.squeeze(-1))
        return q, s

    def grouped_mm(self, x, packed, offsets, tokens):
        live = (offsets[1:] != offsets[:-1]).nonzero().view(-1).tolist()
        if live != self.active:
            raise ValueError("schedule changed during expert gather")
        return graph.grouped_cpu(x, packed, offsets, tokens)

    def embed(self, ids):
        raw = torch.cat([self.read("embed_tokens.weight", i, 1) for i in ids.tolist()])
        q, s = ck.quantize(raw.float(), 8)
        return q.float() * s

    def ngrams(self, ids):
        keys = graph.ngram_ids(ids, self.param(ck.PLE + "layer_multipliers"),
                               self.param(ck.PLE + "ngram_heads_vocab_sizes"),
                               self.param(ck.PLE + "ngram_heads_offsets"))
        rows = []
        for i in keys.flatten().tolist():
            shard, row = divmod(i, 1_250_028)
            rows.append(self.read(f"{ck.SHARD}{shard}.weight", row, 1))
        q, s = ck.quantize(torch.cat(rows).float(), 4)
        return (graph.unpack(q).float() * s).view(len(ids), 2048)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("packet", type=Path)
    a = parser.parse_args()
    if sys.platform != "linux":
        raise RuntimeError("CPU forward pass requires Linux")
    ids = request(a.packet.read_bytes())
    model = (Shards(a.weights) if (a.weights / ck.INDEX).is_file()
             else graph.Checkpoint(a.weights, cpu=True))
    model.trace = Trace(sys.stdout.buffer)
    winners(graph.forward(model, ids), ids)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
