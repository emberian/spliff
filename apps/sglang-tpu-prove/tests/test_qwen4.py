"""Weight-free checks for Qwen4 range planning, arithmetic and routing."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import qwen4_checkpoint as ckpt
import qwen4_forward as fw


class Checkpoint(unittest.TestCase):
    def test_no_weight_access_on_mac(self):
        with patch.object(sys, "platform", "darwin"), patch("urllib.request.urlopen") as read:
            with self.assertRaises(RuntimeError):
                ckpt.read_range("shard", 0, 8)
            with self.assertRaises(ValueError):
                ckpt.metadata("shard")
            read.assert_not_called()

    def test_disjoint_ranges(self):
        def span(a, b):
            return dict(shape=[(b - a) // 4, 2], dtype="BF16", data_offsets=[a, b])
        header = dict(one=span(0, 4), two=span(4, 20), excluded=span(20, 40), three=span(40, 44))
        with patch.object(ckpt, "WINDOW", 10):
            self.assertEqual(list(ckpt.plan(header, ["three", "one", "two"])), [
                [(0, 4, "one"), (4, 8, "two")], [(8, 16, "two")], [(16, 20, "two")],
                [(40, 44, "three")]])
        header["one"]["data_offsets"] = [0, 5]
        with self.assertRaises(ValueError):
            list(ckpt.plan(header, ["one"]))

    def test_signed_nibbles(self):
        data = torch.arange(-128, 128).to(torch.int8)
        raw = fw.unpack(data[:, None]).long()
        self.assertTrue(torch.equal((raw[:, 0] & 15) + (raw[:, 1] << 4), data.long()))
        self.assertEqual((raw.min().item(), raw.max().item()), (-8, 7))
        for bits in (4, 8):
            width = (1 << (bits - 1)) - 1
            row = torch.arange(-width, width + 2, dtype=torch.float32).clamp_max(width)
            a = torch.stack((row, row * 2, row * 0))
            q, scale = ckpt.quantize(a, bits)
            res = fw.unpack(q) if bits == 4 else q
            self.assertTrue(torch.equal(res * scale, a))

    def test_ngram_boundary(self):
        eos = 248044
        ids = torch.tensor([17, 21, eos, 7, 9, 30])
        sizes, offsets = torch.arange(31, 47), torch.arange(16) * 50
        actual = fw.ngram_ids(ids, torch.tensor([3, 7, 11]), sizes, offsets)
        prev, older = eos, eos
        for i, token in enumerate(ids.tolist()):
            pair = (token * 3) ^ (prev * 7)
            triple = pair ^ (older * 11)
            for j in range(16):
                self.assertEqual(actual[i, j], (pair if j < 8 else triple) % sizes[j] + offsets[j])
            prev, older = (eos, eos) if token == eos else (token, prev)


class Graph(unittest.TestCase):
    def test_every_attention_prefix(self):
        for t in range(1, 65):
            scores = torch.arange(t * (t // 4)).view(t, t // 4).float()
            self.assertTrue(torch.equal(fw.select_groups(scores, t, 2048),
                                        torch.ones(t, t, dtype=torch.bool).tril()))
        scores = torch.arange(18).view(9, 2).float()
        selected = fw.select_groups(scores, 9, 4)
        self.assertEqual(selected[-1].tolist(), [False] * 4 + [True] * 5)

    def test_causality(self):
        x = torch.arange(64 * 4).view(64, 4).float() / 100
        conv = torch.eye(4).view(4, 1, 4)
        for dilation in (1, 3):
            y = fw.causal_conv(x, conv, dilation)
            for i in range(4):
                delay = (3 - i) * dilation
                self.assertTrue(torch.allclose(y[delay:, i], fw.F.silu(x[:64-delay, i])))
        q = x.reshape(64, 1, 4)
        k = q.flip(-1)
        v = q.repeat(1, 2, 1)
        rates = x[:, :2].sigmoid()
        out = fw.delta_rule(q, k, v, rates, 1 - rates)
        prefix = [z[:48] for z in (q, k, v, rates, 1 - rates)]
        self.assertTrue(torch.equal(out[:48], fw.delta_rule(*prefix)))
        self.assertTrue(torch.isfinite(out).all())

    def test_selector_layout(self):
        tokens = torch.arange(64)
        ids = (tokens[:, None] * 7 + torch.arange(8)) % 256
        for gated in (True, False):
            expert, order, enabled, offsets, selected = fw.routes(ids, gated)
            self.assertEqual(len(expert), 64 * (256 if gated else 8))
            self.assertEqual(enabled.sum(), 64 * 8)
            self.assertTrue(torch.equal(expert[selected], ids))
            self.assertTrue(torch.equal(order[selected], tokens[:, None].expand_as(ids)))
            self.assertTrue(enabled[selected].all())
            self.assertTrue(torch.equal(offsets.diff(), expert.bincount(minlength=256)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
