"""Small CPU tests for sharded gathers, requiring the forward dependencies."""
import tempfile
from pathlib import Path
import unittest

import torch
from forward import Shards, ck


class SelectedTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.model = Shards.__new__(Shards)
        self.model.info = {}

    def tensor(self, name, rows):
        path = self.root / name
        path.write_bytes(b"data" + rows.contiguous().view(torch.uint8).numpy().tobytes())
        self.model.info[name] = (path, 4, list(rows.shape), rows.dtype)

    def test_expert_rows(self):
        name = "layers.31.mlp.experts.down_proj"
        raw = (torch.arange(256 * 3 * 8) % 37 - 19).view(256, 3, 8).bfloat16()
        self.tensor(name, raw)
        self.model.active = [0, 9, 255]
        q, scale = self.model.get(name)
        for i in self.model.active:
            ref, s = ck.quantize(raw[i].float(), 4)
            self.assertTrue(torch.equal(q[i], ref))
            self.assertTrue(torch.equal(scale[i], s.squeeze(-1)))
        with self.assertRaises(ValueError):
            self.model.read(name, 256, 1)

    def test_embedding_and_head(self):
        raw = torch.arange(48).view(6, 8).float()
        self.tensor("embed_tokens.weight", raw)
        self.tensor("lm_head.weight", raw)
        q, s = self.model.get("lm_head.weight")
        ids = torch.tensor([0, 5, 5])
        self.assertTrue(torch.equal(self.model.embed(ids), q[ids].float() * s[ids, None]))


if __name__ == "__main__":
    unittest.main()
