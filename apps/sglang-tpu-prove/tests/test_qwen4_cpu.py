"""Small independent checks of the Linux CPU replay. No shard access."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "bench"))
import qwen4_checkpoint as ck
import qwen4_cpu as cpu
import qwen4_forward as fw


class CpuReplay(unittest.TestCase):
    def test_packed_shard(self):
        name = "layers.0.mlp.experts.gate_up_proj"
        key = ck.BASE + name
        header = json.dumps({key: dict(shape=[2, 2, 4], dtype="F32", data_offsets=[0, 64])}).encode()
        values = [-7, 0, 7, -1, 1, 2, 3, 7, -7, 0, 1, 2, 0, 0, 0, 0]
        data = struct.pack("<Q", len(header)) + header + struct.pack("<16f", *values)
        with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(2) as pool:
            with patch.object(ck, "text_range", lambda _, a, b: bytearray(data[a:b])), \
                    patch.object(ck, "WINDOW", 32):
                size, manifest = ck.fetch_shard(Path(d), "fixture", [key], pool, cpu=True)
            self.assertEqual(size, 64)
            self.assertEqual(manifest[name]["bits"], 4)
            self.assertEqual((Path(d) / name).read_bytes(), bytes.fromhex("09f7217309210000"))
            self.assertEqual((Path(d) / (name + ".scale")).read_bytes(), struct.pack("<4f", *([1.] * 4)))

    @unittest.skipUnless(sys.platform == "linux", "Linux INT8 kernels")
    def test_grouped_mm(self):
        torch.manual_seed(105)
        for width in (512, 2048):
            q = torch.randint(-128, 128, (67, width), dtype=torch.int8)
            w = torch.randint(-128, 128, (5, 32, width // 2), dtype=torch.int8)
            edges = torch.tensor([0, 1, 1, 3, 67, 67])
            result = fw.grouped_cpu(q, w, edges, 64)
            want = torch.cat([rows.int() @ fw.unpack(weight).int().T
                              for rows, weight in zip(q.split(edges.diff().tolist()), w)])
            self.assertTrue(torch.equal(result, want))
            with self.assertRaises(ValueError):
                fw.grouped_cpu(q, w, edges, 63)

    def test_real_request_and_causal_positions(self):
        data = (APP / "results/qwen4_35b_packet/qwen4_35b_64tok.req").read_bytes()
        ids = cpu.request(data)
        for bad in [data[:-1], data + b"0", data[:204] + bytes(4) + data[208:],
                    data[:12] + struct.pack("<I", 248320) + data[16:]]:
            with self.assertRaises(ValueError):
                cpu.request(bad)
        y = torch.zeros(64, 248320)
        y[torch.arange(47, 63), ids[48:]] = 1
        cpu.winners(y, ids)
        y[62, 0] = 1
        with self.assertRaisesRegex(ValueError, "output 15"):
            cpu.winners(y, ids)
        y[62, 0] = 0
        y[47, 0] = 2
        with self.assertRaisesRegex(ValueError, "output 0"):
            cpu.winners(y, ids)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
