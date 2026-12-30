"""Weight-free checks for Qwen4 range planning, arithmetic and routing."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import qwen4_packet
import qwen4_checkpoint as ckpt
import qwen4_forward as fw
import qwen4_run as run
import qwen4_trace as trace


class PublicPacket(unittest.TestCase):
    def test_two_layer_standalone(self):
        target = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
        binary = target / "release/sglang_tpu_prove"
        wasm = target / "wasm32-unknown-unknown/release/qwen4_wasm_verify.wasm"
        if not binary.exists() or not wasm.exists():
            self.skipTest("build both release targets for the packet test")
        with tempfile.TemporaryDirectory() as d:
            stats, report = qwen4_packet.exercise(binary.resolve(), Path(d))
        self.assertEqual(stats["layers"], 2)
        self.assertEqual(json.loads(report), dict(layers=2, probes=25, false_accepts=0))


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

    def test_shard_windows_in_file_order(self):
        tensor = ckpt.BASE + "norm.weight"
        info = dict(shape=[5, 1, 2], dtype="F32", data_offsets=[0, 40])
        header = json.dumps({tensor: info}).encode()
        inputs = struct.pack("<Q", len(header)) + header + struct.pack("<10f", *range(10))

        def fetch(_, start, end):
            return bytearray(inputs[start:end])

        with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(3) as pool:
            root = Path(temp)
            with patch.object(ckpt, "WINDOW", 16), patch.object(ckpt, "read_range", fetch), \
                    patch.object(torch.Tensor, "cuda", lambda x: x):
                length, manifest = ckpt.fetch_shard(root, "fixture", [tensor], pool)
            self.assertEqual(length, 40)
            self.assertEqual(manifest["norm.weight"]["bits"], 8)
            q, scale = ckpt.quantize(torch.arange(10).view(-1, 2).float(), 8)
            self.assertEqual((root / "norm.weight").read_bytes(), q.numpy().tobytes())
            self.assertEqual((root / "norm.weight.scale").read_bytes(), scale.numpy().tobytes())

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


class PrivateTrace(unittest.TestCase):
    def test_measured_reduction_geometry(self):
        root = Path(__file__).resolve().parents[1] / "results"
        report = json.loads((root / "qwen4_35b_full.json").read_text())
        trial = report["private_reduction_run"]
        packet = root / "qwen4_35b_packet"
        for row, file in [(report, "qwen4_35b.model"), (trial, trial["model_file"])]:
            model = (packet / file).read_bytes()
            self.assertEqual(hashlib.sha256(model).hexdigest(), row["model_sha256"])
        req = (packet / "qwen4_35b_64tok.req").read_bytes()
        self.assertEqual(req, fw.request_bytes(report["prompt_ids"], report["generated_ids"]))
        self.assertEqual(hashlib.sha256(req).hexdigest(), trial["request_sha256"])
        self.assertEqual((packet / "qwen4_35b.model").read_bytes()[:8], b"Q4TEXT02")
        self.assertEqual(report["offline"]["blocks"], 14282 * 256)
        trace_info = report["private_activation_commitment"]
        self.assertEqual(trace_info["blocks"], 479 * 256)
        self.assertTrue(trace_info["gated_trace_matched"] and trace_info["packed_choices_matched"])
        self.assertEqual(report["request_sha256"], hashlib.sha256(req).hexdigest())
        self.assertEqual(report["format"], "Q4TEXT02")
        if "private_reduction" in report:
            current = report["private_reduction"]
            self.assertEqual(current["bitness"]["rounds"], 38)
            self.assertTrue(current["choices_replayed"] and current["endpoints_replayed"])
            self.assertEqual(current["folded_data_rings"], 256)
            self.assertEqual(current["blocks"], (14282 + 479) * 256)
            with patch.object(run, "service_call", return_value=current):
                self.assertEqual(run.joint_reduction("binary", root), current)
        if "private_arithmetic_reductions" in report:
            reductions = report["private_arithmetic_reductions"]
            # The saved run used full rank vectors and a larger product table.
            def replay():
                raw = [json.dumps(reductions[k]) for k in ["products", "choices"]]
                with patch("subprocess.check_output", side_effect=raw):
                    return run.arithmetic_reductions("binary", root)
            with self.assertRaises(ValueError):
                replay()
            reductions["products"]["factor_rounds"] = 19
            reductions["choices"]["router_rounds"] = 22
            self.assertEqual(replay(), reductions)
        result = trial["joint_reduction"]
        self.assertEqual(result["folded_data_rings"], 65536)
        # Historical results used whole-column folds. Require the new
        # block count and short fold on all subsequent runs.
        with patch.object(run, "service_call", return_value=result):
            with self.assertRaises(ValueError):
                run.joint_reduction("binary", root)
            result.update(folded_data_rings=256, blocks=(14282 + 479) * 256, choices_replayed=True)
            self.assertEqual(run.joint_reduction("binary", root), result)
            result["bitness"]["padded_bits"] &= 0xffffffff
            with self.assertRaises(ValueError):
                run.joint_reduction("binary", root)

    def test_selected_rows_and_transcript(self):
        ids = torch.tensor([[255, 2], [0, 255], [25, 0]])
        x = torch.tensor([[-128, 0, 127], [0, 1, -2], [-1, 0, 1]], dtype=torch.int8)
        scales = torch.ones(3, 1)
        recorded = io.BytesIO()
        active, gated = trace.Trace(recorded), trace.Trace()
        for journal, full in [(active, False), (gated, True)]:
            expert, order, enabled, _, selected = fw.routes(ids, full)
            q = x[order] * enabled[:, None]
            products = q.int() * expert[:, None].int()
            journal.record("router", ids.to(torch.uint8))
            journal.projection("gate_up", q[selected], scales, products[selected])
        self.assertEqual(active.state.digest(), gated.state.digest())
        self.assertIn(bytes([0, 128, 255]), recorded.getvalue())
        changed = trace.Trace()
        changed.record("router", ids.to(torch.uint8))
        products[selected[0, 0], 1] += 1
        changed.projection("gate_up", q[selected], scales, products[selected])
        self.assertNotEqual(changed.state.digest(), active.state.digest())

    def test_challenge_domains(self):
        def sample(m=b"model", r=b"req", a=b"root", name="layers.0", start=0):
            return trace.challenges(trace.seed(m, r, a), name, start, (18, 257), "cpu")
        first = sample()
        self.assertEqual(first.dtype, torch.int8)
        self.assertTrue(torch.equal(first, sample()))
        for second in [sample(m=b"x"), sample(r=b"x"), sample(a=b"x"), sample(name="layers.1"),
                       sample(start=256), sample(m=b"modelr", r=b"eq")]:
            self.assertFalse(torch.equal(first, second))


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

    def test_dense_input_planes(self):
        q = torch.full((64, 4), -128, dtype=torch.int8)
        self.assertEqual(fw.dense_input_rings(q), (8, 8))
        q[-1] = torch.tensor([-127, -112, -111, 0], dtype=torch.int8)
        self.assertEqual(fw.dense_input_rings(q), (8, 3))
        with self.assertRaises(ValueError):
            fw.dense_input_rings(q[:32])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_group_padding(self):
        from qwen4_experts import _turing_mm
        sizes = [0, 1, 16, 17, 31, 32, 33, 63, 64, 0, 2, 3, 4, 5, 6, 7, 1]
        offsets = torch.tensor([0] + sizes).cumsum(0)
        x = torch.randint(-128, 128, (sum(sizes), 64), dtype=torch.int8)
        weights = torch.randint(-128, 128, (len(sizes), 64, 32), dtype=torch.int8)
        out = torch.empty((len(x), 64), dtype=torch.int32, device="cuda")
        actual = _turing_mm(x.cuda(), weights.cuda(), offsets.cuda(), out)
        expected = torch.cat([a.int() @ fw.unpack(w).int().T
                              for a, w in zip(x.split(sizes), weights)])
        self.assertTrue(torch.equal(actual.cpu(), expected))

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
