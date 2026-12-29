"""Mutation tests on in-memory copies of the real row programs."""
from dataclasses import replace
from pathlib import Path
import json
from struct import pack
import subprocess
import tempfile
import unittest

from certify_circuits import (
    CIRCUITS, DESCRIPTORS, HERE, MANIFEST, Invalid, Program, Proof, build,
    check_cone, encode_cone, packed_input, packed_trace, reference_cone, replay, variants,
)


class RejectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe, _ = build(Path(tmp.name))
        for name in CIRCUITS:
            source = variants(name)[0]
            raw = subprocess.check_output([cls.exe, source, name, "dag"])
            if "streaming-low-ram" in variants(name):
                streamed = subprocess.check_output([cls.exe, "streaming-low-ram", name, "dag"])
                if streamed != raw:
                    raise AssertionError("register program differs")
            program = Program.parse(raw)
            Proof(program).verify(name)
            setattr(cls, name, program)
    def reject(self, dag, reason, **changes):
        with self.assertRaisesRegex(Invalid, reason):
            name = next(n for n in CIRCUITS if getattr(self, n) is dag)
            Proof(replace(dag, **changes)).verify(name)

    def change_term(self, dag, index, position, term, reason):
        ops = dag.ops.copy()
        op = list(ops[index])
        op[position] = term
        ops[index] = tuple(op)
        self.reject(dag, reason, ops=ops)

    def test_live_operand_order(self):
        # Swapping the AND operands leaves every packed value unchanged.
        # The ordered operator comparison must still reject the descriptor.
        d = self.rv64im
        ops = d.ops.copy()
        a, b, pivot = ops[0]
        ops[0] = b, a, pivot
        raw = encode_cone("rv64im", replace(d, ops=ops))
        self.assertEqual(packed_trace("rv64im", raw), packed_trace("rv64im", reference_cone("rv64im")))
        result = subprocess.run([self.exe, "packed", "rv64im"], capture_output=True,
                                input=pack("<I", len(raw)) + raw + packed_input("rv64im", d.inputs))
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"a.src[j]", result.stderr)

    def test_rv_product(self):
        self.change_term(self.rv64im, 0, 0, (self.rv64im.wbase + 1, 1), "RV64IM product row 0")

    def test_rv_carry(self):
        self.change_term(self.rv64im, 3, 2, (self.rv64im.wbase, 1), "RV64IM product row 0")

    def test_rv_output(self):
        self.reject(self.rv64im, "output wiring", out=self.rv64im.out[::-1])

    def test_rv_input_ties(self):
        self.reject(self.rv64im, "layout/ties", ties=0)

    def test_stale_native_source(self):
        cert = json.loads(MANIFEST.read_text())
        cert["sources_sha256"]["libspliff"]["compiled_sections"] = "0" * 64
        with self.assertRaisesRegex(Invalid, "compiled_sections"):
            replay(cert)

    def test_changed_packed_trace(self):
        cert = json.loads(MANIFEST.read_text())
        cert["sha256"]["packed_sha256"] = "0" * 64
        with self.assertRaisesRegex(Invalid, "sha256.packed"):
            replay(cert)

    def test_changed_statistics(self):
        cert = json.loads(MANIFEST.read_text())
        cert["rv64im"]["operator"]["diag_1"] += 1
        with self.assertRaisesRegex(Invalid, "issued evidence"):
            replay(cert)

    def test_packed_trailing_bytes(self):
        with self.assertRaisesRegex(Invalid, "trailing bytes"):
            packed_trace("blake3", reference_cone("blake3") + b"x")

    def test_blake3_rotation(self):
        self.change_term(self.blake3, 64, 0, (1, -1), "BLAKE3 round 0")

    def test_blake3_output_tie(self):
        self.reject(self.blake3, "output wiring", out=self.blake3.out[::-1])

    def test_cone_bytes(self):
        for name, filename in DESCRIPTORS.items():
            raw = (HERE.parent / "cones" / filename).read_bytes()
            d = getattr(self, name)
            check_cone(name, d, raw)
            self.assertEqual(reference_cone(name), raw)
            for changed in (raw[:-1], raw + b"x", raw[:-1] + bytes([raw[-1] ^ 1])):
                with self.assertRaisesRegex(Invalid, "descriptor"):
                    check_cone(name, d, changed)

    def test_missing_input_tie(self):
        self.reject(self.sha256, "layout/ties", ties=767)

    def test_duplicate_input_row(self):
        rows = self.sha256.rows.copy()
        rows[1] = rows[0]
        self.reject(self.sha256, "inputBit", rows=rows)

    def test_future_commitment(self):
        d = self.sha256
        self.change_term(d, 0, 0, (d.base - 1, 1), r"W\[16\]")

    def test_skip_high_coefficient(self):
        d = self.sha256
        i = next(i for i, op in enumerate(d.ops) if op[-1][1] == -4)
        self.change_term(d, i, -1, (d.ops[i][-1][0], -2), r"W\[16\]")

    def test_wrong_skip_distance(self):
        d = self.sha256
        i = next(i for i, op in enumerate(d.ops) if op[-1][1] == -4)
        # Bit 2 should use bit 0's high carry. Substitute bit 1's proven high carry.
        self.change_term(d, i+2, -3, (d.ops[i+1][-1][0], 1), r"W\[16\]")

    def test_overlapping_choose_products(self):
        d = self.sha256
        i = next(i for i, op in enumerate(d.ops) if op[-1][1] == -1)
        self.change_term(d, i+1, 0, (d.ops[i][-1][0], 1), "SHA round 0")

    def test_wrong_rotation(self):
        self.change_term(self.simon, 0, 0, (2, 1), "SIMON round 0")

    def test_key_complement(self):
        d = self.simon
        i = next(i for i, op in enumerate(d.ops) if op[-1][1] == -1)
        self.change_term(d, i, 0, (1, 2), "SIMON round 0")

    def test_output_permutation(self):
        d = self.simon
        self.reject(d, "output wiring", out=d.out[64:] + d.out[:64])

    def test_unconsumed_operation(self):
        d = self.simon
        self.reject(d, "unconsumed", ops=d.ops + [d.ops[0]])


if __name__ == "__main__":
    unittest.main()
