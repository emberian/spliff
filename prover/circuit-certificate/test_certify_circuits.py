"""Mutation tests on in-memory copies of the real row programs."""
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import unittest

from certify_circuits import HERE, Invalid, Program, Proof, build, check_cone


class RejectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            exe, _ = build(Path(tmp))
            for name in ("sha256", "simon", "blake3"):
                source = "cuda-tensorcore" if name == "blake3" else "apple-metal"
                raw = subprocess.check_output([exe, source, name, "dag"])
                if name != "blake3":
                    streamed = subprocess.check_output([exe, "streaming-low-ram", name, "dag"])
                    if streamed != raw:
                        raise AssertionError("register program differs")
                program = Program.parse(raw)
                Proof(program).verify(name)
                setattr(cls, name, program)

    def reject(self, dag, reason, **changes):
        with self.assertRaisesRegex(Invalid, reason):
            name = next(n for n in ("sha256", "simon", "blake3") if getattr(self, n) is dag)
            Proof(replace(dag, **changes)).verify(name)

    def change_term(self, dag, index, position, term, reason):
        ops = dag.ops.copy()
        op = list(ops[index])
        op[position] = term
        ops[index] = tuple(op)
        self.reject(dag, reason, ops=ops)

    def test_blake3_rotation(self):
        self.change_term(self.blake3, 64, 0, (1, -1), "BLAKE3 round 0")

    def test_blake3_output_tie(self):
        self.reject(self.blake3, "output wiring", out=self.blake3.out[::-1])

    def test_cone_bytes(self):
        for name, filename in (("simon", "simon128"), ("sha256", "sha256")):
            raw = (HERE.parent / "cones" / (filename + ".cone")).read_bytes()
            d = getattr(self, name)
            check_cone(name, d, raw)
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
