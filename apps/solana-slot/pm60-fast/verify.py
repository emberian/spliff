"""Measure standalone processes from an empty directory on one physical core."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

here = Path(__file__).resolve().parent
verifier = here / "target/release/verify_slot_pm60"
trials = Path(sys.argv[1]).resolve()
os.environ.pop("SOLCAP_DIR", None)
os.environ["OMP_NUM_THREADS"] = "1"


def utilization():
    stats = {}
    with open("/proc/stat") as stream:
        next(stream)
        for line in stream:
            col, *fields = line.split()
            if not col.startswith("cpu"):
                break
            stats[int(col[3:])] = (sum(map(int, fields[:8])), int(fields[3]))
    return stats


def quiet_core():
    raw = sp.check_output(["lscpu", "-p=CPU,CORE,MAXMHZ"], text=True)
    cpus = [line.split(",") for line in raw.splitlines() if not line.startswith("#")]
    top = max(float(row[2]) for row in cpus)
    start = time.monotonic()
    while time.monotonic() - start < 180:
        a = utilization()
        time.sleep(.5)
        b = utilization()
        fractions = {cpu: (b[cpu][1] - a[cpu][1]) / max(1, b[cpu][0] - a[cpu][0]) for cpu in a}
        options = []
        for cpu, core, freq in cpus:
            if float(freq) >= .95 * top and int(cpu) in os.sched_getaffinity(0):
                idle = min(fractions[int(i)] for i, c, _ in cpus if c == core)
                options.append((idle, float(freq), -int(cpu)))
        idle, _, minus_cpu = max(options)
        if idle >= .90:
            return -minus_cpu
    raise RuntimeError("no quiet physical core")


def check(report, slot):
    assert report["verified"] == "signed_ledger_bls_and_pm60_aggregates"
    assert report["slot"] == slot and report["bls_proven"]
    assert not report["execution_proven"] and not report["row_constraints_proven"]
    same = slot == 482658242
    assert report["same_slot_finality"] == same
    for kind, expected in (("carried", (482658241, 424) if same else (482653432, 445)),
                           ("same_slot", (slot, 426) if same else None)):
        cert = report["finality"][kind]
        if expected is None:
            assert cert is None
        else:
            assert cert["validators"] == 644 and (cert["slot"], cert["signers"]) == expected
            assert 5 * cert["stake"] >= 4 * cert["total"]


def measure(work):
    cpu = quiet_core()
    os.sched_setaffinity(0, {cpu})
    assert os.sched_getaffinity(0) == {cpu}
    for slot in (482658242, 482653434):
        hashes = set()
        ref = (trials / f"{slot}-0.header").read_bytes()
        assert len(ref) == 193
        for i in range(6):
            h, p = (trials / f"{slot}-{i}.{ext}" for ext in ("header", "spliff"))
            assert h.read_bytes() == ref
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            assert digest not in hashes
            hashes.add(digest)
            start = time.perf_counter()
            obj = json.loads(sp.check_output([verifier, h, p], cwd=work))
            wall = 1000 * (time.perf_counter() - start)
            check(obj, slot)
            print(json.dumps(dict(obj, trial=i, core=cpu, wall_ms=wall, sha256=digest,
                                  size=p.stat().st_size)), flush=True)
        h, p = (trials / f"{slot}-1.{ext}" for ext in ("header", "spliff"))
        sp.run([sys.executable, here / "test_proof_tampering.py", "--public", h, "--proof", p,
                "--", verifier], check=True, cwd=work, stdout=sys.stderr)
        # Exercise each field of the separate public header including CU, and
        # all PM60 sections independently of the repository's stratified test.
        header, proof = bytearray(h.read_bytes()), bytearray(p.read_bytes())
        prefix = 12432 if slot == 482658242 else 7980
        for data, offsets in [(header, (0,8,16,48,80,112,144,152,160,192)),
                              (proof, (prefix, prefix+32, prefix+544, prefix+10784, prefix+10816))]:
            for off in offsets:
                data[off] ^= 1
                (work / "h").write_bytes(header)
                (work / "p").write_bytes(proof)
                result = sp.run([verifier, "h", "p"], cwd=work, capture_output=True)
                assert result.returncode == 1 and result.stderr.startswith(b"reject "), off
                data[off] ^= 1
        print(f"{slot} rejected 10 header and 5 aggregate changes", file=sys.stderr)


with tempfile.TemporaryDirectory() as work:
    measure(Path(work))
