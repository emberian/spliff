#!/usr/bin/env python3
"""Separate CPU, optional Metal and fresh checker processes. Proofs live only in tmp/."""
import argparse
import filecmp
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ENGINES = ("cpu", "metal") if sys.platform == "darwin" else ("cpu",)
BASE = Path(__file__).resolve().parent
os.chdir(BASE)
TMP = BASE / "tmp"
TMP.mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(TMP), CLANG_MODULE_CACHE_PATH=str(TMP / "modules"),
                  PYTHONDONTWRITEBYTECODE="1")
parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=Path("results/replay"))
parser.add_argument("--trials", type=int, default=5)
parser.add_argument("--tests-only", action="store_true")
parser.add_argument("--bench-only", action="store_true")
parser.add_argument("--large-core-only", action="store_true", help="run only the 65,536-transfer core batch")
parser.add_argument("--spl-elf", type=Path, help="SPL Token program ELF")
args = parser.parse_args()
if not args.large_core_only:
    elf = args.spl_elf or Path(os.environ.get("SPL_TOKEN_ELF", ""))
    if not elf.is_file() or hashlib.sha256(elf.read_bytes()).hexdigest() != (
        "8190d3f7ceb6cb7a7a8d8924bff89f9f611e15ce1f806f2b6237f3311a98f697"
    ):
        parser.error("expected the SPL Token ELF matching the region fixture")
    os.environ["SPL_TOKEN_ELF"] = str(elf.resolve())
out = args.out.resolve()
if not out.is_relative_to(BASE) or not 1 <= args.trials <= 30:
    raise ValueError("Use a local output directory and 1 to 30 trials")
out.mkdir(exist_ok=True, parents=True)
def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def run(cmd, log, expected=0):
    p = subprocess.run(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True)
    print("$", *(str(arg).removeprefix(str(BASE) + os.sep) for arg in cmd), file=log)
    print(p.stdout, end="", file=log, flush=True)
    if p.returncode != expected:
        raise RuntimeError((cmd, p.returncode, p.stdout[-1000:]))
    return p.stdout

def rows(s, tag):
    return [x.split(",")[1:] for x in s.splitlines() if x.startswith(tag + ",")]

def bench(mode, lanes):
    label = f"{mode}-{lanes}"
    print("Proving", label, flush=True)
    with tempfile.TemporaryDirectory(dir=TMP) as work, (out / (label + ".log")).open("w") as log:
        path = Path(work)
        stats = {"mode": mode, "lanes": lanes}
        for engine in ENGINES:
            reps = args.trials
            stmt, proof = path / (engine + ".stmt"), path / (engine + ".proof")
            x = run(["./wordcone", engine, mode, lanes, reps, stmt, proof], log)
            counts = dict(zip("batch w v hashes ops m vm rounds words publicBytes".split(),
                              map(int, rows(x, "SHAPE")[0][2:]), strict=True))
            if engine == "cpu":
                stats.update(counts)
            else:
                assert all(stats[k] == v for k,v in counts.items())
                assert filecmp.cmp(path / "cpu.stmt", stmt, shallow=False)
                assert not filecmp.cmp(path / "cpu.proof", proof, shallow=False)
                print("MATCH statement, distinct blinded proofs", file=log, flush=True)
            fields = rows(x, "FIELDS")[0][3:]
            times = [dict(zip(fields, map(float, row[3:]), strict=True)) for row in rows(x, "RUN")]
            assert len(times) == reps + 1
            stats[engine] = {"times": times, "cold": list(map(float, rows(x, "COLD")[0]))}
            # The first fresh proof is saved for the independent checker.
            y = run(["./check", "verify", mode, lanes, reps, stmt, proof], log)
            ck = rows(y, "ACCEPT")
            assert len(ck) == reps + 1
            stats[engine]["verify"] = [list(map(float, r[2:])) for r in ck]
            stats[engine]["checkSetup"] = list(map(float, rows(y, "CHECK_SETUP")[0]))
        # Run file mutations after all timed calls on the exact pair we publish.
        run(["python3", "-B", "../../scripts/test_proof_tampering.py", "--timeout", 240,
             "--samples", 128, "--multi", 32, "--tamper-public", "--public", stmt,
             "--proof", proof, "--", "./check", "verify", mode, lanes, 0], log)
        with stmt.open("rb") as f:
            roots = f.read(64).hex()
        stats.update(proofBytes=os.path.getsize(proof), shaProof=sha(proof), shaPublic=sha(stmt),
                     roots=roots)
        assert 0 < stats["proofBytes"] < 1 << 24 and stats["publicBytes"]==stmt.stat().st_size
        print("MATCH", label, stats["proofBytes"], stats["shaProof"], flush=True)
        return stats

def tests():
    print("Checking independent vectors and fresh negative proofs", flush=True)
    faults = {"sem": ["conservation","product","digest","fuel","arena"],
              "spl": ["alias","underflow","overflow","decimals","owner","signer","meter"],
              "evm": ["slot","key","victim","recipient","underflow","overflow","wrapzero","gas","selector","value","second"],
              "core":["slot","key","victim","recipient","underflow","overflow","wrapzero","gas","selector","value","second"]}
    summary = []
    with (out / "tests.log").open("w") as log, tempfile.TemporaryDirectory(dir=TMP) as work:
        print(run(["./test"],log),end="",flush=True)
        stmt,proof = Path(work)/"fault.stmt",Path(work)/"fault.proof"
        for mode, items in faults.items():
            for fault in items:
                accept = fault=="alias" or (mode in ("core","evm") and fault in ("overflow","wrapzero"))
                verdict = run(["./wordcone",ENGINES[-1],mode,8,0,stmt,proof,fault],log,0 if accept else 2)
                if accept:
                    run(["./check","verify",mode,8,0,stmt,proof],log)
                result = "ACCEPT" if accept else next(x for x in verdict.splitlines() if x.startswith("REJECT"))
                summary.append([mode,fault,result])
                print(mode,fault,result,flush=True)
            run(["./wordcone",ENGINES[-1],mode,8,0,stmt,proof],log)
            cmd = ["./check","verify",mode,8,0,stmt,proof]
            run(cmd,log)
            for i,label in [(0,"pre-root"),(32,"post-root"),(64,"image"),(-1,"column")]:
                state=bytearray(stmt.read_bytes())
                state[i]^=1
                stmt.write_bytes(state)
                run(cmd,log,2)
                summary.append([mode,label,"REJECT"])
                state[i]^=1
                stmt.write_bytes(state)
            fields=[("header",0),("commitment",2048),("cascade",20000),("terminal",-1)]
            for name,offset in fields:
                pos = offset if offset>=0 else os.path.getsize(proof)+offset
                with proof.open("r+b") as f:
                    f.seek(pos)
                    old=f.read(1)
                    f.seek(pos)
                    f.write(bytes([old[0]^1]))
                verdict=run(cmd,log,2)
                summary.append([mode,name,next(x for x in verdict.splitlines() if x.startswith("REJECT"))])
                with proof.open("r+b") as f:
                    f.seek(pos)
                    f.write(old)
            n=os.path.getsize(proof)
            with proof.open("ab") as f:
                f.write(b"X")
            for name,size in (("extra",n+1),("short",n-1)):
                with proof.open("r+b") as f:
                    f.truncate(size)
                assert "REJECT " in run(cmd,log,2)
                summary.append([mode,name,"REJECT"])
    (out/"faults.json").write_text(json.dumps(summary,indent=2)+"\n")

if not args.tests_only:
    data=[]
    batches = [("sem",64),("spl",256),("evm",8),("core",8),("core",256)]
    for m,n in (batches[-1:] if args.large_core_only else batches):
        data.append(bench(m,n))
        (out/"matrix.json").write_text(json.dumps(data,indent=2)+"\n")
    if not args.large_core_only:
        assert data[2]["hashes"] > 0 and data[3]["hashes"] == data[4]["hashes"] == 0
        assert data[2]["shaPublic"] != data[3]["shaPublic"]
if not args.bench_only and not args.large_core_only:
    tests()
print("PASS",out)
