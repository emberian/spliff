#!/usr/bin/env python3
"""Locked, serial CPU, Metal and fresh checker processes. Proofs live only in tmp/."""
import argparse
import fcntl
import filecmp
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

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
parser.add_argument("--spl-elf", type=Path, required=True, help="SPL Token program ELF")
args = parser.parse_args()
if not args.spl_elf.is_file() or hashlib.sha256(args.spl_elf.read_bytes()).hexdigest() != (
    "8190d3f7ceb6cb7a7a8d8924bff89f9f611e15ce1f806f2b6237f3311a98f697"
):
    parser.error("expected the SPL Token ELF matching the region fixture")
os.environ["SPL_TOKEN_ELF"] = str(args.spl_elf.resolve())
out = args.out.resolve()
if not out.is_relative_to(BASE) or not 1 <= args.trials <= 30:
    raise ValueError("Use a local output directory and 1 to 30 trials")
out.mkdir(exist_ok=True, parents=True)
lock = (BASE.parents[1] / ".benchmark.lock").open("ab")
fd = lock.fileno()
os.environ["BENCH_LOCK_FD"] = str(fd)

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def run(cmd, log, expected=0):
    p = subprocess.run(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       pass_fds=(fd,), text=True)
    print("$", *cmd, file=log)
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
        for engine in ("cpu", "metal"):
            reps = args.trials
            stmt, proof = path / (engine + ".stmt"), path / (engine + ".proof")
            x = run(["./wordcone", engine, mode, lanes, reps, stmt, proof], log)
            counts = dict(zip("batch w v hashes ops m vm rounds words publicBytes".split(),
                              map(int, rows(x, "SHAPE")[0][2:]), strict=True))
            if engine == "cpu":
                stats.update(counts)
            else:
                assert all(stats[k] == v for k,v in counts.items())
                for p in (stmt, proof):
                    if not filecmp.cmp(path / ("cpu" + p.suffix), p, shallow=False):
                        raise ValueError(f"byte mismatch {label} {p}")
                print("MATCH statement + proof", file=log, flush=True)
            fields = rows(x, "FIELDS")[0][3:]
            times = [dict(zip(fields, map(float, row[3:]), strict=True)) for row in rows(x, "RUN")]
            assert len(times) == reps + 1 and all(t["traceOK"] == t["busOK"] == t["tieOK"] == 1 for t in times)
            stats[engine] = {"times": times, "cold": list(map(float, rows(x, "COLD")[0]))}
            # First proof is checked once, then check final identical pair repeatedly.
            y = run(["./check", "verify", mode, lanes, reps if engine == "metal" else 0, stmt, proof], log)
            ck = rows(y, "ACCEPT")
            assert len(ck) == (reps+1 if engine=="metal" else 1)
            stats[engine]["verify"] = [list(map(float, r[2:])) for r in ck]
            stats[engine]["checkSetup"] = list(map(float, rows(y, "CHECK_SETUP")[0]))
        stats.update(proofBytes=proof.stat().st_size, shaProof=sha(proof), shaPublic=sha(stmt))
        print("MATCH", label, stats["proofBytes"], stats["shaProof"], flush=True)
        return stats

def tests():
    print("Checking independent vectors and fresh negative proofs", flush=True)
    faults = {"sem": ["conservation","product","digest","fuel","arena"],
              "spl": ["alias","underflow","overflow","decimals","owner","signer","meter"],
              "evm": ["slot","key","underflow","overflow","gas","selector","value","second"],
              "core":["slot","underflow","overflow","gas","selector","value","second"]}
    summary = []
    with (out / "tests.log").open("w") as log, tempfile.TemporaryDirectory(dir=TMP) as work:
        print(run(["./test"],log),end="",flush=True)
        stmt,proof = Path(work)/"fault.stmt",Path(work)/"fault.proof"
        for mode, items in faults.items():
            for fault in items:
                run(["./wordcone","metal",mode,8,0,stmt,proof,fault],log)
                verdict = run(["./check","verify",mode,8,0,stmt,proof],log,0 if fault=="alias" else 2)
                result = "ACCEPT" if fault=="alias" else next(x for x in verdict.splitlines() if x.startswith("REJECT"))
                wanted = "ACCEPT" if fault=="alias" else ("REJECT memory/product" if fault in ("slot","second","arena","product") else "REJECT transpose")
                if result != wanted:
                    raise ValueError((mode,fault,result,wanted))
                summary.append([mode,fault,result])
                print(mode,fault,result,flush=True)
            run(["./wordcone","metal",mode,8,0,stmt,proof],log)
            cmd = ["./check","verify",mode,8,0,stmt,proof]
            run(cmd,log)
            for name,offset in (("bus",0),("C",80),("Y",80+2097152),("G",80+2097152+262144),
                                ("Wprime",80+2621440),("round",-120),("terminal",-1)):
                pos = offset if offset>=0 else proof.stat().st_size+offset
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
            n=proof.stat().st_size
            with proof.open("ab") as f:
                f.write(b"X")
            for name,size in (("extra",n+1),("short",n-1)):
                with proof.open("r+b") as f:
                    f.truncate(size)
                assert "REJECT wire length" in run(cmd,log,2)
                summary.append([mode,name,"REJECT wire length"])
    (out/"faults.json").write_text(json.dumps(summary,indent=2)+"\n")

fcntl.flock(lock,fcntl.LOCK_EX)
try:
    if not args.tests_only:
        data=[]
        for m,n in [("sem",64),("spl",256),("evm",8),("core",8),("core",256)]:
            data.append(bench(m,n))
            (out/"matrix.json").write_text(json.dumps(data,indent=2)+"\n")
        assert data[2]["shaPublic"]==data[3]["shaPublic"]
    if not args.bench_only:
        tests()
finally:
    fcntl.flock(lock,fcntl.LOCK_UN)
print("PASS",out)
