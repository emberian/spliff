"""Take the shared lock over proof, mutations and standalone verification, unlink on exit."""

from pathlib import Path
import argparse
import os, fcntl, subprocess, struct, json, sys, time, hashlib, statistics, shutil

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--corpus-dir", type=Path, required=True, help="directory containing the five pinned .so files")
parser.add_argument("--run", default="main", help="result subdirectory name")
args = parser.parse_args()
if not __debug__ or not args.run or args.run in (".","..") or Path(args.run).name != args.run:
    parser.error("enable assertions and use a simple run name")
corpus = args.corpus_dir.resolve()
os.chdir(base)
os.environ.update(
    TMPDIR=str(base / "tmp"), CLANG_MODULE_CACHE_PATH=str(base / "tmp/modules"), PYTHONDONTWRITEBYTECODE="1"
)
dest = base / "results" / args.run
assert dest.parent.resolve() == base / "results"
dest.mkdir(parents=True, exist_ok=True)
proof = base / "tmp" / ("run-%d.proof" % os.getpid())
lock = open(base.parents[1] / ".benchmark.lock", "ab")
fcntl.flock(lock, fcntl.LOCK_EX)
fd = lock.fileno()
os.environ["BENCH_LOCK_FD"] = str(fd)
subprocess.run([sys.executable, "fixture.py", "--corpus-dir", corpus], check=True)


def launch(cmd, label, good=True, warm=0):
    t = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, pass_fds=(fd,), text=True, env=dict(os.environ,WARM=str(warm)))
    elapsed = time.monotonic() - t
    (dest / (label + ".log")).write_text(p.stderr)
    print(label, p.returncode, round(elapsed, 3), p.stderr.splitlines()[-1:] or p.stdout[:80], flush=True)
    if good:
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-800:])
        if label=="vectors":
            (dest/"vectors.log").write_text(p.stdout)
            return
        rows = list(map(json.loads,p.stdout.splitlines()))
        assert len(rows)==warm+1
        stats = rows[-1].copy()
        if warm:
            (dest/"series.json").write_text(json.dumps(rows,indent=2)+"\n")
            for i,row in enumerate(rows):
                assert row["trial"]==i
                assert row["allocations"]==stats["allocations"]>0
                same(row,stats)
            times=[row["wall_ms"] for row in rows[1:]]
            median=statistics.median(times)
            summary={"warm_ms":times,"median":median,"startup":rows[0]["wall_ms"],"external_ms":elapsed*1000}
            print(summary,flush=True)
            (dest/"warm.json").write_text(json.dumps(summary,indent=2)+"\n")
        stats["external_ms"] = elapsed * 1e3
        (dest / (label + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
        return stats
    if p.returncode != 1 or "REJECT " not in p.stderr:
        raise RuntimeError(p.stderr[-800:])
    return p.stderr.splitlines()[-1]


def u64(f, at):
    f.seek(at)
    return struct.unpack("<Q", f.read(8))[0]


def faults(pub, stats):
    with proof.open("rb") as f:
        outcomes = 16 + u64(f, 8)
        rules = outcomes + 8 + 80 * u64(f, outcomes)
        steps = rules + 8 + 40 * u64(f, rules)
        assert u64(f, steps) == stats["retired"]
        targets = {}
        for i in range(u64(f, outcomes)):
            pos = outcomes + 8 + i * 80
            f.seek(pos)
            amt, lam, fee, cu, tx, index, err, ix = struct.unpack("<QQQQIIII", f.read(48))
            if tx == 0 and amt:
                targets.setdefault("ray-balance", pos)
            if tx == 4 and amt and err and ix:
                targets.setdefault("rollback", pos)
            if tx == 2 and index == 0:
                targets.setdefault("fee-debit", pos + 8)
        for i in range(u64(f, rules)):
            pos = rules + 8 + i * 40
            f.seek(pos)
            pre, post, depth, index, wr, mine, changed, frame = struct.unpack("<QQIIIIII", f.read(40))
            if depth == 2 and wr and changed and mine:
                targets.setdefault("cpi-writable", pos + 24)
            if depth == 2 and not wr and not changed:
                targets.setdefault("cpi-readonly-write", pos + 32)
        for i in range(u64(f, steps)):
            pos = steps + 8 + i * 32
            f.seek(pos + 28)
            kind, op = f.read(2)
            if kind == 8:
                targets.setdefault("memory-read", pos)
            if kind in (2, 3, 4, 5):
                if op == 2:
                    targets.setdefault("mul", pos)
                if op == 0:
                    targets.setdefault("alu", pos)
            if all(k in targets for k in ["memory-read", "mul", "alu"]):
                break
        assert len(targets) == 8, targets
        # A complete SPL input debit retained from the Raydium instruction in tx 4.
        assert u64(f, targets["rollback"]) > 300004
    targets.update(
        {
            "post-bank": pub.stat().st_size - 40,
            "root": pub.stat().st_size - 72,
            "total-cus": pub.stat().st_size - 8,
            "elf": 4,
            "sumcheck": proof.stat().st_size - 72,
            "gram": stats["tables"]["Core"]["offset"] + 2048 * 256 * 4 + 256 * 256 * 8,
        }
    )
    errors = {}
    for name, offset in targets.items():
        path = pub if name in ("post-bank", "root", "total-cus", "elf") else proof
        with path.open("r+b", buffering=0) as f:
            f.seek(offset)
            v = f.read(8 if name == "rollback" else 1)
            bad = (
                struct.pack("<Q", struct.unpack("<Q", v)[0] - 300004)
                if name == "rollback"
                else bytes([v[0] ^ 1])
            )
            f.seek(offset)
            f.write(bad)
            try:
                errors[name] = launch(["build/verify", pub, proof], "fault-" + name, False)
            finally:
                f.seek(offset)
                f.write(v)
    return errors


def same(a,b):
    for key in ("outcomes","pre","post","root","programs","syscalls","tx","retired","failed","rollback",
                "cpi","cus","signatures","fees","ports","channels","regions","links","lines"):
        assert a[key]==b[key], (key,a[key],b[key])
    for name,tab in b["tables"].items():
        for k in ("rows","h"):
            assert tab[k]==a["tables"][name][k]
    if "trial" in b:
        for key in ("transcript","bytes","m","n","tables"):
            assert a[key]==b[key], key


def check_receipt(metal,cpu):
    digest=hashlib.sha256()
    with metal.open("rb") as f,cpu.open("rb") as g:
        while chunk:=f.read(1<<20):
            assert chunk==g.read(len(chunk)), "receipt difference"
            digest.update(chunk)
        assert not g.read(1)
    return digest.hexdigest()


assert hashlib.sha256(Path("build/full.slot").read_bytes()).hexdigest()=="891599507afccc5f73b509827ce5c018ef1eccdd72acfaf9a52c5bc41e4362e4"
reference=json.loads(Path("reference/metal.json").read_text())
mp,cp=dest/"metal.pub",dest/"cpu.pub"
cpu=proof.with_suffix(".cpu.proof")
print("locked",flush=True)
# Record a one-second idle sample under the cooperative lock, before launch.
sample=subprocess.check_output(["/usr/sbin/iostat","-c","2","-w","1"],text=True)
(dest/"host.log").write_text(sample)
print("Pre-launch CPU idle (%)",sample.splitlines()[-1].split()[-4],flush=True)
try:
    cold=launch(["build/prove","metal","build/full.slot","-","-"],"cold")
    same(cold,reference)
    a=launch(["build/prove","metal","build/full.slot",mp,proof],"metal",warm=7)
    same(a,cold)
    assert a["bytes"]==proof.stat().st_size
    b=launch(["build/prove","cpu","build/full.slot",cp,cpu],"cpu")
    same(b,a)
    assert b["allocations"]==0
    assert mp.read_bytes()==cp.read_bytes()==Path("reference/metal.pub").read_bytes()
    digest=check_receipt(proof,cpu)
    print("identical receipt bytes",digest,flush=True)
    (dest/"receipt.sha256").write_text(digest+"  metal.proof\n"+digest+"  cpu.proof\n")
    for key,pub,file in [("cpu",cp,cpu),("metal",mp,proof)]:
        if key=="metal":
            errors=faults(pub,a)
        v=launch(["build/verify",pub,file],key+"-verify")
        file.unlink()
        same(v,a)
        assert v["allocations"]==0 and v["device_ms"]==0
    fault=dest/"carry.pub"
    c=launch(["build/prove","metal","build/full.slot",fault,proof,"carry"],"carry-prover")
    assert c["transcript"]!=a["transcript"] and fault.read_bytes()==mp.read_bytes()
    reason=launch(["build/verify",fault,proof],"fault-carry",False)
    assert "limb carry" in reason
    errors["carry"]=reason
    assert len(errors)==15 and all(x.startswith("REJECT ") for x in errors.values())
    (dest/"faults.json").write_text(json.dumps(errors,indent=2)+"\n")
finally:
    proof.unlink(missing_ok=True)
    cpu.unlink(missing_ok=True)

launch(["build/vectors"],"vectors")
stock=launch(["build/reference","build/full.slot",mp,dest],"reference")
assert stock["sys"]==sum(v["sys"] for v in a["programs"])==11794
for key in ("retired","tx","cpi","cus","failed","fees","post","outcomes"):
    assert a[key]==stock[key],key
for name in ("transactions.tsv","accounts.tsv"):
    assert (dest/name).read_bytes()==(Path("reference")/name).read_bytes()
for name in ("lite.tsv","lite-accounts.bin"):
    shutil.copyfile(Path("reference")/name,dest/name)
subprocess.run([sys.executable,"compare_lite.py",dest.name],check=True)
print("PASS cold, seven warm, byte parity, standalone checks, 15 controls, vectors, stock and LiteSVM")
