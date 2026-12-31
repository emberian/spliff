"""Run the Linux release matrix in a scratch export, keeping public fixtures locally."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

HASHES = ("sha256", "blake3", "simon128", "keccak")
CASES = {
    **{name: (65536, "vulkan") for name in HASHES},
    "spl": (1, "cpu"),
    "shielded": (1, "cpu"),
    "delegation": (1, "cpu"),
    "recursion": (2, "cpu"),
    "co_shielded": (1, "cpu"),
    "co_simon128": (1, "cpu"),
    "state_rollup": (1024, "cpu"),
    **{"rv_" + g: (65536, "cpu") for g in ("sha256", "ipv4", "chacha20")},
    "leanxmss-blake3": (1300, "vulkan"),
    "slh-dsa-64": (64, "vulkan"),
    "ml-dsa-44": (256, "vulkan"),
}
DRIVER = "target/release/examples/release"


def quiet():
    def cpu():
        t = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
        return sum(t), t[3]

    while True:
        total, idle = cpu()
        time.sleep(1)
        t, i = cpu()
        busy = 100 * (1 - (i - idle) / (t - total))
        devices = list(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
        if busy < 10 and all(int(device.read_text()) < 10 for device in devices):
            return round(busy, 2)


def run(cmd, log, threads):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads), SPLIFF_FOLDED_TIMINGS="1")
    with log.open("w") as stderr:
        return subprocess.check_output(cmd, env=env, text=True, stderr=stderr)


def record(folder, case, args):
    n, engine = CASES[case]
    folder.mkdir(parents=True, exist_ok=True)
    busy = quiet()
    print(time.strftime("%T"), case, args.mode, busy, flush=True)
    if args.mode == "stage":
        out = run([DRIVER, case, folder, str(n), engine, "stage"], folder / "stage.log", args.threads)
        (folder / "stage.jsonl").write_text(out)
        return
    if args.mode == "verify":
        pin = ["taskset", "-c", str(args.cpu)]
        for runtime, cmd in (
            ("native", [DRIVER, "verify", folder]),
            ("wasm", ["node", "benchmarks/e2e/release.mjs", args.wasm, folder]),
        ):
            result = run(pin + cmd, folder / (runtime + ".log"), 1)
            (folder / (runtime + ".json")).write_text(result)
        return
    if case.startswith("co_"):
        trials = []
        for i in range(4):
            subprocess.run(["uptime"], check=True)
            load = os.getloadavg()[0]
            path = folder / f"{i}.bin"
            log = folder / f"co{i}.log"
            out = run(
                [
                    "taskset",
                    "-c",
                    str(args.cpu),
                    "/usr/bin/time",
                    "-f",
                    "RSS=%M",
                    "target/release/spliff",
                    "cospliff",
                    case[3:],
                    "--srel",
                    folder / f"{i}.srel",
                    "--statement",
                    folder / f"{i}.pub",
                    "--out",
                    path,
                ],
                log,
                1,
            )
            (folder / f"co{i}.txt").write_text(out)
            raw = log.read_text()
            proof = path.read_bytes()
            scope, ms = re.search(r" · (\w+) · ([.\d]+) ms for three local parties", out).groups()
            trials.append(
                dict(
                    name=case,
                    n=n,
                    engine=engine,
                    trial=i,
                    load1=load,
                    prove_ms=float(ms),
                    columns=proof[73] - 1,
                    proof_bytes=len(proof),
                    peak_rss_mib=int(re.search(r"RSS=(\d+)", raw)[1]) / 1024,
                    scope=scope,
                    privacy="ZkStructuralZeroSkip",
                    stage1_ms=stage(raw, proof[73] - 1)[0],
                )
            )
    else:
        log = folder / "prove.log"
        out = run([DRIVER, case, folder, str(n), engine], log, args.threads)
        trials = list(map(json.loads, out.splitlines()))
        raw = log.read_text()
        stages = stage(raw, trials[0]["columns"], 4)
        resident = re.findall(r"folded resident=(true|false)", raw)
        for i, r in enumerate(trials):
            r.update(stage1_ms=stages[i], resident=resident[i] if resident else "")
    assert [r["trial"] for r in trials] == [0, 1, 2, 3]
    for r in trials:
        data = (folder / ("%s.bin" % r["trial"])).read_bytes()
        assert data[:8] == b"SPLF60\x02\x00" and r["columns"] == data[73] - 1
        assert len(data) == r["proof_bytes"] and data[73] in (2, 4, 6)
        if case in HASHES:
            assert r["columns"] == 5
        r.update(
            busy_before_pct=busy,
            threads=1 if case.startswith("co_") else args.threads,
            proof_sha256=hashlib.sha256(data).hexdigest(),
        )
    best = sorted(trials[1:], key=lambda r: r["prove_ms"])[1]["trial"]
    shutil.copyfile(folder / f"{best}.bin", folder / "proof.bin")
    if case.startswith("co_"):
        shutil.copyfile(folder / f"{best}.pub", folder / "statement.bin")
        shutil.copyfile(folder / f"{best}.srel", folder / "relation.srel")
    (folder / "trials.json").write_text(json.dumps(trials, indent=2))
    print(case, trials[best], flush=True)


def stage(raw, cols, n=1):
    values = re.findall(r"folded commit_w0 ms=[.\d]+ elapsed_ms=([.\d]+)", raw)
    if cols == 1:
        assert not values
        return [None] * n
    assert len(values) == n, values
    return list(map(float, values))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["stage", "prove", "verify"])
    p.add_argument("out", type=Path)
    p.add_argument("cases", nargs="*")
    p.add_argument("--cpu", type=int, default=2)
    p.add_argument("--threads", type=int, default=22)
    p.add_argument("--wasm", default="adapter/verify.wasm")
    args = p.parse_args()
    failed = []
    for case in args.cases or (HASHES if args.mode == "stage" else CASES):
        try:
            record(args.out / case, case, args)
        except (subprocess.CalledProcessError, AssertionError, ValueError, OSError) as e:
            print(case, repr(e), flush=True)
            failed.append(case)
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))
