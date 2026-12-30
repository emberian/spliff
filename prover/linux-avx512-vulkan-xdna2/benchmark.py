"""Measure both arms, verify in fresh processes and validate the saved files."""

import argparse
import csv
import hashlib
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time

arms = ("spliff", "fastbool")
workloads = ("sha16", "sha64", "simon", "blake3")
arities = (256, 1024)


def log(command, stream, env=None):
    result = subprocess.run(
        command, check=False, stdout=subprocess.PIPE, text=True, env=env
    )
    print(result.stdout, end="", file=stream, flush=True)
    result.check_returncode()
    return result.stdout


def collect(
    out, trials, kat, verify, backend="gpu", small=True, *, ks=arities, jobs=workloads
):
    binary = "cone" if small else "cone-v6"
    out.mkdir(parents=True, exist_ok=False)
    mode = "kat" if kat else "prove"
    with (out / "runs.csv").open("w") as stream:
        for k in ks:
            for work in jobs:
                prefix = out / f"{k}-{work}"
                print(prefix, flush=True, file=sys.stderr)
                log(
                    [
                        f"./{binary}-{backend}{k}",
                        mode,
                        work,
                        "both",
                        str(trials),
                        prefix,
                    ],
                    stream,
                )
                for arm in arms:
                    path = pathlib.Path(f"{prefix}.{arm}.proof")
                    size = os.path.getsize(path)
                    if not 0 < size < (131072 if small else 262144):
                        raise ValueError(f"{path} length {size}")
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    print(
                        f"FILE,{work},{k},{arm},{size},{digest}",
                        file=stream,
                        flush=True,
                    )
        if verify:
            verify_files(out, kat, stream, small)


def verify_files(out, kat, stream, small=True, repetitions=7):
    binary = "cone" if small else "cone-v6"
    env = dict(
        os.environ,
        OMP_NUM_THREADS=os.getenv("VERIFY_THREADS", "8"),
        OMP_PLACES="cores",
        OMP_PROC_BIND="close",
        OMP_WAIT_POLICY="ACTIVE",
    )
    for k in arities:
        for work in workloads:
            prefix = out / f"{k}-{work}"
            for _ in range(repetitions):
                for arm in arms:
                    log(
                        [
                            f"./{binary}-verify{k}",
                            "verify-kat" if kat else "verify",
                            work,
                            arm,
                            "0",
                            prefix,
                        ],
                        stream,
                        env,
                    )


def validate_files(out, kat, stream, small=True):
    binary = "cone" if small else "cone-v6"
    env = dict(
        os.environ,
        OMP_NUM_THREADS=os.getenv("VERIFY_THREADS", "8"),
        OMP_PLACES="cores",
        OMP_PROC_BIND="close",
        OMP_WAIT_POLICY="ACTIVE",
    )
    for k in arities:
        for work in workloads:
            prefix = out / f"{k}-{work}"
            public = pathlib.Path(f"{prefix}.public")
            for arm in arms:
                proof = pathlib.Path(f"{prefix}.{arm}.proof")
                command = [
                    sys.executable,
                    "-B",
                    "../../scripts/test_proof_tampering.py",
                    "--samples",
                    "8" if small else "20",
                    "--multi",
                    "4",
                    "--tamper-public",
                    "--public",
                    public,
                    "--proof",
                    proof,
                    "--",
                    f"./{binary}-verify{k}",
                    "check-kat" if kat else "check",
                    work,
                    arm,
                    "0",
                    "{proof}",
                    "{public}",
                ]
                start = time.perf_counter()
                result = subprocess.run(
                    command, env=env, check=True, text=True, stdout=subprocess.PIPE
                )
                seconds = time.perf_counter() - start
                print(result.stdout, file=sys.stderr, end="", flush=True)
                match = re.search(
                    r"(\d+)/\1 bit/frame tampers REJECTED \(0 false accepts\)",
                    result.stdout,
                )
                if not match or int(match.group(1)) != (25 if small else 37):
                    raise ValueError(f"missing rejection count for {proof}")
                print(
                    "CHECKED",
                    work,
                    k,
                    arm,
                    os.path.getsize(proof),
                    hashlib.sha256(proof.read_bytes()).hexdigest(),
                    hashlib.sha256(public.read_bytes()).hexdigest(),
                    match.group(1),
                    f"{seconds:.6f}",
                    file=stream,
                    sep=",",
                    flush=True,
                )


def report(out, small=True):
    results = {}
    size = {}
    verify = {}
    checked = {}
    digests = {}
    for row in csv.reader((out / "runs.csv").open()):
        if not row:
            continue
        if row[0] == "FIELDS":
            fields = row
        if row[0] == "FILE":
            size[tuple(row[1:4])] = int(row[4])
            digests[tuple(row[1:4])] = row[5]
        if row[0] == "CHECKED":
            checked[tuple(row[1:4])] = row[4:]
        if row[0] == "ACCEPT":
            verify.setdefault(tuple(row[1:4]), []).append(float(row[4]))
        if row[0] == "LOAD":
            load = row[1].split()[0]
        if row[0] == "RUN" and int(row[4]) > 0:
            record = dict(zip(fields, row, strict=True))
            record["load"] = load
            # Take medians of complete samples. Summing stage medians
            # can give a time that no trial achieved.
            record["bridge_outer"] = float(record["bridge"]) + float(record["outer"])
            record["gpu_total"] = sum(
                float(value)
                for name, value in record.items()
                if name.startswith("gpu_")
            )
            record["gpu_gram_bin1"] = float(record["gpu_gram"]) + float(
                record["gpu_bin1"]
            )
            results.setdefault(tuple(row[1:4]), []).append(record)
    expected = {
        (work, str(k), arm) for k in arities for work in workloads for arm in arms
    }
    if any(set(records) != expected for records in (results, size, checked, verify)):
        raise ValueError("incomplete run, standalone acceptance or tampering records")
    for key in expected:
        work, k, arm = key
        if len(verify[key]) != 7:
            raise ValueError(f"expected seven fresh verifier samples for {key}")
        if [int(r["trial"]) for r in results[key]] != list(
            range(1, len(results[key]) + 1)
        ):
            raise ValueError(f"incomplete or duplicate trials for {key}")
        public = out / f"{k}-{work}.public"
        proof = out / f"{k}-{work}.{arm}.proof"
        n, digest, statement, rejected, seconds = checked[key]
        if (
            int(n) != os.path.getsize(proof)
            or int(n) != size[key]
            or digest != digests[key]
            or digest != hashlib.sha256(proof.read_bytes()).hexdigest()
            or statement != hashlib.sha256(public.read_bytes()).hexdigest()
            or int(rejected) != (25 if small else 37)
            or not float(seconds) > 0
        ):
            raise ValueError(f"invalid evidence for {key}")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    cols = [
        "load",
        "attempts",
        "total",
        "trace",
        "commit",
        "projection",
        "gram",
        "fold",
        "leaf",
        "bridge",
        "outer",
        "bridge_outer",
        "gpu_commit",
        "gpu_bin1",
        "gpu_gram",
        "gpu_fold",
        "gpu_init",
        "gpu_rounds",
        "gpu_aux",
        "gpu_outer",
        "gpu_total",
        "gpu_gram_bin1",
    ]
    if results and "gpu_trace" in next(iter(results.values()))[0]:
        cols.insert(cols.index("gpu_commit"), "gpu_trace")
    # Older runs combine bridge and outer dispatches in gpu_outer.
    if results and "gpu_bridge" in next(iter(results.values()))[0]:
        cols.insert(cols.index("gpu_outer"), "gpu_bridge")
    writer.writerow(
        [
            "work",
            "K",
            "arm",
            "bytes",
            "trials",
            "verify_n",
            "verify",
            "verify_max",
            "verify_ge10",
            *cols,
            "verify_ge8",
            "total_min",
            "total_max",
            "records_per_s",
            "rejected",
            "tamper_seconds",
            "proof_sha256",
            "public_sha256",
            "profile",
            "bytes_min",
            "bytes_max",
            "verify_min",
            *(f"{c}_{suffix}" for c in cols if c != "total" for suffix in ("min", "max")),
        ]
    )
    for key in sorted(
        results, key=lambda k: (int(k[1]), workloads.index(k[0]), arms.index(k[2]))
    ):
        rows = results[key]
        times = [float(r["total"]) for r in rows]
        count = 16384 if key[0] == "sha16" else 65536
        lengths = [int(r["bytes"]) for r in rows]
        if lengths[-1] != size[key] or not 0 < min(lengths) <= max(lengths) < (
            131072 if small else 262144
        ):
            raise ValueError(f"wire size mismatch {key}")
        if not small and min(lengths) != max(lengths):
            raise ValueError(f"wire size mismatch {key}")
        writer.writerow(
            [
                *key,
                size[key],
                len(rows),
                len(verify[key]),
                f"{statistics.median(verify[key]):.5f}",
                max(verify[key]),
                sum(t >= 10 for t in verify[key]),
                *(f"{statistics.median(float(r[c]) for r in rows):.4f}" for c in cols),
                sum(t >= 8 for t in verify[key]),
                f"{min(times):.4f}",
                f"{max(times):.4f}",
                f"{count * 1000 / statistics.median(times):.1f}",
                checked[key][3],
                checked[key][4],
                digests[key],
                checked[key][2],
                "b4-q36-v8" if small else "b4-q36-v6",
                min(lengths),
                max(lengths),
                min(verify[key]),
                *(
                    f"{fn(float(r[c]) for r in rows):.4f}"
                    for c in cols if c != "total"
                    for fn in (min, max)
                ),
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument(
        "--trials", type=int, default=7, choices=range(1, 100), metavar="N"
    )
    parser.add_argument(
        "--kat", action="store_true", help="use deterministic test coins"
    )
    parser.add_argument("--backend", choices=("host", "gpu"), default="gpu")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip validation and reporting, collect only the selected timings",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--tamper-only",
        action="store_true",
        help="run the tampering script on existing proof and public files",
    )
    mode.add_argument(
        "--report", action="store_true", help="read existing measurements only"
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="collect verifier timings on a prove-only run",
    )
    parser.add_argument(
        "--v6", action="store_true", help="use the fixed-length reference profile"
    )
    args = parser.parse_args()
    if args.no_verify and (args.report or args.tamper_only):
        parser.error("--no-verify needs a proving or verifier timing run")
    if args.verify_only:
        with (args.out / "runs.csv").open() as existing:
            if any(row and row[0] == "ACCEPT" for row in csv.reader(existing)):
                parser.error(
                    "verifier timings already present, use --tamper-only or --report"
                )
        with (args.out / "runs.csv").open("a") as stream:
            verify_files(args.out, args.kat, stream, not args.v6)
    elif not args.report and not args.tamper_only:
        collect(
            args.out,
            args.trials,
            args.kat,
            not args.no_verify,
            args.backend,
            not args.v6,
        )
    if not args.no_verify:
        if not args.report:
            with (args.out / "runs.csv").open("a") as stream:
                validate_files(args.out, args.kat, stream, not args.v6)
        report(args.out, not args.v6)
