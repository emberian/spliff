"""Run with scripts/locked.py in a private working directory outside the checkout."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess as sp
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("replay", type=Path)
parser.add_argument("gpu", nargs="?")
parser.add_argument("directory", nargs="?", default=".", help="staged directory directly under the GPU lock directory")
parser.add_argument("--trials", default=5, type=int)
args = parser.parse_args()
assert "BENCH_LOCK_FD" in os.environ and os.environ.get("SOLCAP_DIR")
dest = Path.cwd() / "input"
replay = args.replay.resolve()
if args.gpu:
    parts = args.directory.replace(chr(92), "/").split("/")
    if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", part) for part in parts):
        parser.error("use a relative staging path with letters, digits, hyphens and underscores")
    remote = chr(92).join(parts)
    cmd = (f"cd {remote} && powershell -NoProfile -ExecutionPolicy Bypass "
           f"-File locked.ps1 -Trials {args.trials} -Stream")
    ssh = ["ssh", "-oBatchMode=yes", "-oLogLevel=ERROR", "-T", args.gpu]


def receive(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"producer exited early with status {proc.wait()}")
    return line.decode().strip()


def ready(proc):
    while (line := receive(proc)) != "READY":
        if not line.startswith("Exclusive GPU lock"):
            raise RuntimeError(line)
        print(line, file=sys.stderr)


def send(proc, raw):
    proc.stdin.write(raw)
    proc.stdin.flush()


def bench(gpu, slot):
    options = [replay, "--compact", dest, "--slot", str(slot), "--warm", str(args.trials)]
    if slot == 482658242:
        options.append("--require-finality")
    with sp.Popen(options, env=dict(os.environ, SLOT_STEP="1"), cwd=os.getenv("REPLAY_DIR", replay.parent),
                  stdout=sp.PIPE, stdin=sp.PIPE) as producer:
        for i in range(args.trials + 1):
            ready(producer)
            ready(gpu)
            t = time.perf_counter()
            send(producer, b"1\n")
            capture = json.loads(receive(producer))
            start = time.perf_counter()
            if not args.gpu:
                send(gpu, b"1")
            else:
                for ext in ("header", "prefix", "compact"):
                    data = (dest / f"{slot}.{ext}").read_bytes()
                    gpu.stdin.write(struct.pack("<I", len(data)))
                    send(gpu, data)
            result = receive(gpu)
            end = time.perf_counter()
            assert result.startswith(f"{slot},{i},")
            assert capture["slot"] == slot and capture["trial"] == i
            print(json.dumps({"replay": capture, "cuda": result, "end_to_end_ms": (end-t)*1000,
                              "export_to_receipt_ms": (end-start)*1000}), flush=True)
        assert producer.wait() == 0


slots = (482658242, 482653434)
if args.gpu:
    with sp.Popen(ssh + [cmd], stdin=sp.PIPE, stdout=sp.PIPE) as gpu:
        for number in slots:
            bench(gpu, number)
        assert gpu.wait() == 0
else:
    Path("trials").mkdir(exist_ok=True)
    for number in slots:
        options = ["./slot60", str(number), str(args.trials), "trials", "step"]
        with sp.Popen(options, stdin=sp.PIPE, stdout=sp.PIPE) as gpu:
            bench(gpu, number)
            assert gpu.wait() == 0
