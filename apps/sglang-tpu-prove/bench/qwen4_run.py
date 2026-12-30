"""Drive Qwen4 checkpoint preparation, offline commitment and inference.

Only --metadata-only may run without Linux and an NVIDIA GPU. There is no
online Qwen4 prover yet. The private directory contains model material.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

import qwen4_checkpoint as ckpt

APP = Path(__file__).resolve().parents[1]


def preflight(binary):
    config = json.loads(ckpt.metadata(ckpt.CONFIG))
    index = json.loads(ckpt.metadata(ckpt.INDEX))
    files = ckpt.inventory(config, index)
    ckpt.metadata(ckpt.REFERENCE)
    expected = {k.removeprefix(ckpt.BASE) for group in files.values() for k in group}
    lines = subprocess.check_output([binary, "qwen4-layout"], text=True).splitlines()
    layout = {name: int(size) for size, name in (line.split("\t") for line in lines)}
    names = {name for name in layout if not name.endswith(".scale")}
    if len(layout) != len(lines) or names != expected:
        raise ValueError("offline file list differs from pinned text index")
    print(json.dumps(dict(text_tensors=len(names), shards=len(files),
                          layout_bytes=sum(layout.values()), revision=ckpt.REVISION)), flush=True)
    return layout


def service_call(command, operations):
    with tempfile.TemporaryDirectory() as d:
        socket = Path(d) / "gpu.sock"
        env = dict(os.environ, SPLIFF_KERNEL_SERVICE=str(socket), SPLIFF_KERNEL_OPS=",".join(operations),
                   XLA_PYTHON_CLIENT_PREALLOCATE="false")
        cmd = [sys.executable, "-B", "-m", "sgl_jax_prove.kernel_service", str(socket), "--once"]
        with subprocess.Popen(cmd, cwd=APP, env=env, stdout=sys.stderr) as service:
            try:
                deadline = time.monotonic() + 120
                while not socket.exists():
                    if service.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("kernel service unavailable")
                    time.sleep(0.1)
                out = subprocess.check_output(command, env=env, text=True)
                if service.wait(timeout=60):
                    raise RuntimeError("kernel service failed")
            finally:
                if service.poll() is None:
                    service.terminate()
    return json.loads(out)


def commit(binary, private, dest, packed=False, replay=False, trace=False):
    action = "qwen4-check-opening" if replay else "qwen4-commit"
    if trace:
        if replay:
            raise ValueError("unexpected trace replay")
        action = "qwen4-commit-trace"
    operations = ["commit"] if replay else ["commit", "outer"]
    if packed:
        operations.append("packed")
    info = service_call([binary, action, private, dest], operations)
    if replay and info["kernels"]["outer"]["remote_calls"]:
        raise ValueError("expected CPU root reconstruction")
    for name in operations:
        if name == "packed":
            continue
        kernel = info["kernels"][name]
        if not kernel["remote_calls"] or kernel["remote_calls"] != kernel["calls"]:
            raise ValueError(f"expected device kernel {name}")
    return info


def joint_reduction(binary, root):
    trace = root / "trace"
    command = [binary, "qwen4-check-reduction", root / "weights", root / "key", trace,
               root / "qwen4_35b_64tok.req"]
    result = service_call(command, [])
    bitness = result["bitness"]
    bits = (result["weight_columns"] + result["trace_columns"]) * (1 << 24)
    if not (result["roots_checked"] == 2 and result["image_matched"] and result["endpoints_replayed"]
            and bitness["endpoint_checked"] and bitness["cuda"] and bitness["padded_bits"] == bits
            and bitness["rounds"] == (bits + 1).bit_length()):
        raise ValueError("incomplete private reduction")
    return result


def run(binary, root, layout, packed=False, reductions=False):
    ckpt.gpu()
    root.mkdir(parents=True, mode=0o700)
    private, key = root / "weights", root / "key"
    runner = [sys.executable, "-B"]
    # Use separate processes to release accelerator memory between stages.
    subprocess.run([*runner, APP / "bench/qwen4_checkpoint.py", private], check=True)
    for name, size in layout.items():
        if (private / name).stat().st_size != size:
            raise ValueError(f"unexpected size for {name}")
    offline = commit(binary, private, key, packed)
    (root / "offline.json").write_text(json.dumps(offline, indent=2) + "\n")
    forward = root / "forward.json"
    request = root / "qwen4_35b_64tok.req"
    model = key / "qwen4_35b.model"
    command = [*runner, APP / "bench/qwen4_forward.py", private, forward, "--bin", binary]
    if reductions:
        command.extend(["--trace-dir", root / "trace", "--model", model])
    subprocess.run(command, check=True)
    report = json.loads(forward.read_text())
    raw = struct.pack("<8sI48II16I", b"SPREQ001", 48, *report["prompt_ids"], 16, *report["generated_ids"])
    if request.read_bytes() != raw or os.path.getsize(model) != 14404:
        raise ValueError("unexpected public file format")
    replay = commit(binary, private, key, packed, replay=True)
    if replay["columns"] != offline["columns"]:
        raise ValueError("private opening geometry")
    report.update(private_replay=replay, status="inference_and_offline_commitment_only", offline=offline,
                  request_bytes=os.path.getsize(request), model_bytes=os.path.getsize(model))
    report.update(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                  request_sha256=hashlib.sha256(raw).hexdigest())
    if reductions:
        joint = joint_reduction(binary, root)
        trace = report["private_activation_commitment"]
        if (joint["weight_columns"] != offline["columns"] or joint["trace_columns"] != trace["columns"]
                or not trace["gated_trace_matched"] or report["arithmetic_checks"]["matrices"] != 21125):
            raise ValueError("inconsistent reduction geometry")
        report.update(private_reduction=joint, status="private_reductions_only")
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--packed", action="store_true", help="use CUDA and CuPy for packed bit columns")
    parser.add_argument("--reductions", action="store_true",
                        help="commit the private trace and check masked bitness and the two-root column fold")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--metadata-only", action="store_true")
    mode.add_argument("--private-run-dir", type=Path)
    args = parser.parse_args()
    if args.reductions and (not args.packed or args.metadata_only):
        parser.error("--reductions needs --packed and --private-run-dir")
    binary = args.bin.resolve()
    layout = preflight(binary)
    if not args.metadata_only:
        run(binary, args.private_run_dir.resolve(), layout, args.packed, args.reductions)
