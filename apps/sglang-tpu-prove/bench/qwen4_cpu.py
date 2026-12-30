"""Replay a 48+16 request causally on a private Linux CPU checkpoint.

This is a private execution check. The public request supplies all input
positions. Scores at t in [47,62] must independently select token t+1.
"""

import argparse
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import time

import torch

from qwen4_forward import Checkpoint, check_choices, check_modes, forward, request_bytes
from qwen4_trace import Trace


def request(raw):
    if len(raw) != 272:
        raise ValueError("request length")
    _, _, *words = struct.unpack("<8sI48II16I", raw)
    ids = words[:48] + words[49:]
    if max(ids) >= 248320 or request_bytes(ids[:48], ids[48:]) != raw:
        raise ValueError("request encoding")
    return torch.tensor(ids, dtype=torch.long)


def winners(logits, ids):
    if logits.shape != (64, 248320) or not torch.isfinite(logits).all():
        raise ValueError("invalid logits")
    predicted = logits[47:63].argmax(dim=1)
    if not torch.equal(predicted, ids[48:]):
        first = int((predicted != ids[48:]).nonzero()[0, 0])
        raise ValueError(f"greedy mismatch at output {first}")


@torch.inference_mode()
def run(binary, root, req, dest):
    ids = request(req.read_bytes())
    layout = subprocess.check_output([binary, "qwen4-layout"], text=True)
    for line in layout.splitlines():
        length, name = line.split("\t")
        f = root / name
        if f.is_symlink() or not f.is_file() or f.stat().st_size != int(length):
            raise ValueError(f"bad private tensor {name}")
    model = Checkpoint(root, cpu=True)
    dest.mkdir(mode=0o700)
    audit = []
    with (dest / "projections").open("xb") as out:
        model.trace = Trace(out)
        begin = time.monotonic()
        logits = forward(model, ids, audit=audit)
        elapsed = time.monotonic() - begin
    if len(audit) != 40 or model.used != set(model.weights):
        raise ValueError("incomplete execution")
    winners(logits, ids)
    digest = model.trace.state.digest()
    # Recompute the complete causal graph with explicit zero rows for every
    # unselected expert. This run has no access to the recorded projections.
    gated = []
    model.trace = Trace()
    begin = time.monotonic()
    other = forward(model, ids, gated=True, audit=gated)
    gated_s = time.monotonic() - begin
    if model.trace.state.digest() != digest:
        raise ValueError("active and gated projection streams differ")
    routing = check_modes(audit, gated, logits, other)
    choices = check_choices(binary, audit, logits, ids[48:].tolist(), dest / "choices")
    wiring = json.loads(subprocess.check_output([binary, "qwen4-check-wiring", root, dest, req]))
    return dict(wiring=wiring, layers=len(audit), positions=len(ids), greedy_checked=16,
                choices=choices, routing=routing, gated_with_trace_s=gated_s,
                forward_with_trace_s=elapsed, torch=str(torch.__version__),
                threads=torch.get_num_threads(), peak_rss_bytes=1024 * resource.getrusage(
                    resource.RUSAGE_SELF).ru_maxrss, proof=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("weights", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(run(args.bin, args.weights, args.request, args.trace)))
