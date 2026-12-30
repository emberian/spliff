"""Measure one SPLF60 subclaim or check digest agreement with Q4ROWS01."""

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[1] / "crates/spliff-apps/fixtures/qwen4"
CASES = ("down", "expert", "top8", "routers", "greedy", "greedy-first")


def project_stream(path):
    """Read named tensors independently of the Rust trace offset plan."""
    import numpy as np
    with path.open("rb") as f:
        if f.read(8) != b"Q4ROWS01":
            raise ValueError("wrong trace format")
        while header := f.read(4):
            length, fields = struct.unpack("<HH", header)
            name = f.read(length).decode("ascii")
            arrays = []
            for _ in range(fields):
                dtype = np.dtype(f.read(3).decode("ascii"))
                dim = f.read(1)[0]
                shape = struct.unpack(f"<{dim}I", f.read(dim * 4))
                count = int(np.prod(shape))
                if name.endswith(".router") or name in ("scores", "layers.0.mlp.experts.gate_up_proj",
                                                        "layers.0.mlp.experts.down_proj"):
                    arrays.append(np.fromfile(f, dtype=dtype, count=count).reshape(shape))
                else:
                    f.seek(count * dtype.itemsize, 1)
            if arrays:
                yield name, arrays


def audit(root, receipt=None, case=None):
    """Private benchmark cross-check only. Neither public reader calls this."""
    from blake3 import blake3
    import numpy as np
    from tokenizers import Tokenizer

    def digest(a):
        return blake3(a.tobytes()).digest()

    req = (PUBLIC / "qwen4_35b_64tok.req").read_bytes()
    ids = struct.unpack("<8sI48II16I", req)
    generated = ids[-16:]
    arrays = dict(project_stream(root / "trace/projections"))
    scores, = arrays["scores"]
    if scores.shape != (16, 248320) or not np.isfinite(scores).all():
        raise ValueError("invalid logits")
    if tuple(scores.argmax(1)) != generated:
        raise ValueError("wrong greedy tokens")
    ordered = np.where(scores < 0, 0x80000000 - (scores.view("<u4") & 0x7fffffff),
                       0x80000000 + (scores.view("<u4") & 0x7fffffff)).astype("<u4")
    greedy = [digest(row) for row in ordered]
    catalog = (PUBLIC / "model.pub").read_bytes()
    probs, ranks, leaves = [], [], []
    distinct = 0
    for layer in range(40):
        p, r = arrays[f"layers.{layer}.mlp.router"]
        if r.shape != (64, 8) or not np.array_equal(r, np.argsort(-p, axis=1, stable=True)[:, :8]):
            raise ValueError("invalid router ranks")
        distinct += len(np.unique(r))
        probs.extend(map(digest, p))
        ranks.append(r.tobytes())
        for entry in r.flatten():
            at = 41 + 32 * (256 * layer + int(entry))
            leaves.append(catalog[at:at+32])
    tok = Tokenizer.from_file(str(root / "weights/tokenizer.json"))
    print(json.dumps(dict(generated=tok.decode(list(generated)), ids=generated,
                          distinct_layer_experts=distinct, selected=20480, skipped=634880)))
    if receipt is None:
        return
    if case == "routers":
        hashes = probs + [blake3(b"".join(parts)).digest() for parts in (ranks, leaves)]
    elif case.startswith("greedy"):
        hashes = greedy[:1] if case == "greedy-first" else greedy
    else:
        hashes = [probs[47]]
        for slot in range(8 if case == "top8" else 1):
            for part in (["down"] if case == "down" else ["gate_up", "down"]):
                x, _, y = arrays[f"layers.0.mlp.experts.{part}_proj"]
                raw = x[47, slot]
                hashes.extend([digest(raw ^ 128 if case == "down" else raw), digest(y[47, slot])])
    if not (receipt / "statement.bin").read_bytes().startswith(b"".join(hashes)):
        raise ValueError("public digests differ from the captured trace")


def measure(args):
    release = Path(os.environ["CARGO_TARGET_DIR"]).resolve() / "release"
    case, root, dest = args.case, args.root.resolve(), args.dest.resolve()
    one = dict(os.environ, RAYON_NUM_THREADS="1")
    pin = ["taskset", "-c", str(args.cpu)]
    req = PUBLIC / "qwen4_35b_64tok.req"
    if args.action == "prove":
        dest.mkdir(mode=0o700, parents=True)
        cmd = ["/usr/bin/time", "-f", "%M", "-o", dest / "rss-kib", release / "spliff",
               "zkml", "qwen4-35b-" + case.removesuffix("-first"), "--engine", "cpu",
               "--input", root, "--privacy", "constant", "--profile", "compact",
               "--srel", dest / "relation.srel", "--statement", dest / "statement.bin",
               "--out", dest / "proof.bin"]
        if case == "greedy-first":
            cmd.extend(["--rows", "1"])
        log = subprocess.check_output(cmd, text=True)
        (dest / "prove.log").write_text(log)
        print(log, flush=True)
        audit(root, dest, case)
    elif args.action == "native":
        text = subprocess.check_output([*pin, release / "examples/qwen4_35b", case,
                                        PUBLIC / "model.pub", req, dest], env=one, text=True)
        (dest / "native.csv").write_text(text)
        print(text)
    elif args.action == "wasm":
        wasm = release.parent / "wasm32-unknown-unknown/release/spliff_verify.wasm"
        text = subprocess.check_output([*pin, "node", "--single-threaded",
                                        HERE / "qwen4_35b_real.mjs", wasm, dest], env=one, text=True)
        (dest / "wasm.json").write_text(text)
        print(text)
    else:
        native = (dest / "native.csv").read_text().strip().split(",")
        wasm = json.loads((dest / "wasm.json").read_text())
        log = (dest / "prove.log").read_text()
        ms = re.search(r"prove ([\d.]+) ms  standalone verify", log)[1]
        peak = int((dest / "rss-kib").read_text())
        if (native[0] != case or int(native[3]) != wasm["proof_bytes"]
                or native[-2:] != ["25", "0"] or wasm["tamper_rejections"] != 25):
            raise ValueError("benchmark inputs do not agree")
        print(",".join([*native[:3], ms, str(peak), native[3], native[4],
                        f"{wasm['median_ms']:.3f}", "false", "25", "25"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "prove", "native", "wasm", "csv"))
    parser.add_argument("root", type=Path)
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("dest", type=Path, nargs="?")
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    if args.action == "audit":
        audit(args.root, args.dest, args.case)
    elif args.case and args.dest:
        measure(args)
    else:
        parser.error("provide CASE and DEST")
