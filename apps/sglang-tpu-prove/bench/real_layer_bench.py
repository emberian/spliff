"""Stage-1 kernel cost of one pretrained MoE layer, streamed from the hub.

    python -B bench/real_layer_bench.py REPO LAYER OUT.json [--top-k K] [--tokens T]

Fetches only the router, shared-expert and stacked-expert tensors of one
decoder layer with HTTP range requests (nothing else of the checkpoint is
read), quantises them to INT4 per output row, and measures on the default JAX
device:

* the ring-commitment kernel on the layer's INT4 bit planes,
* an 18-row INT8 Freivalds projection `R W` of every matrix,
* this application's integer MoE block at the layer's real dimensions.

This is a kernel measurement on real weight values. It is not inference of the
checkpoint and it produces no proof: the proved circuit of this application
covers a different block graph (see README.md), the commitment key here is
random limbs of the right shape, and the block input is random INT8.
"""

import argparse
import json
import os
import struct
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from sgl_jax_prove import ACTIVE, GATED, int_moe  # noqa: E402
from sgl_jax_prove import stage1_kernels as k1  # noqa: E402

CHUNK = 64 << 20
DTYPES = {"BF16": 2, "F16": 2, "F32": 4}


class Remote:
    """Byte ranges of one file, over HTTP or from a local path."""

    def __init__(self, location, token=None):
        self.location, self.token, self.fetched = location, token, 0

    def read(self, offset, length):
        self.fetched += length
        if not self.location.startswith("https://"):
            with open(self.location, "rb") as f:
                f.seek(offset)
                return f.read(length)
        out = bytearray()
        while len(out) < length:
            first = offset + len(out)
            last = min(offset + length, first + CHUNK) - 1
            request = urllib.request.Request(self.location, headers={"Range": f"bytes={first}-{last}"})
            if self.token:
                request.add_header("Authorization", f"Bearer {self.token}")
            with urllib.request.urlopen(request, timeout=300) as response:
                expected = f"bytes {first}-{last}/"
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                    raise IOError("checkpoint server returned the wrong range")
                piece = response.read(last - first + 2)
                if len(piece) != last - first + 1:
                    raise IOError("incorrect checkpoint range length")
                out += piece
        return bytes(out)


def tensor_index(remote):
    (size,) = struct.unpack("<Q", remote.read(0, 8))
    header = json.loads(remote.read(8, size))
    return header, 8 + size


def to_float(raw, kind):
    if kind == "BF16":
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
    if kind == "F16":
        return np.frombuffer(raw, "<f2").astype(np.float32)
    if kind == "F32":
        return np.frombuffer(raw, "<f4")
    raise ValueError(f"dtype {kind}")


def quantise(w):
    """Symmetric INT4 per output row: the row maximum maps to 7."""
    scale = np.abs(w).max(axis=-1, keepdims=True)
    scale[scale == 0] = 1
    return np.clip(np.rint(w * (7.0 / scale)), -8, 7).astype(np.int8)


def fetch_int4(remote, header, base, name, out_dim=None):
    """One tensor as INT4 with outputs on the second-to-last axis.

    Stacked experts are converted in bounded batches. `out_dim` names the size of the output
    axis when the stored order may be input-major.
    """
    entry = header[name]
    begin, end = entry["data_offsets"]
    shape, kind = entry["shape"], entry["dtype"]
    width = DTYPES[kind]
    if int(np.prod(shape)) * width != end - begin:
        raise ValueError("tensor length")
    if len(shape) == 2:
        raw = memoryview(remote.read(base + begin, end - begin))
        return quantise(to_float(raw, kind).reshape(shape)), shape, kind
    swap = out_dim is not None and shape[1] != out_dim
    per = shape[1] * shape[2] * width
    # Keep the network window bounded even for multi-GiB expert stacks.
    out = np.empty((shape[0], *shape[1:][::-1]) if swap else shape, np.int8)
    window = max(1, CHUNK // per)
    for e in range(0, shape[0], window):
        count = min(shape[0] - e, window)
        raw = remote.read(base + begin + e * per, count * per)
        block = to_float(raw, kind).reshape(count, *shape[1:])
        out[e:e+count] = quantise(block.swapaxes(-2, -1) if swap else block)
    return out, shape, kind


def bit_planes(q):
    """[rows, width] INT4 -> packed uint32 [rows * 4 * width / 32], plane-major per row."""
    rows, width = q.shape
    assert width % 32 == 0
    bits = (q.astype(np.uint8)[:, None, :] >> np.arange(4, dtype=np.uint8)[None, :, None]) & 1
    return np.packbits(bits.reshape(rows * 4, width), axis=1, bitorder="little").view("<u4").reshape(-1)


def timed(fn, repeats=3):
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1e3)
    return sorted(times)[len(times) // 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", help="hub repository id, or a directory holding the same files")
    ap.add_argument("layer", type=int)
    ap.add_argument("out")
    ap.add_argument("--revision", default="main", help="hub commit to fetch")
    ap.add_argument("--prefix", default="model.language_model.layers.{layer}.mlp.")
    ap.add_argument("--top-k", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--commit-rings", type=int, default=1 << 16, help="live rings timed on the device")
    ap.add_argument("--commit-batch", type=int, default=2048)
    ap.add_argument("--key-rings", type=int, default=4096)
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN")
    local = os.path.isdir(args.repo)

    def locate(name):
        return os.path.join(args.repo, name) if local else f"https://huggingface.co/{args.repo}/resolve/{args.revision}/{name}"

    index = json.loads(Remote(locate("model.safetensors.index.json"), token).read(0, 1 << 26) if local else
                       urllib.request.urlopen(urllib.request.Request(
                           locate("model.safetensors.index.json"),
                           headers={"Authorization": f"Bearer {token}"} if token else {}), timeout=120).read())
    prefix = args.prefix.format(layer=args.layer)
    names = {k: prefix + v for k, v in {
        "router": "gate.weight",
        "shared_gate": "shared_expert.gate_proj.weight",
        "shared_up": "shared_expert.up_proj.weight",
        "shared_down": "shared_expert.down_proj.weight",
        "gate_up": "experts.gate_up_proj",
        "down": "experts.down_proj",
    }.items()}
    began = time.perf_counter()
    files, shapes, mats = {}, {}, {}

    def get(key, out_dim=None):
        name = names[key]
        filename = index["weight_map"][name]
        if filename not in files:
            remote = Remote(locate(filename), token)
            files[filename] = (remote, *tensor_index(remote))
        remote, header, base = files[filename]
        q, shapes[key], kind = fetch_int4(remote, header, base, name, out_dim)
        return q, kind

    mats["router"], kind = get("router")
    experts, d = mats["router"].shape
    for key in ("shared_gate", "shared_up", "shared_down"):
        mats[key], _ = get(key)
    f = mats["shared_gate"].shape[0]
    # Stored either output-major or input-major; the two halves are taken as gate then up.
    gate_up, _ = get("gate_up", out_dim=2 * f)
    assert gate_up.shape == (experts, 2 * f, d), gate_up.shape
    mats["gate"], mats["up"] = gate_up[:, :f], gate_up[:, f:]
    mats["down"], _ = get("down", out_dim=d)
    assert mats["down"].shape == (experts, d, f), mats["down"].shape
    del gate_up
    result = {
        "repo": os.path.basename(args.repo.rstrip("/")) if local else args.repo,
        "layer": args.layer,
        "revision": None if local else args.revision,
        "tensors": {k: {"name": names[k], "shape": list(v)} for k, v in shapes.items()},
        "source_dtype": kind,
        "files": sorted(files),
        "fetched_bytes": sum(r.fetched for r, _, _ in files.values()),
        "fetch_and_quantise_s": time.perf_counter() - began,
    }
    weights = sum(m.size for m in mats.values())
    zeros = sum(int((m == 0).sum()) for m in mats.values())
    result.update(
        experts=experts, hidden=d, expert_width=f, top_k=args.top_k, int4_weights=weights,
        int4_zero_fraction=zeros / weights, routed_pair_skip_fraction=1 - args.top_k / experts,
    )
    device = jax.devices()[0]
    result["device"] = {"name": str(device), "platform": device.platform, "jax": jax.__version__}

    # Ring commitment over the layer's bit planes.
    # Retain only the timed sample across packing batches.
    began = time.perf_counter()
    rings = live_rings = 0
    kept = []
    remaining = args.commit_rings
    for m in mats.values():
        rows = m.reshape(-1, m.shape[-1])
        step = max(1, CHUNK // (4 * m.shape[-1]))
        for start in range(0, len(rows), step):
            words = bit_planes(rows[start:start+step])
            words = words[: len(words) // 8 * 8].reshape(-1, 8)
            alive = words[words.any(axis=1)]
            rings += len(words)
            live_rings += len(alive)
            if remaining:
                kept.append(alive[:remaining].copy())
                remaining -= len(kept[-1])
    words = np.concatenate(kept)[: args.commit_rings]
    result["bit_planes"] = {"rings": rings, "live_rings": live_rings, "pack_s": time.perf_counter() - began}
    rng = np.random.default_rng(args.layer)
    key_host = rng.integers(-128, 128, (args.key_rings, k1.CHANNELS, k1.D), dtype=np.int8)
    key = jnp.asarray(key_host)
    index_of = np.arange(len(words))
    pairs = np.stack([index_of % k1.MAX_COLUMNS, index_of % args.key_rings], axis=1).astype(np.uint32)
    sample = slice(0, 48)
    got = k1.commit(key, pairs[sample], words[sample], k1.MAX_COLUMNS, args.commit_batch)
    assert np.array_equal(got, k1.reference_commit(key_host, pairs[sample], words[sample], k1.MAX_COLUMNS)), "commit"
    ms = timed(lambda: k1.commit(key, pairs, words, k1.MAX_COLUMNS, args.commit_batch))
    rate = len(words) / (ms / 1e3)
    result["commit"] = {
        "measured_rings": int(len(words)), "ms": ms, "rings_per_s": rate,
        "int8_mac_per_s": rate * k1.CHANNELS * k1.D * k1.D,
        "layer_ms_extrapolated": live_rings / rate * 1e3,
        "extrapolated": len(words) < live_rings,
    }

    # 18-row Freivalds projection R W, one product per matrix (batched over experts).
    projection = jax.jit(k1.int8_matmul)
    total, checked = 0.0, False
    for name, m in mats.items():
        stack = m if m.ndim == 3 else m[None]
        r = rng.integers(-128, 128, (stack.shape[0], 18, stack.shape[1]), dtype=np.int8)
        a, b = jnp.asarray(r), jnp.asarray(stack)
        if not checked:
            want = r[0].astype(np.int64) @ stack[0].astype(np.int64)
            assert np.array_equal(np.asarray(projection(a, b))[0], want), "projection"
            checked = True
        total += timed(lambda: projection(a, b).block_until_ready())
    result["freivalds_projection"] = {"rows": 18, "ms": total, "int8_mac_per_s": 18 * weights / (total / 1e3)}

    # The integer MoE block at the layer's dimensions, both execution modes.
    layer = {
        "router": jnp.asarray(mats["router"]),
        "shared": tuple(jnp.asarray(mats[k]) for k in ("shared_gate", "shared_up", "shared_down")),
        "experts": tuple(jnp.asarray(mats[k]) for k in ("gate", "up", "down")),
    }
    hidden = jnp.asarray(rng.integers(-128, 128, (args.tokens, d), dtype=np.int8))
    shift = 7
    outputs, forward = {}, {}
    for mode in (ACTIVE, GATED):
        fn = jax.jit(lambda h, p, mode=mode: int_moe.moe_block(h, p, args.top_k, shift, mode))
        try:
            update, ids = fn(hidden, layer)
            outputs[mode] = np.asarray(update)
            forward[mode] = {"ms": timed(lambda: fn(hidden, layer)[0].block_until_ready())}
        except Exception as exc:  # the gated product may not fit the device
            forward[mode] = {"error": repr(exc)[:300]}
    if len(outputs) == 2:
        assert np.array_equal(outputs[ACTIVE], outputs[GATED]), "gated and active-only outputs differ"
        forward["modes_equal"] = True
    counts = int_moe.routing_counts(np.asarray(ids), experts)
    forward.update(tokens=args.tokens, routed_pairs=counts["routed"], skipped_pairs=counts["skipped"],
                   experts_never_selected=int(sum(1 for c in counts["per_expert"] if c == 0)))
    result["moe_block"] = forward
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
