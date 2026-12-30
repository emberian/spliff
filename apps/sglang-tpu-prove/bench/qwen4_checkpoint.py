"""Prepare the pinned text checkpoint on Linux, in bounded ranges."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import struct
import sys
from threading import BoundedSemaphore
import time
import urllib.error
import urllib.request

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
SOURCE = "312d00aad03056da5ae56c1302b5db594b92e711"
HUB = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
REFERENCE = (f"https://raw.githubusercontent.com/huggingface/transformers/{SOURCE}/"
             "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py")
CONFIG = "config.json"
INDEX = "model.safetensors.index.json"
TOKENIZER = "tokenizer-compat/tokenizer.json"
DIGESTS = {
    CONFIG: "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    TOKENIZER: "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    INDEX: "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    REFERENCE: "c2db686744c4bec884daf5b17e626788e94b61a2a4828b2ac4f13bb6071d9432",
}
BASE = "model.language_model."
PLE = "layers.1.ple.ple_embedding."
SHARD = PLE + "ngram_embedding.shard_"
WINDOW = 64 << 20
SHARD_WORKERS = 12
RANGE_WORKERS = 56
DEVICE_SLOTS = BoundedSemaphore(4)
WIDTH = {"BF16": 2, "F32": 4, "F16": 2, "I64": 8, "I32": 4}


def gpu():
    if sys.platform != "linux":
        raise RuntimeError("Weight access requires Linux and an NVIDIA GPU")
    import torch
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("CUDA is required before accessing any checkpoint shards")
    return torch.cuda.get_device_name()


def metadata(name):
    if name not in DIGESTS:
        raise ValueError("unexpected metadata file")
    url = name if name == REFERENCE else HUB + name
    with urllib.request.urlopen(url, timeout=90) as response:
        data = response.read(WINDOW + 1)
    if len(data) > WINDOW or hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"unexpected metadata at {url}")
    return data


def inventory(config, index):
    cfg = config["text_config"]
    layers = ["linear_attention"] * 3 + ["full_attention"]
    if (cfg["model_type"], cfg["layer_types"], cfg["ple_layer_ids"]) != (
            "qwen4_moe_text", layers * 10, [2]):
        raise ValueError("wrong decoder graph")
    files = {}
    for key, shard in index["weight_map"].items():
        if not (key.startswith(BASE) or key == "lm_head.weight"):
            continue
        if not re.fullmatch(r"model-[0-9]{5}-of-00033\.safetensors", shard):
            raise ValueError("unexpected shard path")
        files.setdefault(shard, set()).add(key)
    names = set.union(*files.values())
    for i in range(40):
        prefix = BASE + f"layers.{i}."
        attn = "self_attn.indexer.index_qk_proj.weight" if i % 4 == 3 else "linear_attn.in_proj_qkv.weight"
        for suffix in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj", "mlp.gate.weight",
                       "mlp.shared_expert_gate.weight", "attn_hyper_connection.hc_norm.weight",
                       "mlp_hyper_connection.hc_norm.weight", attn):
            if prefix + suffix not in names:
                raise ValueError(prefix + suffix)
    if len(names) != 1102 or not all(BASE + SHARD + f"{i}.weight" in names for i in range(128)):
        raise ValueError(f"incomplete text inventory ({len(names)})")
    return files


def read_range(shard, start, stop):
    gpu()
    return text_range(shard, start, stop)


def text_range(shard, start, stop):
    if sys.platform != "linux":
        raise RuntimeError("text shard preparation requires Linux")
    if not re.fullmatch(r"model-[0-9]{5}-of-00033\.safetensors", shard):
        raise ValueError("invalid checkpoint shard")
    if not 0 <= start < stop <= start + WINDOW:
        raise ValueError("range outside window")
    last = stop - 1
    for attempt in range(5):
        try:
            request = urllib.request.Request(HUB + shard, headers={
                "Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=120) as response:
                cr = response.headers.get("Content-Range", "")
                if response.status != 206 or not cr.startswith(f"bytes {start}-{last}/"):
                    raise ValueError(f"invalid range for {shard} at {start}")
                data = bytearray(stop - start)
                if response.readinto(data) != len(data) or response.read(1):
                    raise OSError("range length mismatch")
                return data
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def plan(header, names):
    """Join adjacent text ranges only. Never bridge a gap containing other tensors."""
    spans = []
    for key in names:
        info = header[key]
        start, stop = info["data_offsets"]
        shape = info["shape"]
        width = WIDTH[info["dtype"]]
        if start < 0 or stop - start != math.prod(shape) * width or not 0 < shape[-1] * width <= WINDOW:
            raise ValueError(f"bad span for {key}")
        spans.append((start, stop, key, shape[-1] * width))
    batch = []
    for start, stop, key, row in sorted(spans):
        if batch and start < batch[-1][1]:
            raise ValueError("overlapping ranges")
        while start < stop:
            if batch and (start != batch[-1][1] or start + row > batch[0][0] + WINDOW):
                yield batch
                batch = []
            limit = (batch[0][0] if batch else start) + WINDOW
            end = start + ((min(stop, limit) - start) // row) * row
            batch.append((start, end, key))
            start = end
    if batch:
        yield batch


def quantize(rows, bits):
    """Return signed W8 or low-nibble-first W4, and the FP32 output scales."""
    import torch
    limit = (1 << (bits - 1)) - 1
    scale = rows.abs().amax(-1, keepdim=True) / limit
    scale = torch.where(scale == 0, 1.0, scale)
    q = (rows / scale).round().clamp_(-limit, limit).to(torch.int8)
    if bits == 4:
        if q.shape[-1] % 2:
            raise ValueError("odd W4 row")
        q = (q[..., ::2] & 15) | (q[..., 1::2] << 4)
    return q, scale


def store(root, key, info, data, first, manifest, cpu=False):
    import torch
    name = key.removeprefix(BASE)
    dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
             "I64": torch.int64, "I32": torch.int32}[info["dtype"]]
    shape = info["shape"]
    rows = torch.frombuffer(data, dtype=dtype).view(-1, shape[-1])
    bits = 4 if ".mlp.experts." in name or name.startswith(SHARD) else 8
    mode = "wb" if first else "ab"
    if len(shape) == 1 or "conv1d" in name:
        bits = 0
        values = rows.long() if not rows.is_floating_point() else rows.float()
    else:
        values, scale = quantize((rows if cpu else rows.cuda()).float(), bits)
        with (root / (name + ".scale")).open(mode) as f:
            scale.cpu().numpy().tofile(f)
    with (root / name).open(mode) as f:
        values.cpu().numpy().tofile(f)
    manifest[name] = dict(shape=shape, bits=bits, dtype=info["dtype"])


def fetch_shard(root, file, names, pool, cpu=False):
    read = text_range if cpu else read_range
    manifest = {}
    size, = struct.unpack("<Q", read(file, 0, 8))
    header = json.loads(read(file, 8, size + 8))
    chunks = iter(plan(header, names))
    pending = deque()
    fetched = 0
    while True:
        while len(pending) < 6 and (batch := next(chunks, None)):
            start, end = batch[0][0], batch[-1][1]
            pending.append((batch, pool.submit(read, file, size + 8 + start, size + 8 + end)))
        if not pending:
            break
        batch, future = pending.popleft()
        view = memoryview(future.result())
        base = batch[0][0]
        for start, stop, key in batch:
            info = header[key]
            with DEVICE_SLOTS:
                store(root, key, info, view[start-base:stop-base], start == info["data_offsets"][0], manifest, cpu)
            fetched += stop - start
        del view, future
    return fetched, manifest


def prepare(root, cpu=False):
    if cpu:
        import torch
        if sys.platform != "linux":
            raise RuntimeError("CPU preparation requires Linux")
        torch.set_num_threads(1)  # shard parallelism already supplies the workers
        chip = "cpu"
    else:
        chip = gpu()
    started = time.monotonic()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    (root / "manifest.json").unlink(missing_ok=True)
    files = inventory(json.loads(metadata(CONFIG)), json.loads(metadata(INDEX)))
    metadata(REFERENCE)  # Require the reviewed source revision on the accelerator host too.
    (root / "tokenizer.json").write_bytes(metadata(TOKENIZER))
    tensors = {}
    total = 0
    # Each shard owns disjoint output files. Consume its windows in file
    # order while other shards continue independently. At most 72 windows
    # (4.5 GiB of response bodies) are queued across all shard workers.
    with ThreadPoolExecutor(max_workers=RANGE_WORKERS) as pool, ThreadPoolExecutor(max_workers=SHARD_WORKERS) as workers:
        pending = {workers.submit(fetch_shard, root, file, names, pool, cpu): file
                   for file, names in sorted(files.items(), reverse=True)}
        for future in as_completed(pending):
            file = pending[future]
            fetched, local = future.result()
            tensors.update(local)
            total += fetched
            print(file, "text_bytes", total, "elapsed_s", round(time.monotonic() - started), flush=True)
    if set(tensors) != {k.removeprefix(BASE) for names in files.values() for k in names}:
        raise ValueError("missing text tensors")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if peak >= 20_000_000_000:
        raise MemoryError("host RSS exceeded budget")
    manifest = dict(repo=REPO, revision=REVISION, transformers=SOURCE, gpu=chip, tensors=tensors,
                    shard_workers=SHARD_WORKERS, range_workers=RANGE_WORKERS,
                    text_bytes=total, prepare_s=time.monotonic() - started, prepare_peak_rss_bytes=peak)
    (root / "manifest.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_dir", type=Path)
    parser.add_argument("--cpu", action="store_true", help="quantize on the Linux host")
    args = parser.parse_args()
    prepare(args.private_dir, args.cpu)
