"""Runs bench/real_layer_bench.py on a small fabricated checkpoint directory.

    python -B tests/test_real_layer_bench.py NEW_SCRATCH_DIR
"""

import json
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


def main():
    scratch = sys.argv[1]
    os.makedirs(scratch)
    rng = np.random.default_rng(3)
    experts, d, f, layer = 16, 64, 32, 5
    prefix = f"model.language_model.layers.{layer}.mlp."
    tensors = {
        "gate.weight": (experts, d),
        "shared_expert.gate_proj.weight": (f, d),
        "shared_expert.up_proj.weight": (f, d),
        "shared_expert.down_proj.weight": (d, f),
        "experts.gate_up_proj": (experts, d, 2 * f),
        "experts.down_proj": (experts, f, d),
    }
    header, blobs, offset = {}, [], 0
    for name, shape in tensors.items():
        blob = bf16(rng.normal(0, 0.05, shape))
        header[prefix + name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    encoded = json.dumps(header).encode()
    with open(os.path.join(scratch, "part.safetensors"), "wb") as fh:
        fh.write(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))
    with open(os.path.join(scratch, "model.safetensors.index.json"), "w") as fh:
        json.dump({"weight_map": {k: "part.safetensors" for k in header}}, fh)
    out = os.path.join(scratch, "out.json")
    subprocess.run(
        [sys.executable, "-B", os.path.join(HERE, "..", "bench", "real_layer_bench.py"), scratch, str(layer), out,
         "--top-k", "2", "--tokens", "8", "--commit-rings", "128", "--commit-batch", "64", "--key-rings", "16"],
        check=True, stdout=subprocess.DEVNULL,
    )
    result = json.load(open(out))
    assert result["experts"] == experts and result["hidden"] == d and result["expert_width"] == f
    assert result["int4_weights"] == experts * d + 3 * f * d + experts * 3 * f * d
    assert result["moe_block"]["modes_equal"] and result["moe_block"]["routed_pairs"] == 16
    assert result["bit_planes"]["rings"] == sum((n * 4) // 256 for n in [experts * d, f * d, f * d, d * f] + [f * d] * (2 * experts) + [d * f] * experts)
    print("PASS real-layer benchmark on a fabricated checkpoint:", result["bit_planes"], result["commit"]["measured_rings"])


if __name__ == "__main__":
    main()
