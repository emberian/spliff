"""Quantized text-only inference for the pinned Qwen4-35B-A3B revision.

The projections use signed integer dot products. Norms, nonlinearities, row
scales, the recurrent state and attention scores use FP32. No proof is emitted.
"""

import argparse
import json
import math
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from qwen4_trace import Trace, seed as projection_seed, challenges
from qwen4_checkpoint import PLE, REPO, REVISION, SHARD, SOURCE, gpu, quantize

PROMPT = (
    "The topic is the water cycle. Please finish the last sentence of this short science lesson "
    "in plain English. Every day, sunlight warms the oceans and turns some of the water into "
    "vapor. As this warm air rises, it cools."
)


def mapped(path, shape, dtype):
    elements = math.prod(shape)
    if path.stat().st_size != elements * dtype.itemsize:
        raise ValueError(f"bad tensor length for {path.name}")
    return torch.from_file(str(path), size=elements, dtype=dtype).reshape(shape)


class Checkpoint:
    trace = None
    challenge_key = None

    def __init__(self, root, cpu=False):
        self.cpu = cpu
        if cpu:
            if sys.platform != "linux":
                raise RuntimeError("CPU replay requires Linux")
            self.grouped_mm = grouped_cpu
            device = "cpu"
        else:
            gpu()
            from qwen4_experts import grouped_mm
            self.grouped_mm = grouped_mm
            device = "cuda"
        self.meta = json.loads((root / "manifest.json").read_text())
        tensors = self.meta["tensors"]
        if (self.meta["repo"], self.meta["revision"], self.meta["transformers"], len(tensors)) != (
                REPO, REVISION, SOURCE, 1102):
            raise ValueError("wrong checkpoint")
        self.weights = {}
        self.scales = {}
        self.used = set()
        self.check_products = False
        self.checked = 0
        self.tables = []
        self.dense_rings = []
        # Reserve space for the dense weights, two independent audits and
        # scratch buffers. Stream any remaining expert matrices on demand.
        self.expert_cache_bytes = 0
        cache_limit = 0 if cpu else max(0, torch.cuda.mem_get_info()[0] - (8 << 30))
        for name, desc in tensors.items():
            shape, bits = desc["shape"], desc["bits"]
            if bits == 0:
                dtype = torch.long if desc["dtype"].startswith("I") else torch.float32
                self.weights[name] = mapped(root / name, shape, dtype).to(device)
                continue
            packed = (*shape[:-1], shape[-1] // (2 if bits == 4 else 1))
            weight = mapped(root / name, packed, torch.int8)
            scale = mapped(root / (name + ".scale"), shape[:-1], torch.float32)
            if cpu or name.startswith(SHARD):
                self.weights[name], self.scales[name] = weight, scale
                continue
            if bits == 4:
                size = weight.nbytes + scale.nbytes
                if self.expert_cache_bytes + size > cache_limit:
                    self.weights[name], self.scales[name] = weight, scale
                    continue
                self.expert_cache_bytes += size
            self.weights[name], self.scales[name] = weight.cuda(), scale.cuda()
        for i in range(128):
            self.tables.append(self.get(SHARD + f"{i}.weight"))
        self.boundaries = [0]
        for q, _ in self.tables:
            self.boundaries.append(self.boundaries[-1] + len(q))

    def get(self, name):
        self.used.add(name)
        weight, scale = self.weights[name], self.scales.get(name)
        if not self.cpu and weight.device.type == "cpu" and ".mlp.experts." in name:
            return weight.cuda(), scale.cuda()
        return weight, scale

    def param(self, name):
        value, scale = self.get(name)
        if scale is not None:
            raise ValueError(f"missing dequantization of {name}")
        return value

    def project(self, x, name):
        weight, scale = self.get(name + ".weight")
        q, s = quantize(x, 8)
        n = len(weight)
        # CUDA int8 GEMM requires aligned columns, including for scalar gates.
        if n % 16:
            weight = F.pad(weight, (0, 0, 0, -n % 16))
        padded = F.pad(q, (0, 0, 0, -len(x) % 16))
        product = torch._int_mm(padded.contiguous(), weight.T)[:len(x), :n]
        if self.check_products:
            check_projection(q, weight[:n], product, self.challenge_key, name)
            self.checked += 1
            self.dense_rings.append(dense_input_rings(q))
        if self.trace is not None:
            self.trace.projection(name, q, s, product)
        return product.float() * scale * s

    def embed(self, ids):
        w, s = self.get("embed_tokens.weight")
        return w[ids].float() * s[ids, None]

    def ngrams(self, ids):
        indices = ngram_ids(ids, self.param(PLE + "layer_multipliers"),
                            self.param(PLE + "ngram_heads_vocab_sizes"),
                            self.param(PLE + "ngram_heads_offsets")).cpu().flatten()
        values = torch.empty(len(indices), 128)
        if indices.min() < 0 or indices.max() >= self.boundaries[-1]:
            raise ValueError("ngram index outside table")
        for i, (q, s) in enumerate(self.tables):
            use = (indices >= self.boundaries[i]) & (indices < self.boundaries[i + 1])
            if use.any():
                local = indices[use] - self.boundaries[i]
                data = q[local]
                values[use] = unpack(data).float() * s[local, None]
        return values.view(len(ids), 2048).to(ids.device)


def unpack(data):
    return torch.stack(((data << 4) >> 4, data >> 4), -1).flatten(-2)


def grouped_cpu(x, packed, offsets, tokens):
    """Run only the occupied intervals. Unpack one expert at a time."""
    n, rows, half = packed.shape
    edges = offsets.tolist()
    if (len(edges) != n + 1 or edges[0] != 0 or edges[-1] != len(x)
            or x.shape[1] != 2 * half or x.dtype != torch.int8 or packed.dtype != torch.int8):
        raise ValueError("invalid grouped product")
    out = torch.empty((len(x), rows), dtype=torch.int32)
    for e, (a, b) in enumerate(zip(edges, edges[1:])):
        if not 0 <= b - a <= tokens:
            raise ValueError("invalid expert interval")
        if b != a:
            out[a:b] = torch._int_mm(x[a:b].contiguous(), unpack(packed[e]).T)
    return out


def dense_input_rings(q):
    """64 token lanes per plane, four adjacent planes per 256-bit ring."""
    if q.dtype != torch.int8 or q.ndim != 2 or len(q) != 64:
        raise ValueError("expected 64 signed-byte activation rows")
    biased = q.to(torch.uint8) + 128
    zero = ((biased & 15) == 0).all(0).sum() + ((biased >> 4) == 0).all(0).sum()
    return 2 * q.shape[1], zero


def check_projection(x, weight, product, key, name):
    """Independent arithmetic check of y R^T = x (R W)^T, outside the proof.

    Split the vocabulary into chunks to avoid INT32 overflow in R W.
    The final sums are exact in FP64 even for 248320 * 2048 * 128**3.
    """
    n = weight.shape[0]
    if n * x.shape[1] * 128**3 >= 2**53:
        raise ValueError("projection exceeds exact integer range")
    lhs = x.new_zeros((len(x), 18), dtype=torch.float64)
    rw = x.new_zeros((18, x.shape[1]), dtype=torch.float64)
    for start in range(0, n, 16384):
        w = weight[start:start+16384]
        cols = len(w)
        padding = -cols % 16
        r = challenges(key, name, start, (32, cols + padding), x.device)
        block = F.pad(w, (0, 0, 0, padding)) if padding else w
        rw += torch._int_mm(r, block)[:18].double()
        lhs += product[:, start:start+cols].double() @ r[:18, :cols].double().T
    if not torch.equal(lhs, x.double() @ rw.T):
        raise ValueError("dense projection check failed")


def check_experts(model, x, packed, product, name):
    """Check every gated expert, independently unpacking its signed nibbles."""
    inputs = x.view(256, -1, x.shape[-1])
    outputs = product.view(256, -1, product.shape[-1])
    for start in range(0, 256, 8):
        batch = slice(start, start + 8)
        weights = unpack(packed[batch])
        r = challenges(model.challenge_key, name, start, (8, 32, weights.shape[1]), x.device)
        rw = torch.stack([torch._int_mm(a, b)[:18] for a, b in zip(r, weights)])
        lhs = torch.bmm(outputs[batch].double(), r[:, :18].double().transpose(1, 2))
        rhs = torch.bmm(inputs[batch].double(), rw.double().transpose(1, 2))
        if not torch.equal(lhs, rhs):
            raise ValueError(f"expert projection check failed at batch {start}")
    model.checked += 256


def ngram_ids(ids, mult, sizes, offsets):
    eos = 248044
    previous = F.pad(ids, (2, 0), value=eos)
    one = previous[1:-1]
    two = torch.where(one == eos, eos, previous[:-2])
    pairs = (ids * mult[0]) ^ (one * mult[1])
    triples = pairs ^ (two * mult[2])
    mixed = torch.stack([pairs, triples], dim=1).repeat_interleave(8, dim=1)
    return mixed.remainder(sizes) + offsets


def rms(x, w, direct=False):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (w if direct else 1.0 + w)


def mix(model, streams, prefix, final=False):
    normed = rms(streams, model.param(prefix + "hc_norm.weight").view(4, 2048))
    flat = normed.flatten(1)
    low = F.silu(model.project(flat, prefix + "input_mix_weight_down") / 4)
    gate = model.project(low, prefix + "input_mix_weight_up").sigmoid()
    hidden = (gate.view_as(streams) * normed).mean(1)
    if final:
        return hidden
    injection = 2 * (model.project(flat, prefix + "block_inject_weight") / 4).sigmoid()
    return hidden, injection.unsqueeze(-1)


def causal_conv(x, w, dilation=1):
    # Explicit taps keep the operation identical at every prefix length.
    pad = dilation * (w.shape[-1] - 1)
    xp = F.pad(x, (0, 0, pad, 0))
    return F.silu(sum(xp[j*dilation:j*dilation + len(x)] * w[:, 0, j] for j in range(w.shape[-1])))


def ple(model, streams, ids):
    prefix = "layers.1.ple."
    embeddings = model.ngrams(ids)

    def norm(x, name):
        return rms(x.view_as(streams), model.param(prefix + "norm_" + name + ".weight").view(4, 2048))

    keys = norm(model.project(embeddings, prefix + "key_proj"), "key")
    query = norm(streams, "query")
    score = (keys * query).sum(-1, keepdim=True) / math.sqrt(2048)
    gate = (score.abs().clamp_min(1e-6).sqrt() * score.sign()).sigmoid()
    values = gate * model.project(embeddings, prefix + "value_proj")[:, None]
    conv = causal_conv(norm(values, "conv").flatten(1), model.param(prefix + "conv1d.weight"), 3)
    return values + conv.view_as(streams)


def delta_rule(q, k, v, beta, decay):
    def normalize(z):
        z = z * torch.rsqrt(z.square().sum(-1, keepdim=True) + 1e-6)
        return z.repeat_interleave(2, dim=1)

    q = normalize(q) / math.sqrt(q.shape[-1])
    k = normalize(k)
    state = v.new_zeros((v.shape[1], k.shape[-1], v.shape[-1]))
    outputs = []
    for t in range(len(q)):
        state = state * decay[t, :, None, None]
        key = k[t, :, :, None]
        delta = (v[t] - (state * key).sum(1)) * beta[t, :, None]
        state = state + key * delta[:, None, :]
        outputs.append((state * q[t, :, :, None]).sum(1))
    return torch.stack(outputs)


def linear_attention(model, x, prefix):
    mixed = model.project(x, prefix + "in_proj_qkv")
    q, k, v = causal_conv(mixed, model.param(prefix + "conv1d.weight")).split((2048, 2048, 4096), -1)
    beta = model.project(x, prefix + "in_proj_b").sigmoid()
    dt = F.softplus(model.project(x, prefix + "in_proj_a") + model.param(prefix + "dt_bias"))
    decay = (-model.param(prefix + "A_log").exp() * dt).exp()
    out = delta_rule(q.view(-1, 16, 128), k.view(-1, 16, 128), v.view(-1, 32, 128), beta, decay)
    gate = model.project(x, prefix + "in_proj_z").sigmoid()
    gated = rms(out, model.param(prefix + "norm.weight"), direct=True).flatten(1) * gate
    return model.project(gated, prefix + "out_proj")


def rope(x, stride=1):
    freq = 10000000.0 ** (-torch.arange(32, device=x.device, dtype=torch.float32) / 32)
    angle = torch.arange(len(x), device=x.device)[:, None, None] * stride * freq
    c, s = angle.cos(), angle.sin()
    a, b, rest = x.split((32, 32, x.shape[-1] - 64), dim=-1)
    return torch.cat((a*c - b*s, a*s + b*c, rest), dim=-1)


def index_mask(model, x, prefix):
    q, k = model.project(x, prefix + "index_qk_proj").split((512, 128), -1)
    q = rope(rms(q.view(-1, 4, 128), model.param(prefix + "q_layernorm.weight")))
    groups = len(x) // 4
    k = k[:groups * 4].reshape(groups, 4, 128).mean(1)
    k = rope(rms(k, model.param(prefix + "k_layernorm.weight"))[:, None], stride=4)
    scores = (q @ k[:, 0].T).relu().sum(1) / math.sqrt(128)
    return select_groups(scores, len(x), 2048)


def select_groups(scores, length, budget):
    pos = torch.arange(length, device=scores.device)
    complete = (pos[:, None] + 1) // 4
    valid = torch.arange(scores.shape[-1], device=scores.device) < complete
    scores = scores.masked_fill(~valid, -torch.inf)
    indices = scores.topk(min(scores.shape[-1], budget // 4), -1).indices
    chosen = torch.zeros_like(valid).scatter_(1, indices, True) & valid
    blocks = F.pad(chosen, (0, 1)).repeat_interleave(4, dim=1)[:, :length]
    tail = (pos // 4 == complete) & (pos <= pos[:, None])
    return blocks | tail


def attention(model, x, prefix):
    q, gate = model.project(x, prefix + "q_proj").view(-1, 16, 512).chunk(2, -1)
    k = model.project(x, prefix + "k_proj").view(-1, 2, 256)
    v = model.project(x, prefix + "v_proj").view(-1, 2, 256)
    q = rope(rms(q, model.param(prefix + "q_norm.weight")))
    k = rope(rms(k, model.param(prefix + "k_norm.weight")))
    visible = index_mask(model, x, prefix + "indexer.")
    scores = torch.einsum("thd,shd->hts", q, k.repeat_interleave(8, 1)) / 16
    probs = scores.masked_fill(~visible, -torch.inf).softmax(-1)
    out = torch.einsum("hts,shd->thd", probs, v.repeat_interleave(8, 1))
    return model.project((out * gate.sigmoid()).flatten(1), prefix + "o_proj")


def routes(ids, gated):
    """Return row order (expert-major), prefix sums, and selected output locations."""
    t, k = ids.shape
    device = ids.device
    if gated:
        offsets = torch.arange(257, device=device) * t
        order = torch.arange(t, device=device).repeat(256)
        expert = torch.arange(256, device=device).repeat_interleave(t)
        selected = ids * t + torch.arange(t, device=device)[:, None]
        enabled = torch.zeros(t * 256, device=device, dtype=torch.bool)
        enabled[selected] = True
    else:
        expert, sorted_rows = ids.flatten().sort(stable=True)
        offsets = torch.searchsorted(expert, torch.arange(257, device=device))
        order = sorted_rows // k
        selected = sorted_rows.argsort().view(t, k)
        enabled = torch.ones(t * k, device=device, dtype=torch.bool)
    return expert, order, enabled, offsets, selected


def moe(model, x, prefix, gated, audit):
    probs = model.project(x, prefix + "gate").softmax(-1)
    ids = probs.argsort(dim=-1, descending=True, stable=True)[:, :8]
    coeff = probs.gather(1, ids)
    coeff = coeff / coeff.sum(-1, keepdim=True)
    expert, order, enabled, offsets, selected = routes(ids, gated)
    q, scale = quantize(x, 8)
    routed = q[order] * enabled[:, None]
    w, s = model.get(prefix + "experts.gate_up_proj")
    gate_up = model.grouped_mm(routed, w, offsets, len(x))
    if gated and model.check_products:
        check_experts(model, routed, w, gate_up, prefix + "experts.gate_up_proj")
    if model.trace is not None:
        model.trace.record(prefix + "router", probs, ids.to(torch.uint8))
        model.trace.projection(prefix + "experts.gate_up_proj", routed[selected], scale, gate_up[selected])
    gate, up = (gate_up.float() * s[expert] * scale[order]).chunk(2, -1)
    down_in, down_scale = quantize(F.silu(gate) * up, 8)
    w, s = model.get(prefix + "experts.down_proj")
    down = model.grouped_mm(down_in, w, offsets, len(x))
    if gated and model.check_products:
        check_experts(model, down_in, w, down, prefix + "experts.down_proj")
    if model.trace is not None:
        model.trace.projection(prefix + "experts.down_proj", down_in[selected], down_scale[selected], down[selected])
    selected_values = down[selected].float() * s[ids] * down_scale[selected]
    if audit is not None:
        audit["ids"] = ids
        audit["probs"] = probs
        audit["gate_up_input"] = routed[selected]
        audit["gate_up"] = gate_up[selected]
        audit["down"] = down[selected]
        audit["down_input"] = down_in[selected]
        if gated:
            # The logical v is already gated. Offset by 128 * selector as
            # in routed.rs, and count whole rings rather than nonzero bits.
            removed = ~enabled
            audit["inactive_nonzero"] = torch.stack([
                ((z != 0).any(-1) & removed).sum() for z in (routed, gate_up, down_in, down)])
            def live(q):
                packed = q.to(torch.uint8) + enabled[:, None].to(torch.uint8) * 128
                return packed.view(len(q), -1, 32).any(-1).bool()
            live_in, live_down = live(routed), live(down_in)
            audit["counts"] = torch.stack([
                removed.sum(), (live_in.any(-1) | live_down.any(-1)).sum(),
                2 * live_in.sum() + live_down.sum()])
    shared = prefix + "shared_expert."
    gate = F.silu(model.project(x, shared + "gate_proj"))
    update = model.project(gate * model.project(x, shared + "up_proj"), shared + "down_proj")
    shared_update = model.project(x, prefix + "shared_expert_gate").sigmoid() * update
    return (selected_values * coeff.unsqueeze(-1)).sum(1) + shared_update


def forward(model, ids, gated=False, audit=None):
    streams = model.embed(ids)[:, None].repeat(1, 4, 1)
    for i in range(40):
        prefix = f"layers.{i}."
        if i == 1:
            streams = streams + ple(model, streams, ids)
        x, injection = mix(model, streams, prefix + "attn_hyper_connection.")
        if i % 4 == 3:
            y = attention(model, x, prefix + "self_attn.")
        else:
            y = linear_attention(model, x, prefix + "linear_attn.")
        streams = streams + y[:, None] * injection
        x, injection = mix(model, streams, prefix + "mlp_hyper_connection.")
        record = {} if audit is not None else None
        y = moe(model, x, prefix + "mlp.", gated, record)
        streams = streams + y[:, None] * injection
        if model.trace is not None:
            model.trace.record(prefix + "streams", streams)
        if record is not None:
            record["streams"] = streams
            audit.append(record)
    final = mix(model, streams, "hyper_connection_mixer.", final=True)
    logits = model.project(final, "lm_head")
    if model.trace is not None:
        model.trace.record("scores", logits[47:63])
    return logits


def check_modes(active, gated, logits, other):
    if len(active) != 40 or len(gated) != 40 or logits.shape != (64, 248320):
        raise ValueError("incomplete comparison")
    if not logits.isfinite().all() or not torch.equal(logits.view(torch.int32), other.view(torch.int32)):
        raise ValueError("invalid or different logits")
    for i, (left, right) in enumerate(zip(active, gated)):
        for name in ("ids", "probs", "gate_up_input", "gate_up", "down", "down_input", "streams"):
            if not torch.equal(left[name].view(torch.uint8), right[name].view(torch.uint8)):
                raise ValueError(f"mode mismatch in layer {i} {name}")
        if right["inactive_nonzero"].any():
            raise ValueError(f"inactive expert contribution in layer {i}")
    skipped, live, rings = torch.stack([row["counts"] for row in gated]).sum(0).tolist()
    blocks = 40 * 64 * 256
    groups = blocks * (2 * 2048 + 512) // 32
    if skipped != blocks - 40 * 64 * 8 or live != blocks - skipped or rings > groups:
        raise ValueError("route accounting mismatch")
    return dict(blocks=blocks, unselected=skipped, unselected_percent=100 * skipped / blocks,
                active=live, live_rings=rings, group_rings=groups, group_skip_percent=100 * (1 - rings/groups),
                rank_rings=groups * 8, rank_skip_percent=100 * (1 - rings/(groups * 8)))


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def prompt_tokens(tok):
    ids = tok.encode(PROMPT, add_special_tokens=False).ids
    text = tok.decode(ids, skip_special_tokens=False)
    if len(ids) != 48 or tok.encode(text, add_special_tokens=False).ids != ids:
        raise ValueError("tokenizer did not round-trip the 48-token prompt")
    return text, ids


def check_choices(binary, audit, logits, generated, witness=None):
    """Send the actual private decision rows to the local Rust process only."""
    data = bytearray(b"Q4CHOICE")
    for row in audit:
        probs = row["probs"].cpu().numpy().astype("<f4", copy=False)
        ranks = row["ids"].to(torch.uint8).cpu().numpy()
        for p, rank in zip(probs, ranks, strict=True):
            data.extend(p.tobytes())
            data.extend(rank.tobytes())
    for scores, winner in zip(logits[47:63].cpu().numpy(), generated, strict=True):
        data.extend(scores.astype("<f4", copy=False).tobytes())
        data.extend(struct.pack("<I", winner))
    cmd = [binary, "qwen4-check-choices"]
    if witness is not None:
        cmd.append(witness)
    return json.loads(subprocess.check_output(cmd, input=data))


def request_bytes(prompt, generated):
    return struct.pack("<8sI48II16I", b"SPREQ001", 48, *prompt, 16, *generated)


@torch.inference_mode()
def benchmark(root, binary=None, trace_dir=None, public_model=None):
    chip = gpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Checkpoint(root)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    prompt, seed = prompt_tokens(tok)
    tokens = torch.tensor(seed, device="cuda")
    print("Loaded checkpoint", flush=True, file=sys.stderr)
    forward(model, tokens)  # Warm dense and active kernels before timing.

    def decode():
        prefix = tokens
        for _ in range(16):
            logits = forward(model, prefix)
            prefix = torch.cat([prefix, logits[-1].argmax().view(1)])
        return prefix

    ids, decode_ms = timed(decode)
    print("Decoded", repr(tok.decode(ids.tolist(), skip_special_tokens=False)), flush=True, file=sys.stderr)
    # The last generated token is also evaluated, for exactly 64 layer inputs.
    logits, forward_ms = timed(lambda: forward(model, ids))
    if not torch.equal(logits[47:63].argmax(-1), ids[48:]):
        raise ValueError("greedy transcript and causal packet disagree")
    active, gated = [], []
    generated = ids[48:].tolist()
    commitment = None
    if trace_dir is None:
        a = forward(model, ids, audit=active)
    else:
        from qwen4_run import commit
        trace_dir.mkdir(mode=0o700)
        with (trace_dir / "projections").open("xb") as f:
            model.trace = Trace(f)
            a = forward(model, ids, audit=active)
            digest = model.trace.state.digest()
        check_choices(binary, active, a, generated, trace_dir / "choices")
        torch.cuda.empty_cache()
        dest = trace_dir / "key"
        commitment = commit(binary, trace_dir, dest, packed=True, trace=True)
        model.challenge_key = projection_seed(public_model.read_bytes(), request_bytes(seed, generated),
                                              (dest / "trace.root").read_bytes())
        model.trace = Trace()
    if not torch.equal(logits.view(torch.int32), a.view(torch.int32)):
        raise ValueError("audit differs from timed inference")
    model.check_products = True
    b, gated_ms = timed(lambda: forward(model, ids, gated=True, audit=gated))
    counts = check_modes(active, gated, a, b)
    if commitment is not None:
        if digest != model.trace.state.digest():
            raise ValueError("committed projection trace differs from gated execution")
        commitment["gated_trace_matched"] = True
    dense = sum(n for n, _ in model.dense_rings)
    zeros = torch.stack([z for _, z in model.dense_rings]).sum().item()
    total = dense + counts["group_rings"]
    skipped = zeros + counts["group_rings"] - counts["live_rings"]
    projection_inputs = dict(dense_rings=dense, dense_zero_rings=zeros, rings=total,
                             zero_rings=skipped, skip_percent=100 * skipped / total)
    if model.used != set(model.weights):
        raise ValueError("unused tensor")
    choices = check_choices(binary, gated, b, generated) if binary else None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if peak >= 20_000_000_000:
        raise MemoryError("host RSS exceeded budget")
    return dict(repo=REPO, revision=REVISION, transformers=SOURCE, gpu=chip, torch=str(torch.__version__),
                layers=40, prompt=prompt, prompt_ids=seed, generated_ids=generated,
                generated=tok.decode(generated, skip_special_tokens=False), modes_equal=True,
                decode_16_ms=decode_ms, native_64_token_forward_ms=forward_ms, routing=counts,
                gated_with_checks_ms=gated_ms, projection_inputs=projection_inputs,
                text_bytes=model.meta["text_bytes"], prepare_s=model.meta["prepare_s"],
                prepare_peak_rss_bytes=model.meta["prepare_peak_rss_bytes"],
                forward_peak_rss_bytes=peak, expert_cache_bytes=model.expert_cache_bytes,
                peak_rss_bytes=max(peak, model.meta["prepare_peak_rss_bytes"]),
                peak_device_allocated_bytes=torch.cuda.max_memory_allocated(),
                arithmetic_checks=dict(rows=18, matrices=model.checked, tied_to_commitment=False),
                private_choice_checks=choices, private_activation_commitment=commitment, proof=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_dir", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--bin", type=Path, help="also evaluate the private choice equations")
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.trace_dir is not None and (not args.bin or not args.model):
        parser.error("--trace-dir needs --bin and --model")
    summary = benchmark(args.private_dir, args.bin, args.trace_dir, args.model)
    with (args.summary.parent / "qwen4_35b_64tok.req").open("xb") as request:
        request.write(request_bytes(summary["prompt_ids"], summary["generated_ids"]))
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
