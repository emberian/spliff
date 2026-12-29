"""Integer W4A8 transformer: layout, INT4 weight files and greedy decoding.

The layer loop has the shape of SGLang-Jax's `QWen3MoeDecoderLayer` and
`QWen3MoeModel` (`python/sgl_jax/srt/models/qwen3_moe.py`, Apache-2.0, see
THIRD_PARTY_NOTICES.md): embed, then per layer norm, attention, residual,
norm, feed-forward, residual, then a final norm and the vocabulary
projection. Every value and every operator is the integer one of
`src/moe_transformer.rs` in the sibling `sparkprove-zkml` application, whose
native run this engine reproduces token for token:

* matrices in `Model::new` order: embedding, then per layer Q, K, V, O, a
  router and `1 + experts` gate/up/down triplets of width d on odd layers or
  one triplet of width 2d on even layers, then the vocabulary projection;
* grouped-query causal attention over an int8 KV cache, with no position
  encoding and no score scaling other than the eight-bit shift;
* a prompt is one prefill chunk, and each further output is a one-token chunk.
"""
import dataclasses
import functools
import struct
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import int_moe as moe
from . import int_ops as ops

I32 = jnp.int32
I8 = jnp.int8
MAGIC = b"SPINT4-3"


@dataclasses.dataclass(frozen=True)
class Shape:
    layers: int
    d: int
    heads: int
    groups: int
    experts: int
    k: int
    vocab: int

    @property
    def head_dim(self):
        return self.d // self.heads

    @property
    def kv_dim(self):
        return self.head_dim * self.groups

    @property
    def shift(self):
        """Requantisation shift of every weight projection."""
        return 7 if self.d >= 256 else 5

    def is_moe(self, layer):
        return layer % 2 == 1

    def matrices(self):
        """(name, rows, width) of every matrix, in weight-file order."""
        d, kv = self.d, self.kv_dim
        out = [("embed", self.vocab, d)]
        for layer in range(self.layers):
            at = f"layers.{layer}"
            out += [(f"{at}.q", d, d), (f"{at}.k", kv, d), (f"{at}.v", kv, d), (f"{at}.o", d, d)]
            banks = ["shared"]
            f = 2 * d
            if self.is_moe(layer):
                out.append((f"{at}.router", self.experts, d))
                banks += [f"experts.{e}" for e in range(self.experts)]
                f = d
            for bank in banks:
                out += [
                    (f"{at}.{bank}.wi_0", f, d),
                    (f"{at}.{bank}.wi_1", f, d),
                    (f"{at}.{bank}.wo", d, f),
                ]
        out.append(("head", self.vocab, d))
        return out

    def weight_count(self):
        return sum(rows * width for _, rows, width in self.matrices())

    def weight_bytes(self):
        return sum(rows * width // 2 for _, rows, width in self.matrices())

    def valid(self):
        """The dimensions the reference accepts (`Shape::valid`). Its 22-bit
        product accumulator holds 8 * 128 * 2d only up to d = 512."""
        return (
            1 <= self.layers <= 64
            and 16 <= self.d <= 512
            and self.d & (self.d - 1) == 0
            and self.heads >= 1
            and self.d % self.heads == 0
            and self.groups >= 1
            and self.heads % self.groups == 0
            and 1 <= self.experts <= 1024
            and 1 <= self.k <= self.experts
            and 2 <= self.vocab <= 1 << 20
        )

    def spec(self):
        """The `layers,d,heads,groups,experts,k,vocab` form the reference's `setup` reads."""
        return ",".join(str(v) for v in dataclasses.astuple(self))

    @classmethod
    def parse(cls, text):
        """`small`, `matched`, or `layers,d,heads,groups,experts,k,vocab`."""
        if text in SHAPES:
            return SHAPES[text]
        try:
            shape = cls(*(int(v) for v in text.split(",")))
        except (TypeError, ValueError):
            shape = None
        if shape is None or not shape.valid():
            raise ValueError(f"expected one of {sorted(SHAPES)} or seven valid dimensions, got {text!r}")
        return shape

    @classmethod
    def from_model_file(cls, path):
        """Read the dimensions at the head of a prover key's `model` file."""
        head = Path(path).read_bytes()[: len(MAGIC) + 28]
        if len(head) != len(MAGIC) + 28 or not head.startswith(MAGIC):
            raise ValueError(f"{path}: not a {MAGIC.decode()} model file")
        shape = cls(*struct.unpack("<7I", head[len(MAGIC):]))
        if not shape.valid():
            raise ValueError(f"{path}: dimensions {shape.spec()} are out of range")
        return shape


SHAPES = {
    "small": Shape(layers=2, d=16, heads=2, groups=1, experts=4, k=2, vocab=32),
    "matched": Shape(layers=8, d=512, heads=4, groups=2, experts=4, k=1, vocab=512),
}


def decode_int4(packed):
    """Two signed two's-complement nibbles per byte, low nibble first."""
    raw = np.frombuffer(packed, dtype=np.uint8)
    out = np.empty(2 * raw.size, dtype=np.int8)
    out[0::2] = ((raw & 15) ^ 8).astype(np.int8) - 8
    out[1::2] = raw.view(np.int8) >> 4
    return out


def encode_int4(values):
    """Inverse of `decode_int4` for an even number of values in [-8, 7]."""
    values = np.asarray(values)
    if values.size % 2 or values.min() < -8 or values.max() > 7:
        raise ValueError("expected an even number of INT4 values")
    nibbles = values.astype(np.int8).view(np.uint8).reshape(-1, 2) & 15
    return (nibbles[:, 0] | (nibbles[:, 1] << 4)).astype(np.uint8).tobytes()


def params_from_nibbles(nibbles, shape):
    """Split a flat row-major INT4 array into the engine's parameter tree.

    Expert triplets are stacked to [experts, out, in], the layout
    `int_moe` reads.
    """
    nibbles = np.asarray(nibbles, dtype=np.int8)
    if nibbles.size != shape.weight_count():
        raise ValueError(f"expected {shape.weight_count()} weights, got {nibbles.size}")
    flat, at = {}, 0
    for name, rows, width in shape.matrices():
        flat[name] = nibbles[at : at + rows * width].reshape(rows, width)
        at += rows * width

    def triplet(prefix):
        return tuple(flat[f"{prefix}.{part}"] for part in ("wi_0", "wi_1", "wo"))

    layers = []
    for index in range(shape.layers):
        at = f"layers.{index}"
        layer = {name: flat[f"{at}.{name}"] for name in ("q", "k", "v", "o")}
        layer["shared"] = triplet(f"{at}.shared")
        if shape.is_moe(index):
            layer["router"] = flat[f"{at}.router"]
            banks = [triplet(f"{at}.experts.{e}") for e in range(shape.experts)]
            layer["experts"] = tuple(np.stack(part) for part in zip(*banks))
        layers.append(layer)
    tree = {"embed": flat["embed"], "layers": layers, "head": flat["head"]}
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=I8), tree)


def load_weights(path, shape, allow_trailing=True):
    """Read an INT4 weight file. A prover key's `private` file starts with
    the weights and continues with prover state, which `allow_trailing` skips."""
    need = shape.weight_bytes()
    with open(path, "rb") as stream:
        packed = stream.read(need + 1)
    if len(packed) < need or (len(packed) > need and not allow_trailing):
        raise ValueError(f"{path}: expected {need} weight bytes")
    return params_from_nibbles(decode_int4(packed[:need]), shape)


def attention(layer, hidden, cache, start, shape):
    """Causal grouped-query attention for a chunk of T tokens at positions
    start .. start + T - 1. The cache holds [L, kv] keys and values. Returns
    the output projection [T, d] and the updated cache."""
    tokens, length = hidden.shape[0], cache[0].shape[0]
    heads, groups, head_dim, shift = shape.heads, shape.groups, shape.head_dim, shape.shift
    q = ops.rq(ops.int_matmul(hidden, layer["q"]), shift)
    key = ops.rq(ops.int_matmul(hidden, layer["k"]), shift)
    value = ops.rq(ops.int_matmul(hidden, layer["v"]), shift)
    at = jnp.stack([start.astype(I32), jnp.zeros((), I32)])
    keys = jax.lax.dynamic_update_slice(cache[0], key.astype(I8), at)
    values = jax.lax.dynamic_update_slice(cache[1], value.astype(I8), at)

    # Query head h reads KV head h * groups / heads.
    group_of_head = np.arange(heads) * groups // heads

    def by_head(cached):
        grouped = cached.reshape(length, groups, head_dim)
        return jnp.transpose(jnp.take(grouped, group_of_head, axis=1), (1, 0, 2))

    q_heads = jnp.transpose(q.reshape(tokens, heads, head_dim), (1, 0, 2))
    scores = ops.rq(ops.batched_int_matmul(q_heads, by_head(keys)), 8)
    position = start + jnp.arange(tokens, dtype=I32)
    live = jnp.arange(length, dtype=I32)[None, :] <= position[:, None]
    p = ops.softmax(scores, live[None])
    context = ops.batched_int_matmul(p, jnp.transpose(by_head(values), (0, 2, 1)))
    context = jnp.transpose(ops.rq(context, 7), (1, 0, 2)).reshape(tokens, shape.d)
    return ops.rq(ops.int_matmul(context, layer["o"]), shift), (keys, values)


def forward_chunk(params, tokens, cache, start, valid, *, shape, mode):
    """Run T tokens at positions start .. start + T - 1 through every layer.

    Only the first `valid` tokens are real. Attention is causal, so padding
    after them cannot reach them, and the cache rows padding writes are
    rewritten before any later position reads them.

    Returns the greedy next ID after token `valid - 1`, its logits [vocab],
    the updated cache and the routing ids [T, k] of each MoE layer.
    """
    x = jnp.take(params["embed"], tokens, axis=0).astype(I32)
    new_cache, routing = [], []
    for index, layer in enumerate(params["layers"]):
        update, layer_cache = attention(layer, ops.rms_norm(x), cache[index], start, shape)
        new_cache.append(layer_cache)
        x = x + update
        hidden = ops.rms_norm(x)
        if shape.is_moe(index):
            update, topk_ids = moe.moe_block(hidden, layer, shape.k, shape.shift, mode)
            routing.append(topk_ids)
        else:
            update = moe.dense_ffn(hidden, *layer["shared"], shape.shift)
        x = x + update
    last = ops.rms_norm(jnp.take(x, valid - 1, axis=0))
    logits = ops.int_matmul(last[None], params["head"])[0]
    return ops.argmax(logits), logits, new_cache, routing


@functools.lru_cache(maxsize=None)
def _compiled(shape, mode):
    # Engines of one shape and mode share compiled programs: weights are arguments.
    return jax.jit(functools.partial(forward_chunk, shape=shape, mode=mode))


@dataclasses.dataclass
class Run:
    tokens: list  # greedy output IDs, one per step
    logits: np.ndarray  # int32 [steps, vocab]
    routing: list  # per MoE layer, int32 [prompt + steps - 1, k]


class IntEngine:
    """Greedy decoding with one of the two MoE execution modes."""

    def __init__(self, shape, params, mode=moe.ACTIVE):
        if mode not in moe.MODES:
            raise ValueError(f"mode must be one of {moe.MODES}, got {mode!r}")
        self.shape, self.params, self.mode = shape, params, mode
        self._chunk = _compiled(shape, mode)

    @classmethod
    def from_key_dir(cls, key_dir, mode=moe.ACTIVE):
        """Open a prover key directory: dimensions from `model`, weights from `private`."""
        key_dir = Path(key_dir)
        shape = Shape.from_model_file(key_dir / "model")
        return cls(shape, load_weights(key_dir / "private", shape), mode)

    def _decode(self, prompt_ids, steps, pad_prompt_to, max_len):
        prompt = [int(t) for t in prompt_ids]
        if not prompt or steps < 1 or any(not 0 <= t < self.shape.vocab for t in prompt):
            raise ValueError("invalid prompt or decode length")
        chunk = max(len(prompt), pad_prompt_to or 0)
        length = max(chunk, len(prompt) + steps - 1, max_len or 0)
        cache = [
            (jnp.zeros((length, self.shape.kv_dim), I8), jnp.zeros((length, self.shape.kv_dim), I8))
            for _ in range(self.shape.layers)
        ]
        tokens = jnp.asarray(prompt + [0] * (chunk - len(prompt)), dtype=I32)
        start, valid = 0, len(prompt)
        ids, logits, routing = [], [], []
        for _ in range(steps):
            next_id, step_logits, cache, topk = self._chunk(
                self.params, tokens, cache, jnp.asarray(start, I32), jnp.asarray(valid, I32)
            )
            ids.append(next_id)
            logits.append(step_logits)
            routing.append([ids_[:valid] for ids_ in topk])
            start, valid, tokens = start + valid, 1, next_id[None]
        return ids, logits, routing

    def run(self, prompt_ids, steps, pad_prompt_to=None, max_len=None):
        """Decode `steps` tokens and keep the logits and routing decisions.

        `pad_prompt_to` pads the prefill chunk and `max_len` sizes the KV
        cache, so that different prompts can share one compiled program.
        Neither changes any output.
        """
        ids, logits, routing = self._decode(prompt_ids, steps, pad_prompt_to, max_len)
        per_layer = [
            np.concatenate([np.asarray(step[i]) for step in routing])
            for i in range(len(routing[0]))
        ]
        return Run([int(i) for i in ids], np.stack([np.asarray(v) for v in logits]), per_layer)

    def generate(self, prompt_ids, steps, pad_prompt_to=None, max_len=None):
        """Greedy decode: the `steps` token IDs that follow the prompt."""
        ids, _, _ = self._decode(prompt_ids, steps, pad_prompt_to, max_len)
        return [int(i) for i in ids]

    def routing_report(self, run):
        """How many (token, expert) pairs a run routed and how many it skipped.

        Counts cover every token position the run processed in each MoE
        layer. The active-only mode multiplies exactly the routed pairs. The
        gated mode multiplies all of them, the skipped ones with a zero input.
        """
        layers = [moe.routing_counts(ids, self.shape.experts) for ids in run.routing]
        return {
            "layers": layers,
            "routed": sum(c["routed"] for c in layers),
            "skipped": sum(c["skipped"] for c in layers),
        }

    def time_generate(self, prompt_ids, steps, repeats=7, pad_prompt_to=None, max_len=None):
        """Wall time of `generate` in milliseconds.

        The first call compiles and is reported apart. `warm_ms` holds the
        following `repeats` calls, each timed through the last output ID
        arriving on the host, and `median_ms` is their median.
        """

        def once():
            began = time.perf_counter()
            out = self.generate(prompt_ids, steps, pad_prompt_to, max_len)
            return out, (time.perf_counter() - began) * 1e3

        tokens, first = once()
        warm = []
        for _ in range(repeats):
            again, elapsed = once()
            if again != tokens:
                raise RuntimeError("generate is not deterministic")
            warm.append(elapsed)
        return {
            "tokens": tokens,
            "first_call_ms": first,
            "warm_ms": warm,
            "median_ms": float(np.median(warm)),
        }
