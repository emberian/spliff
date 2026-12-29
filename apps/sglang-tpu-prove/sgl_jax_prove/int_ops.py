"""Integer operators of the W4A8 engine.

Each function reproduces one operator of `src/positive_cone.rs` (and the
matrix product of `src/kernels.rs`) in the sibling `sparkprove-zkml`
application, in the i32 arithmetic that file uses. Nothing here touches a
float, and nothing needs 64-bit integers:

* matrix products are int8 by int8 accumulated in int32 (at most 1,024 terms
  of magnitude 8 * 128, so 2^20);
* RMSNorm keeps its sum of squares in int32 exactly as the reference does and
  finds the square-root bracket from the quotient `d 2^20 / s`, which is at
  most 2^20, so the candidate squares stay below 2^22.

Activations travel as int32 arrays whose values lie in [-128, 127] after
every `rq`. `int_matmul` casts them to int8 at the product.
"""
import jax
import jax.numpy as jnp

from . import tables

I32 = jnp.int32
I8 = jnp.int8
INT32_MIN = -(1 << 31)


def int_matmul(x, w):
    """x [..., n, k] by w [m, k] (output by input) to int32 [..., n, m]."""
    return jax.lax.dot_general(
        x.astype(I8),
        w.astype(I8),
        (((x.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=I32,
    )


def batched_int_matmul(x, w):
    """x [b, n, k] by w [b, m, k] to int32 [b, n, m], one product per b."""
    return jax.lax.dot_general(
        x.astype(I8),
        w.astype(I8),
        (((2,), (2,)), ((0,), (0,))),
        preferred_element_type=I32,
    )


def rq(x, shift):
    """Rounded shift, halves toward +infinity, then saturation to int8 range."""
    q = (x.astype(I32) + (1 << (shift - 1))) >> shift
    return jnp.clip(q, -128, 127)


def isqrt(q, bits=11):
    """floor(sqrt(q)) for 0 <= q < 4^bits, by fixing one result bit at a time."""
    q = q.astype(I32)
    root = jnp.zeros_like(q)
    for b in range(bits - 1, -1, -1):
        candidate = root | (1 << b)
        root = jnp.where(candidate * candidate <= q, candidate, root)
    return root


def rms_scale(x):
    """The 11-bit inverse norm a with a^2 s <= d 2^20 < (a + 1)^2 s, s = d + sum(x^2)."""
    d = x.shape[-1]
    x = x.astype(I32)
    s = d + jnp.sum(x * x, axis=-1, dtype=I32)
    return isqrt(jax.lax.div(jnp.full_like(s, d << 20), s))


def rms_norm(x):
    """x [..., d] to rq(a x, 6), a = floor(1024 / sqrt(1 + mean(x^2)))."""
    x = x.astype(I32)
    return rq(x * rms_scale(x)[..., None], 6)


def lut(x, table):
    """table[x + 128] for x in [-128, 127]."""
    return jnp.take(jnp.asarray(table, dtype=I32), x.astype(I32) + 128, axis=0)


def lut_bilinear(x, table):
    """The same lookup as the prover states it: with i = x + 128, a one-hot
    row selector for i / 16 and a one-hot column selector for i % 16 pick an
    entry of the 16 by 16 table through their bilinear product."""
    i = x.astype(I32) + 128
    lanes = jnp.arange(16, dtype=I32)
    row = ((i >> 4)[..., None] == lanes).astype(I32)
    col = ((i & 15)[..., None] == lanes).astype(I32)
    grid = jnp.asarray(table, dtype=I32).reshape(16, 16)
    return jnp.sum(jnp.sum(row[..., :, None] * grid, axis=-2, dtype=I32) * col, axis=-1, dtype=I32)


def silu(x):
    """round(16 v / (1 + e^-v)) at v = x / 16."""
    return lut(x, tables.SILU)


def exp(x):
    """max(1, round(4096 e^(v - 127/16))) at v = x / 16."""
    return lut(x, tables.EXP)


def softmax(scores, live):
    """floor(127 e_i / sum(e)) along the last axis over the entries marked
    live. Entries that are not live contribute nothing and get probability 0."""
    e = jnp.where(live, exp(scores), 0)
    z = jnp.sum(e, axis=-1, keepdims=True, dtype=I32)
    return jax.lax.div(127 * e, jnp.broadcast_to(z, e.shape))


def top_k(scores, k):
    """Top-k along the last axis: each rank takes the highest remaining score,
    a tie goes to the lowest index, and no index is taken twice.

    Returns ids [..., k] int32 and selection bits [..., k, n] int8, one-hot
    per rank. Scores must exceed INT32_MIN, which every int4 by int8 product
    sum does.
    """
    n = scores.shape[-1]
    if not 0 < k <= n:
        raise ValueError(f"top_k needs 0 < k <= {n}, got {k}")
    scores = scores.astype(I32)
    lanes = jnp.arange(n, dtype=I32)
    taken = jnp.zeros(scores.shape, dtype=bool)
    ids, bits = [], []
    for _ in range(k):
        win = jnp.argmax(jnp.where(taken, INT32_MIN, scores), axis=-1).astype(I32)
        chosen = win[..., None] == lanes
        taken = taken | chosen
        ids.append(win)
        bits.append(chosen.astype(I8))
    return jnp.stack(ids, axis=-1), jnp.stack(bits, axis=-2)


def argmax(logits):
    """Greedy choice along the last axis, a tie going to the lowest ID."""
    return jnp.argmax(logits.astype(I32), axis=-1).astype(I32)
