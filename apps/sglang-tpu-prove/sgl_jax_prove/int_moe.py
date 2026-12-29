"""Integer mixture-of-experts block: router gate, top-k, experts.

The decomposition follows SGLang-Jax (Apache-2.0, see THIRD_PARTY_NOTICES.md
in the application directory), commit b3e3e16b2d3f0281a9e23f547cd4382f4a166eb6:

* `python/sgl_jax/srt/layers/gate.py`: `GateLogit` (logits = hidden @ kernel)
  and `TopK` are `gate_logits` and `route` here.
* `python/sgl_jax/srt/layers/moe.py`: `EPMoE._permute`, `_gmm_compute` and
  `_unpermute`, and the `wi_0` / `wi_1` / `wo` names for the gate, up and down
  kernels, are `permute`, `gmm_compute` and `unpermute` in the active-only
  path here.
* `python/sgl_jax/srt/models/qwen3_5.py`: `Qwen3_5MoeBlock.__call__` (shared
  expert plus routed experts, returning the routing ids) is `moe_block`.

What differs from upstream. All arithmetic is W4A8 integer with the exact
semantics of the prover's reference in `sparkprove-zkml`: int4 kernels, int8
activations, int32 accumulators, rounded-shift requantisation and a table
SiLU. Kernels are stored output by input, [experts, out, in]. The router
emits raw int32 logits with no score function, and routing has no weights: a
token's output is the plain sum of its selected experts and the shared
expert, each requantised on its own. The gated path, which multiplies every
expert's input by its selection bit, has no upstream counterpart: it is the
formulation of the prover's public graph.
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import int_ops as ops

I32 = jnp.int32
I8 = jnp.int8

GATED = "gated"
ACTIVE = "active"
MODES = (GATED, ACTIVE)


def gate_logits(hidden, kernel):
    """Router gate. hidden [T, d], kernel [E, d] to int32 logits [T, E]."""
    # Some INT8 backends require the output width to be a multiple of 32.
    # Discard padding before top-k, so it cannot participate in routing.
    experts = kernel.shape[0]
    if experts % 32:
        kernel = jnp.pad(kernel, ((0, -experts % 32), (0, 0)))
    return ops.int_matmul(hidden, kernel)[..., :experts]


def route(router_logits, k):
    """Top-k routing. Returns topk_ids [T, k] and selection bits [T, k, E]."""
    return ops.top_k(router_logits, k)


def swiglu(gate_acc, up_acc, shift):
    """Requantise both accumulators, then rq(silu(gate) * up, 4)."""
    return ops.rq(ops.silu(ops.rq(gate_acc, shift)) * ops.rq(up_acc, shift), 4)


def dense_ffn(hidden, wi_0, wi_1, wo, shift):
    """One unrouted gate/up/down triplet: the shared expert of a MoE layer
    and the whole feed-forward of a dense layer. hidden [T, d] to [T, d]."""
    mid = swiglu(ops.int_matmul(hidden, wi_0), ops.int_matmul(hidden, wi_1), shift)
    return ops.rq(ops.int_matmul(mid, wo), shift)


def _gated_rank(hidden, bits, wi_0, wi_1, wo, shift):
    """Every expert sees bit * hidden, and the per-expert products are summed.

    hidden [T, d], bits [T, E] one-hot, kernels [E, f, d], [E, f, d], [E, d, f].
    """
    gate = jnp.transpose(bits)[:, :, None]
    x = (gate * hidden.astype(I8)[None]).astype(I8)
    g = jnp.sum(ops.batched_int_matmul(x, wi_0), axis=0, dtype=I32)
    u = jnp.sum(ops.batched_int_matmul(x, wi_1), axis=0, dtype=I32)
    mid = (gate * swiglu(g, u, shift).astype(I8)[None]).astype(I8)
    z = jnp.sum(ops.batched_int_matmul(mid, wo), axis=0, dtype=I32)
    return ops.rq(z, shift)


def experts_gated(hidden, topk_bits, wi_0, wi_1, wo, shift):
    """Gated execution. Returns the per-rank outputs [T, k, d]."""
    return jax.vmap(_gated_rank, in_axes=(None, 1, None, None, None, None), out_axes=1)(
        hidden, topk_bits, wi_0, wi_1, wo, shift
    )


def permute(topk_ids, num_experts):
    """Sort the T * k routed (token, rank) slots by expert, stably.

    Returns the slot order, the token of each sorted row, the expert of each
    sorted row and the number of rows per expert.
    """
    top_k = topk_ids.shape[1]
    flat = jnp.ravel(topk_ids)
    order = jnp.argsort(flat, stable=True).astype(I32)
    token_indices = order // top_k
    group_sizes = jnp.bincount(flat, length=num_experts).astype(I32)
    return order, token_indices, flat[order], group_sizes


def grouped_matmul(lhs, rhs, row_expert):
    """Row r of lhs [M, k] times its own expert's kernel rhs[row_expert[r]]
    ([E, m, k]), to int32 [M, m]. Only the M routed rows are multiplied."""
    kernels = jnp.take(rhs, row_expert, axis=0)
    return ops.batched_int_matmul(lhs[:, None, :], kernels)[:, 0, :]


def gmm_compute(hidden, token_indices, row_expert, wi_0, wi_1, wo, shift):
    """Gate and up products, SwiGLU, then the down product, on sorted rows."""
    x = jnp.take(hidden, token_indices, axis=0)
    mid = swiglu(
        grouped_matmul(x, wi_0, row_expert), grouped_matmul(x, wi_1, row_expert), shift
    )
    return ops.rq(grouped_matmul(mid, wo, row_expert), shift)


def unpermute(sorted_rows, order, top_k):
    """Undo `permute`: sorted rows [T * k, d] back to [T, k, d]."""
    slots = order.shape[0]
    inverse = jnp.zeros(slots, dtype=I32).at[order].set(jnp.arange(slots, dtype=I32))
    return jnp.take(sorted_rows, inverse, axis=0).reshape(slots // top_k, top_k, -1)


def experts_active(hidden, topk_ids, wi_0, wi_1, wo, shift):
    """Active-only execution. Returns the per-rank outputs [T, k, d]."""
    order, token_indices, row_expert, _ = permute(topk_ids, wi_0.shape[0])
    rows = gmm_compute(hidden, token_indices, row_expert, wi_0, wi_1, wo, shift)
    return unpermute(rows, order, topk_ids.shape[1])


def moe_block(hidden, layer, top_k, shift, mode):
    """One MoE feed-forward. hidden [T, d] is the normalised residual.

    `layer` holds `router` [E, d], the `shared` triplet and the stacked
    `experts` triplet. Returns the int32 update [T, d] (shared expert plus the
    top-k routed experts) and topk_ids [T, k].
    """
    shared_out = dense_ffn(hidden, *layer["shared"], shift)
    topk_ids, topk_bits = route(gate_logits(hidden, layer["router"]), top_k)
    if mode == GATED:
        ranked = experts_gated(hidden, topk_bits, *layer["experts"], shift)
    elif mode == ACTIVE:
        ranked = experts_active(hidden, topk_ids, *layer["experts"], shift)
    else:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    routed_out = jnp.sum(ranked, axis=1, dtype=I32)
    return routed_out + shared_out, topk_ids


def routing_counts(topk_ids, num_experts):
    """Count (token, expert) pairs for one layer. topk_ids [T, k] on the host.

    A pair is routed when the token selected the expert at some rank and
    skipped otherwise. `per_expert` is the number of tokens routed to each
    expert, the group sizes of `permute`.
    """
    ids = np.asarray(topk_ids)
    hit = np.zeros((ids.shape[0], num_experts), dtype=bool)
    hit[np.arange(ids.shape[0])[:, None], ids] = True
    routed = int(hit.sum())
    return {
        "tokens": int(ids.shape[0]),
        "experts": int(num_experts),
        "routed": routed,
        "skipped": int(hit.size) - routed,
        "per_expert": hit.sum(axis=0).astype(int).tolist(),
    }
