"""Stage-1 prover kernels as INT8 matrix products.

The prover commits to packed bit planes (INT4 weight planes, activation
planes). Five of its kernels use integer products, so each is
an exact `int8 x int8 -> int32` product:

* ring commitment: every live 256-bit ring times its key ring in
  Z[X]/(X^256+1), with the 61-bit key split into eight signed byte limbs;
* outer root blocks and digit columns with balanced radix-255 inputs;
* Gram matrix of 64 super-columns;
* signed negacyclic folding of groups of up to 32 columns;
* Bin1: a ternary projection of every column.

Each dot accumulates in int32. A compiled scan combines tiles in int64. Reduction modulo the commitment prime happens on the host after the
limbs are recombined. All-zero rings are never sent to the commitment kernel.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

D = 256
RANK = 7
LIMBS = 8
CHANNELS = RANK * LIMBS
# metal.rs commits at most 128 columns per call.
MAX_COLUMNS = 128


def int8_matmul(a, b):
    """Batched [p, m, k] @ [p, k, n] with int8 operands and an int32 result."""
    return lax.dot_general(
        a.astype(jnp.int8),
        b.astype(jnp.int8),
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.int32,
    )


def unpack_bits(words):
    """[..., w] uint32 -> [..., 32 w] int8, bit i of word j at index 32 j + i."""
    shifts = jnp.arange(32, dtype=jnp.uint32)
    bits = (words[..., None] >> shifts) & jnp.uint32(1)
    return bits.astype(jnp.int8).reshape(*words.shape[:-1], words.shape[-1] * 32)


def _negacyclic_tables():
    m = np.arange(D)[:, None]
    k = np.arange(D)[None, :]
    return ((k - m) % D).astype(np.int32), np.where(k >= m, 1, -1).astype(np.int8)


@functools.lru_cache(maxsize=None)
def _commit_scan(columns, outer):
    """One device loop and one return transfer per service request."""
    index, sign = _negacyclic_tables()

    @jax.jit
    def run(key, pairs, data):
        def step(total, inputs):
            pair, values = inputs
            col, ring = pair[:, 0], pair[:, 1]
            if outer:
                # Three balanced base-255 digits. Negation is exact even
                # for the most negative digit (-127).
                shifted = values[:, :, index] * sign
                rhs = shifted.transpose(0, 2, 1, 3).reshape(-1, D, 3 * D)
                y = int8_matmul(key[ring], rhs).reshape(-1, CHANNELS, 3, D)
                y = y.astype(jnp.int64)
                rows = y[:, :, 0] + 255 * (y[:, :, 1] + 255 * y[:, :, 2])
            else:
                shifted = unpack_bits(values)[:, index] * sign
                rows = int8_matmul(key[ring], shifted)
            # At most batch*256*128 for bit inputs. Signed digit sums
            # already widened before the column reduction.
            partial = jax.ops.segment_sum(rows, col, num_segments=columns)
            return total + partial, None

        init = jnp.zeros((columns, CHANNELS, D), jnp.int64)
        return lax.scan(step, init, (pairs, data))[0]

    return run


def _convolve(key, pairs, data, columns, batch, outer):
    if not (0 < columns <= MAX_COLUMNS and 0 < batch < 2**31 // (D * 128)):
        raise ValueError("commitment geometry")
    if len(pairs) != len(data):
        raise ValueError("pair count")
    shape = (columns, RANK, LIMBS, D)
    if not len(pairs):
        return np.zeros(shape, np.int64)
    pad = (-len(pairs)) % batch
    p = np.pad(pairs, ((0, pad), (0, 0))).reshape(-1, batch, 2)
    x = np.pad(data, ((0, pad),) + ((0, 0),) * (data.ndim - 1))
    with jax.enable_x64():
        out = _commit_scan(columns, outer)(key, p, x.reshape(-1, batch, *data.shape[1:]))
        return np.array(out).reshape(shape)


def commit(key, pairs, packed, columns, batch):
    """Packed bit rings -> [columns, RANK, LIMBS, D] exact limb sums."""
    return _convolve(key, pairs, packed, columns, batch, False)


def outer(key, pairs, digits, columns, batch):
    """Signed rings as [count, 3, D] balanced base-255 digits."""
    return _convolve(key, pairs, digits, columns, batch, True)


@jax.jit
def _gram(packed):
    def step(total, block):
        bits = unpack_bits(block)
        return total + int8_matmul(bits[None], bits.T[None])[0], None

    return lax.scan(step, jnp.zeros((64, 64), jnp.int64), packed)[0]


@jax.jit
def _bin1(packed, key):
    def step(total, block):
        words, signs = block
        ternary = unpack_bits(signs[:, :, 0]) - unpack_bits(signs[:, :, 1])
        result = int8_matmul(unpack_bits(words)[None], ternary.T[None])[0]
        return total + result, None

    init = jnp.zeros((packed.shape[1], 256), jnp.int64)
    return lax.scan(step, init, (packed, key))[0]


def _tiles(array, tile):
    if not 0 < tile < 2**31 // 32:
        raise ValueError("tile size")
    k, n = array.shape[:2]
    pad = (-n) % tile
    if pad:
        array = np.pad(array, ((0, 0), (0, pad)) + ((0, 0),) * (array.ndim - 2))
    return array.reshape(k, (n + pad) // tile, tile, *array.shape[2:]).swapaxes(0, 1)


def gram(packed, tile):
    """Packed [64, n] words -> [64, 64] inner products."""
    with jax.enable_x64():
        return np.array(_gram(_tiles(packed, tile)))


def bin1(packed, key, tile):
    """Packed [k, n] words and [256, n, 2] signs -> [k, 256]."""
    with jax.enable_x64():
        return np.array(_bin1(_tiles(packed, tile), _tiles(key, tile)))


@jax.jit
def _fold(packed, coeff):
    index, sign = _negacyclic_tables()
    rotation = coeff[:, index] * sign

    def step(_, stripe):
        bits = unpack_bits(stripe).reshape(stripe.shape[0], stripe.shape[1], D)
        # At most 48 signed terms per column, at most 32 columns.
        return None, int8_matmul(bits, rotation).sum(axis=0, dtype=jnp.int32)

    return lax.scan(step, None, packed)[1]


def fold(packed, terms, tile=256):
    """Fold one group of [column, ring, 8] words with 48 shifts per column."""
    columns, rings, words = packed.shape
    if not (1 <= columns <= 32 and words == 8 and terms.shape == (columns, 48) and rings > 0):
        raise ValueError("fold geometry")
    shifts, signs = terms & 255, terms >> 8
    if not np.all((signs == 1) | (signs == -1)):
        raise ValueError("fold coefficient")
    coeff = np.zeros((columns, D), np.int8)
    np.add.at(coeff, (np.arange(columns)[:, None], shifts), signs)
    stripes = _tiles(packed, min(tile, rings))
    return np.array(_fold(stripes, coeff)).reshape(-1, D)[:rings]


# NumPy references for the tests.


def reference_commit(key, pairs, packed, columns):
    """Schoolbook negacyclic products in int64. `key` is [rings, 56, 256] int8."""
    out = np.zeros((columns, CHANNELS, D), np.int64)
    key = np.asarray(key, np.int64)
    for (column, ring), words in zip(pairs, packed):
        bits = (words[:, None] >> np.arange(32, dtype=np.uint32)) & 1
        for j in np.flatnonzero(bits.reshape(D)):
            out[column, :, j:] += key[ring, :, : D - j]
            out[column, :, :j] -= key[ring, :, D - j :]
    return out.reshape(columns, RANK, LIMBS, D)


def reference_bits(packed):
    bits = (packed[..., None] >> np.arange(32, dtype=np.uint32)) & 1
    return bits.reshape(*packed.shape[:-1], -1).astype(np.int64)


def reference_gram(packed):
    bits = reference_bits(packed)
    return bits @ bits.T


def reference_bin1(packed, key):
    ternary = reference_bits(key[:, :, 0]) - reference_bits(key[:, :, 1])
    return reference_bits(packed) @ ternary.T
