"""SPLIFF panel contractions. W is [wire, instance], LSB first in packed inputs."""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

PRIMES = (2013265921, 2130706433)
PSI = (949217896, 665670555)
B4_RANK = 6
B4_IMAGE_WORDS = B4_RANK * 256 * 2


def dot(a, b):
    """Exact int8 x int8 -> int32, including the accumulator."""
    if a.dtype != jnp.int8 or b.dtype != jnp.int8:
        raise TypeError("MXU operands must be int8")
    return lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32)


def vmem_dot(a, b, *, interpret=False):
    """Pipeline 128x128 tiles from HBM and accumulate K tiles in VMEM."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m, k = a.shape
    n = b.shape[1]
    if k != b.shape[0] or not min(m, n, k):
        raise ValueError("invalid contraction")
    bm, bn, bk = ((d + 127) // 128 for d in (m, n, k))
    tile = (128, 128)

    def kernel(x, y, out, acc):
        step = pl.program_id(2)

        @pl.when(step == 0)
        def init():
            acc[...] = jnp.zeros(tile, jnp.int32)

        acc[...] = acc[...] + dot(x[...], y[...])

        @pl.when(step == bk - 1)
        def store():
            out[...] = acc[...]

    run = pl.pallas_call(
        kernel,
        grid=(bm, bn, bk),
        in_specs=[
            pl.BlockSpec(tile, lambda i, j, s: (i, s)),
            pl.BlockSpec(tile, lambda i, j, s: (s, j)),
        ],
        out_specs=pl.BlockSpec(tile, lambda i, j, s: (i, j)),
        out_shape=jax.ShapeDtypeStruct((128 * bm, 128 * bn), jnp.int32),
        scratch_shapes=[pltpu.VMEM(tile, jnp.int32)],
        interpret=interpret,
    )
    lhs = jnp.pad(a, ((0, 128 * bm - m), (0, 128 * bk - k)))
    rhs = jnp.pad(b, ((0, 128 * bk - k), (0, 128 * bn - n)))
    return run(lhs, rhs)[:m, :n]


def unpack(planes, columns):
    bits = planes[:, :, None] >> jnp.arange(32, dtype=jnp.uint32)
    return (bits.reshape(planes.shape[0], -1)[:, :columns] & 1).astype(jnp.int8)


@jax.jit
def pack_planes(x):
    """Pack consecutive columns into little-endian u32 words on device."""
    bits = jnp.pad(x, ((0, 0), (0, -x.shape[1] % 32)))
    words = bits.reshape(x.shape[0], -1, 32).astype(jnp.uint32)
    return (words << jnp.arange(32, dtype=jnp.uint32)).sum(-1, dtype=jnp.uint32)


def _maj(x, y, z):
    return (x & y) | ((x ^ y) & z)


def trace_program(code, wires):
    """Rename temporaries, then batch each depth by opcode and operand count."""
    hints = code[code[:, 0] == 0]
    first = 2 + (int(hints[:, 2].max()) + 1 if len(hints) else 0)
    # SkipAdd scratch slots above the trace width are private to CSA trees.
    current = [0] * max(wires, int(code[:, [1, 9]].max(initial=0)) + 1)
    current[1] = 1
    for _, dst, src, *_ in hints.tolist():
        current[dst] = src + 2

    arity = (0, 2, 2, 1, 3, 7, 3)
    depth = [0] * first
    levels = []
    for kind, dst, *args in code[code[:, 0] != 0].tolist():
        other = args.pop()
        src = tuple(current[i] for i in args[:arity[kind]])
        # Duplicating all three addends and appending zero shifts the
        # population count by one. These SkipAdds are ordinary full adders.
        if kind == 5 and src[-1] == 0 and src[:6:2] == src[1:6:2]:
            src, kind = src[:6:2], 6
        level = max(depth[i] for i in src)
        if level == len(levels):
            levels.append([[] for _ in arity])
        index = len(depth)
        levels[level][kind].append((index, src))
        current[dst] = index
        depth.append(level + 1)
        if kind >= 5:
            current[other] = index + 1
            depth.append(level + 1)

    current = current[:wires]
    if not levels:
        return lambda x: _initial(x, first)[np.asarray(current)]

    # A single wide layer must not determine the cost of a thousand tiny
    # carry steps. Bucket by total width, specializing each operation once
    # per bucket. Padding is confined to the stage scratch space.
    sizes = np.array([[len(batch) for batch in row] for row in levels])
    weights = sizes @ arity
    buckets = np.minimum(3, np.floor(np.log2(weights.max() / weights) / 2)).astype(int)
    _, steps = np.unique(buckets, return_inverse=True)
    widths = [tuple(map(int, sizes[steps == i].max(0))) for i in range(steps.max()+1)]
    # Compact active operands every 16 levels. Store a final wire value
    # just once, then drop it from the carry as soon as its last reader
    # has run. The archive never participates in operand gathers.
    block = min(len(levels), 16 if wires < 65536 else 4)
    last = np.full(len(depth), -1, np.int32)
    for level, row in enumerate(levels):
        for batch in row:
            for _, src in batch:
                last[list(src)] = level
    final = set(current)
    slots = np.arange(len(depth), dtype=np.int32)
    saved = slots.copy()
    schedule, indices, stages = [], [], []
    live = list(range(first))
    capacity = end = first
    for start in range(0, len(levels), block):
        slots[live] = np.arange(len(live))
        stop = len(live)
        emitted = []
        for level in range(start, min(len(levels), start+block)):
            step = steps[level]
            schedule.append((stop, len(indices), step))
            for kind, width in enumerate(widths[step]):
                if not width:
                    continue
                padded = np.zeros((arity[kind], width), np.int32)
                for lane, (dst, src) in enumerate(levels[level][kind]):
                    padded[:, lane] = slots[list(src)]
                    for j in range(2 if kind >= 5 else 1):
                        slots[dst+j] = stop + j*width + lane
                        live.append(dst+j)
                        if dst+j in final:
                            emitted.append(dst+j)
                indices.extend(padded.ravel())
                stop += width * (2 if kind >= 5 else 1)
        # Repeating the final instruction overwrites only its own outputs.
        while len(schedule) % block:
            schedule.append(schedule[-1])
        capacity = max(capacity, stop)
        live = [i for i in live if last[i] >= start+block]
        stages.append((end, slots[emitted], slots[live]))
        saved[emitted] = np.arange(end, end+len(emitted))
        end += len(emitted)

    def pad_ids(field, minimum):
        n = max(minimum, max(len(stage[field]) for stage in stages))
        return np.stack([np.pad(row[field], (0, n-len(row[field]))) for row in stages])

    emit = pad_ids(1, 1)
    carry = pad_ids(2, first)
    archive_rows = max(end, stages[-1][0]+emit.shape[1])
    offsets = np.asarray([s[0] for s in stages], np.int32)
    outputs = saved[current]
    indices = np.asarray(indices, np.int32)
    schedule = np.asarray(schedule, np.int32).reshape(-1, block, 3)

    def evaluate(inputs):
        one = _one(inputs)
        initial = _initial(inputs, first)
        tape = jnp.asarray(indices)

        def batch(state, start, pos, *, sizes):
            ids = lax.dynamic_slice_in_dim(tape, pos, sum(n*a for n, a in zip(sizes, arity)))
            # All gates read the previous versions, including both outputs
            # of a SkipAdd which overwrites one of its inputs.
            values = jnp.take(state, ids, axis=0, mode="clip")
            results, offset = [], 0
            for kind, width in enumerate(sizes):
                if not width:
                    continue
                end = offset + width * arity[kind]
                x, *rest = values[offset:end].reshape(arity[kind], width, -1)
                offset = end
                if kind == 1:
                    results.append(x & rest[0])
                elif kind == 2:
                    results.append(x ^ rest[0])
                elif kind == 3:
                    results.append(x ^ one)
                elif kind == 4:
                    results.append(_maj(x, *rest))
                elif kind == 6:
                    y, z = rest
                    results.extend((x ^ y ^ z, _maj(x, y, z)))
                else:
                    y, z, d, e, f, g = rest
                    a, b = _maj(x, y, z), _maj(d, e, f)
                    c = _maj(x ^ y ^ z, d ^ e ^ f, g)
                    results.extend((a ^ b ^ c, _maj(a, b, c)))
            return lax.dynamic_update_slice_in_dim(state, jnp.concatenate(results), start, axis=0)

        branches = tuple(partial(batch, sizes=w) for w in widths)

        def step(state, row):
            return lax.switch(row[2], branches, state, row[0], row[1]), None

        def stage(state, program):
            active, archive = state
            code, offset, write, keep = program
            scratch = jnp.pad(active, ((0, capacity-len(active)), (0, 0)))
            scratch, _ = lax.scan(step, scratch, code)
            rows = jnp.take(scratch, write, axis=0, mode="clip")
            archive = lax.dynamic_update_slice_in_dim(archive, rows, offset, axis=0)
            return (jnp.take(scratch, keep, axis=0, mode="clip"), archive), None

        active = jnp.pad(initial, ((0, carry.shape[1]-first), (0, 0)))
        archive = jnp.pad(initial, ((0, archive_rows-first), (0, 0)))
        (_, archive), _ = lax.scan(stage, (active, archive), (schedule, offsets, emit, carry))
        return archive[outputs]
    return evaluate


def _one(x):
    return jnp.uint32(0xffffffff) if x.dtype == jnp.uint32 else jnp.int8(1)


def _initial(x, first):
    init = jnp.stack((jnp.zeros(x.shape[1], x.dtype), jnp.full(x.shape[1], _one(x), x.dtype)))
    return jnp.concatenate((init, x[:first-2]))


def trace(code, inputs, wires):
    """Evaluate unpacked bits or 32 rows per packed word."""
    return trace_program(code, wires)(inputs)


def gram_upper(v, *, pallas=False):
    """Full symmetric Gram. A single dense dot avoids triangular scatters."""
    return (vmem_dot if pallas else dot)(v.T, v)


def _affine_batches(desc, terms):
    # For a signed form, replace -w by (1-w)-1. Group by bit weight
    # and round long lists up to powers of two to share adder circuits.
    groups = {}
    for start, count in desc.tolist():
        i = start & 0x7fffffff
        lanes = {}
        for term in terms[i:i+count]:
            wire, c = term & 0xffffff, term >> 24
            for bit in range(abs(c).bit_length()):
                if abs(c) & (1 << bit):
                    lanes.setdefault((bit, c < 0), []).append(wire)
        shape = tuple((b, neg, n if n <= 4 else 1 << (n-1).bit_length())
                      for (b, neg), ids in sorted(lanes.items()) for n in [len(ids)])
        groups.setdefault(shape, []).append([w for b, neg, n in shape
                                             for w in lanes[b, neg] + [-1]*(n-len(lanes[b, neg]))])
    return [(shape, np.asarray(rows, np.int32).T) for shape, rows in groups.items()]


def _affine(w, shape, indices):
    """Bit-sliced carry-save addition. Check every lane before using parity."""
    zero = jnp.zeros((indices.shape[1], w.shape[1]), w.dtype)
    one = _one(w)
    operands = jnp.take(w, np.maximum(indices, 0), axis=0, mode="clip")
    if np.any(indices < 0):
        operands = jnp.where((indices < 0)[..., None], 0, operands)
    layers, bias, off = {}, 0, 0
    for bit, neg, n in shape:
        x = operands[off:off+n]
        off += n
        if neg:
            bias += n << bit
            x = x ^ one
        layers.setdefault(bit, []).append(x)
    # Compare the unsigned sum with bias + the proposed output bit.
    # Adding -bias modulo 2**bits makes this a test for zero high bits.
    limit = sum(n << bit for bit, _, n in shape)
    bits = max(2, limit.bit_length()+1)
    bad = zero
    for bit in range(bits):
        values = layers.get(bit, [])
        if (-bias >> bit) & 1:
            values.append((zero ^ one)[None])
        if not values:
            digit = zero
        else:
            x = jnp.concatenate(values)
            while len(x) >= 3:
                n = len(x)//3
                a, b, c = x[:n], x[n:2*n], x[2*n:3*n]
                layers.setdefault(bit+1, []).append(_maj(a, b, c))
                x = jnp.concatenate((a ^ b ^ c, x[3*n:]))
            digit = x[0]
            if len(x) == 2:
                layers.setdefault(bit+1, []).append(x[:1] & x[1:])
                digit = digit ^ x[1]
        if bit:
            bad = bad | digit
        else:
            result = digit
    return result, jnp.all(bad == 0)


def cone_program(desc, terms):
    """Compute physical and virtual Boolean rows directly on packed words."""
    affine = desc[:, 0] >> 31 != 0
    pairs = desc[~affine]
    xor = pairs[:, 0] >> 30 != 0
    physical = (pairs[:, 0] == pairs[:, 1])
    direct = pairs[physical, 0]
    products = pairs[~physical & ~xor]
    parity = pairs[xor]
    batches = _affine_batches(desc[affine], terms.view(np.int32).tolist())

    @jax.jit
    def evaluate(w):
        rows = [w if np.array_equal(direct, np.arange(len(w))) else w[direct]]
        if len(products):
            rows.append(w[products[:, 0]] & w[products[:, 1]])
        if len(parity):
            rows.append(w[parity[:, 0] & 0x3fffffff] ^ w[parity[:, 1]])
        valid = jnp.bool_(True)
        for shape, indices in batches:
            v, ok = _affine(w, shape, indices)
            rows.append(v)
            valid &= ok
        # The Rust comparison depends on V.T @ V, invariant to this order.
        return jnp.concatenate(rows), valid
    return evaluate


@partial(jax.jit, static_argnames=("pallas",))
def projections(w, nonlinear, j, *, pallas=False):
    contract = vmem_dot if pallas else dot
    v = w[nonlinear[:, 0]] & w[nonlinear[:, 1]]
    gram = gram_upper(v, pallas=pallas)
    return gram, contract(j, w)


@partial(jax.jit, static_argnames=("pallas",))
def products(w, nonlinear, j, alpha, *, pallas=False):
    """Independent contraction microbenchmark with supplied weights."""
    gram, bin1 = projections(w, nonlinear, j, pallas=pallas)
    return gram, bin1, (vmem_dot if pallas else dot)(w, alpha)


def shoup(x, p):
    """Precompute reciprocals on the host. Only u32 reaches the TPU."""
    x = np.asarray(x, np.uint64)
    return np.stack((x, (x << 32) // p), axis=-1).astype(np.uint32)


def _mul(x, pair, p):
    # Upper half of x * reciprocal, reconstructed from 16-bit limbs.
    b, y = pair[..., 0], pair[..., 1]
    x0, x1 = x & 65535, x >> 16
    y0, y1 = y & 65535, y >> 16
    t = x1 * y0 + ((x0 * y0) >> 16)
    hi = x1 * y1 + (t >> 16) + (((t & 65535) + x0 * y1) >> 16)
    z = x * b - hi * p
    return jnp.minimum(z, z - p)


def _roots(q):
    return shoup([pow(PSI[q], i, PRIMES[q]) for i in range(256)], PRIMES[q])


@lru_cache(maxsize=len(PRIMES))
def _twiddle_planes(q):
    """Four signed base-256 digits of psi**(row * (2*frequency + 1))."""
    p = PRIMES[q]
    powers = np.array([pow(PSI[q], i, p) for i in range(512)], np.int64)
    i = np.arange(256)
    tw = powers[(i[:, None] * (2*i + 1)) % 512]
    planes = []
    for _ in range(4):
        digit = (tw + 128) % 256 - 128
        planes.append(digit.astype(np.int8))
        tw = (tw - digit) // 256
    assert not tw.any()
    return np.concatenate(planes, axis=1)


def _reduce_ntt(digits, q):
    d0, d1, d2, d3 = jnp.split(digits, 4, axis=-1)
    low, high = d0 + (d1 << 8), d2 + (d3 << 8)
    # Each twiddle's high half is nonnegative. After removing 2^11
    # or 2^8, h <= 4096 or 32768 respectively. The reciprocal's error
    # h/2^shift is strictly less than 1/divisor in either case.
    skip, divisor, shift = ((11, 15, 20), (8, 127, 22))[q]
    magic = ((1 << shift) + divisor - 1) // divisor
    quotient = ((high >> skip) * magic) >> shift
    p = PRIMES[q]
    r = low + (high << 16) - quotient*p
    r = jnp.where(r < 0, r + p, r)
    return jnp.where(r >= p, r - p, r).astype(jnp.uint32)


def _binary_ntt(bits, q):
    return _reduce_ntt(dot(bits.reshape(-1, 256).astype(jnp.int8),
                           jnp.asarray(_twiddle_planes(q))), q)


def _ntt(z, q):
    """Full signed-i32 transform for the final folded column."""
    p = jnp.uint32(PRIMES[q])
    tw = jnp.asarray(_roots(q))
    rev = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)])
    x = z.reshape(-1, 256)
    # Reduce in signed arithmetic first. Adding p once in u32 leaves
    # INT_MIN and all z < -p wrapped near 2**32.
    x = jnp.mod(x.astype(jnp.int32), jnp.int32(PRIMES[q])).astype(jnp.uint32)
    x = _mul(x, tw, p)[:, rev]
    for d in (1, 2, 4, 8, 16, 32, 64, 128):
        blocks = x.reshape(-1, 2 * d)
        a = blocks[:, :d]
        b = _mul(blocks[:, d:], tw[::256 // d], p)
        sums, diffs = a + b, a + p - b
        x = jnp.concatenate((jnp.minimum(sums, sums - p),
                             jnp.minimum(diffs, diffs - p)), axis=1)
    return x.reshape(-1, 256)


def prepare_key(key):
    """Preweight the key by 256**i mod p for each input byte.

    For each frequency the MXU contracts all four signed input bytes
    across rings into just four digits per output, not sixteen products.
    Keep the key in [prime, frequency, digit*rank, ring*4] order.
    """
    rings, rank, _, _ = key.shape
    out = np.empty((2, 256, rings, 4, 4, rank), np.int8)
    # Bound temporary host memory even for the 32-panel standalone layout.
    for q, p in enumerate(PRIMES):
        for start in range(0, rings, 128):
            tile = slice(start, start+128)
            x = np.asarray(key[tile, :, :, q], np.int64).transpose(2, 0, 1)
            for i in range(4):
                v = x
                for j in range(4):
                    digit = ((v + 128) & 255) - 128
                    out[q, :, tile, i, j, :] = digit
                    v = (v - digit) >> 8
                x = (x << 8) % p
    return jnp.asarray(np.ascontiguousarray(out.reshape(2, 256, 4*rings, 4*rank).swapaxes(2, 3)))


def _reduce_product(digits, q):
    """Reconstruct a signed dot without i64, including negative carries."""
    a, b, c, d = jnp.split(digits, 4, axis=-1)
    # p = (2^bits - 1) * 2^(31-bits) + 1. Carry only far enough
    # to find the high word. The final subtraction can wrap modulo 2^32.
    bits = (4, 7)[q]
    high = (d + ((c + ((b + (a >> 8)) >> 8)) >> 8)) >> (7-bits)
    # Sum the binary geometric series for 1/(2^bits-1). Each arithmetic
    # shift rounds down. For <=4096 rings |high| < 2^29, and the last
    # omitted fraction is < 1/(2^bits-1), even for negative high.
    t = high
    shift = bits
    while shift < 32:
        t += t >> shift
        shift *= 2
    quotient = t >> bits
    divisor = (1 << bits) - 1
    quotient += (high - quotient*divisor >= divisor).astype(jnp.int32)
    p = PRIMES[q]
    value = a + (b << 8) + (c << 16) + (d << 24) - quotient*p
    value = jnp.where(value < 0, value + p, value)
    return jnp.where(value >= p, value - p, value).astype(jnp.uint32)


def _contract(transformed, key):
    # Balanced digits are the bytes of x+0x80808080 with bit 7 flipped.
    # The two primes are both below 0x7f7f7f80, so the top carry is zero.
    count, rings = transformed.shape[1:3]
    biased = (transformed + jnp.uint32(0x80808080)) ^ jnp.uint32(0x80808080)
    lhs = lax.bitcast_convert_type(biased.transpose(0, 3, 1, 2), jnp.int8)
    lhs = lhs.reshape(2, 256, count, 4*rings)
    digits = lax.dot_general(lhs, key, (((3,), (3,)), ((0, 1), (0, 1))),
                             preferred_element_type=jnp.int32)
    result = [_reduce_product(digits[q], q) for q in range(2)]
    return jnp.stack(result, axis=-1).transpose(1, 2, 0, 3)


def _image_tile(columns, key):
    n = len(columns)
    rings = key.shape[3] // 4
    twiddles = np.concatenate([_twiddle_planes(q) for q in range(2)], axis=1)
    digits = dot(columns.reshape(-1, 256), jnp.asarray(twiddles))
    values = jnp.stack([_reduce_ntt(d, q) for q, d in enumerate(jnp.split(digits, 2, axis=1))])
    return _contract(values.reshape(2, n, rings, 256), key)


@jax.jit
def _images(w, key):
    """[wire, column] -> [column, rank, frequency, prime]."""
    rings = key.shape[3] // 4
    if rings > 4096:
        raise ValueError("B4 images support at most 4096 rings")
    if rings != (len(w)+255)//256:
        raise ValueError("column height and B4 key disagree")
    # Smaller column tiles leave the frequency contraction underfilled.
    # Tile the ring dimension too: every input bit produces 8 i32 sums.
    blocks, keys = _ring_tiles(w, key)
    width = min(w.shape[1], 128)

    def image_block(block):
        def add(cm, pair):
            tile, subkey = pair
            return _add_images(cm, _image_tile(tile, subkey)), None
        if len(block) == 1:
            return _image_tile(block[0], keys[0])
        zero = jnp.zeros((width, key.shape[2]//4, 256, 2), jnp.uint32)
        return lax.scan(add, zero, (block, keys))[0]

    columns = jnp.pad(blocks, ((0, 0), (0, 0), (0, -w.shape[1] % width)))
    columns = columns.reshape(len(keys), -1, columns.shape[2]//width, width).transpose(2, 0, 3, 1)
    return lax.map(image_block, columns).reshape(-1, key.shape[2]//4, 256, 2)[:w.shape[1]]


def _ring_tiles(w, key):
    rings = key.shape[3]//4
    count = (rings + 111)//112
    tile = (rings + count-1)//count
    blocks = jnp.pad(w, ((0, tile*count*256-len(w)), (0, 0)))
    padded = jnp.pad(key, ((0, 0), (0, 0), (0, 0), (0, 4*(count*tile-rings))))
    keys = padded.reshape(2, 256, key.shape[2], count, tile*4).transpose(3, 0, 1, 2, 4)
    return blocks.reshape(count, tile*256, -1), keys


@partial(jax.jit, static_argnames=("binary",))
def commit(z, key, *, binary=False):
    """One folded image in [rank, frequency, prime] order."""
    if binary:
        return _images(z.astype(jnp.int8).reshape(-1, 1), key)[0]
    padded = jnp.pad(z.reshape(-1), (0, -z.size % 256))
    values = jnp.stack([_ntt(padded, q) for q in range(2)])
    return _contract(values[:, None], key)[0]


def _library(path):
    import ctypes as c
    from pathlib import Path

    lib = c.CDLL(str(Path(path).resolve()))
    ptr, size = c.c_void_p, c.c_size_t
    signatures = {
        "schedule": (size, [ptr, size, ptr, size]),
        "global": (size, [ptr, c.c_uint32, ptr, size, ptr, size]),
        "begin": (ptr, [ptr, size, ptr, size, size]),
        "capacity": (c.c_bool, [ptr, size]),
        "batch": (c.c_bool, [ptr, ptr, size, ptr, size]),
        "rounds": (size, [ptr, size, ptr, size, ptr, size, ptr, ptr, ptr, size]),
        "params": (size, [ptr, ptr, size]),
        "b4_key": (size, [ptr, ptr, size]),
        "b4_finish": (size, [ptr, ptr, size, ptr, size, ptr, size]),
        "absorb": (c.c_bool, [ptr, size, ptr, size, ptr, size]),
        "matches_cpu": (c.c_bool, [ptr, ptr, size, ptr, size]),
        "finish": (size, [ptr, ptr, size, ptr, size, ptr, size]),
        "verify": (c.c_bool, [ptr, size, ptr, size, ptr, size]),
        "free": (None, [ptr]),
    }
    for name, (ret, args) in signatures.items():
        version = {"schedule": 2, "rounds": 3, "global": 2}.get(name, 1)
        fn = getattr(lib, f"spliff_tpu_{name}_v{version}")
        fn.restype, fn.argtypes = ret, args
        setattr(lib, name, fn)
    return lib


def _get_words(fn, *args):
    size = fn(*args, None, 0)
    if not size:
        raise ValueError("Rust rejected relation or plan")
    out = np.empty(size, np.uint32)
    if fn(*args, out.ctypes.data, size) != size:
        raise RuntimeError("inconsistent Rust plan length")
    return out


def _add_images(a, b):
    p = jnp.asarray(PRIMES, jnp.uint32)
    return jnp.minimum(a + b, a + b - p)


def _stream_images(packed, key, k):
    """Stack consecutive wire rows, including rings crossing panel seams."""
    blocks, keys = _ring_tiles(packed, key)

    def step(cm, item):
        bits, subkey = item
        return _add_images(cm, _images(unpack(bits, k), subkey)), None

    zero = jnp.zeros((k, B4_RANK, 256, 2), jnp.uint32)
    return lax.scan(step, zero, (blocks, keys))[0]


def _panels(packed, k):
    return packed.reshape(len(packed), -1, k//32).transpose(1, 0, 2)


def _render_panels(engine, planes, rows, height, pack=1):
    count = (rows + height - 1)//height
    words = (height*count+31)//32
    # Reorder the small input once, before generating witness and cone rows.
    # A column holds logical rows c*pack + lane. Lay out whole packed
    # column vectors per lane before evaluating the bit-sliced gates.
    if pack != 1:
        k = height//pack
        live = jnp.arange(count*height).reshape(count, k, pack).transpose(0, 2, 1).reshape(-1)
        src = jnp.minimum(live, rows-1)
        planes = pack_planes((planes[:, src >> 5] >> (src & 31).astype(jnp.uint32)) & 1)
    # Persist [panel, word, wire]. A short trailing word dimension would
    # otherwise be padded to 128 lanes for the entire saved trace.
    # Amortize very deep carry chains over thousands of instances per
    # dispatch, even for small K. Only packed outputs survive each slab.
    width = min(512 if engine.wires > 65536 else 640, words)
    padded = jnp.pad(planes, ((0, 0), (0, -planes.shape[1] % width)))
    chunks = _panels(padded, 32*width)
    raw = lax.map(engine.render, chunks).transpose(1, 0, 2).reshape(engine.wires, -1)
    raw = raw[:, :words]
    if pack != 1:
        if rows % height:
            raw &= pack_planes((live < rows)[None, :])
        return _panels(raw, height).transpose(0, 2, 1)
    if rows % 32:
        raw = raw.at[:, (rows-1)//32].set(raw[:, (rows-1)//32] & jnp.uint32((1 << (rows%32))-1))
    if rows % height:
        raw = jnp.pad(raw[:, :(rows+31)//32], ((0, 0), (0, words-(rows+31)//32)))
    return _panels(raw, max(height, 32)).transpose(0, 2, 1)


def _replay_program(engine, rows, pack, k):
    m = engine.wires*pack
    contract = vmem_dot if engine.pallas else dot

    def columns(bits):
        lanes = bits.reshape(pack, k//32, -1).transpose(0, 2, 1)
        return unpack(lanes.reshape(-1, k//32), k)

    def project(bits, j):
        v, ok = engine.cone(bits.T)
        return engine.gram(columns(v.T)), contract(j, columns(bits)), ok

    def images(bits, key):
        return _images(columns(bits), key).transpose(0, 1, 3, 2)

    def render(x):
        return _render_panels(engine, x, rows, k*pack, pack)

    @jax.jit
    def first(planes, j, key):
        packed = render(planes)

        def step(valid, bits):
            g, y, ok = project(bits, j)
            cm = images(bits, key)
            data = jnp.concatenate((cm.ravel(), g.ravel().astype(jnp.uint32),
                                    y.ravel().astype(jnp.uint32)))
            return valid & ok, data

        valid, products = lax.scan(step, jnp.bool_(True), packed)
        return packed, products, valid

    @jax.jit
    def second(packed, alpha, beta, key):
        def step(z, item):
            bits, challenge, weight = item
            return z + contract(columns(bits), challenge)*weight, None

        z = lax.scan(step, jnp.zeros((m, 1), jnp.int32), (packed, alpha, beta))[0]
        return jnp.concatenate((z.ravel().astype(jnp.uint32), commit(z, key).ravel()))

    # Separate launches only for component timings. The normal first
    # pass compiles all three operations into one executable.
    return (first, second, jax.jit(render),
            jax.jit(lambda bits, key: lax.map(lambda b: images(b, key), bits)),
            jax.jit(lambda bits, j: lax.map(lambda b: project(b, j), bits)))


def _bind(lib, job, data, rows, pack, k):
    products = np.ascontiguousarray(data, dtype="<u4")
    alpha = np.zeros((len(products), k, 1), np.int8)
    count, rest = divmod(rows, pack*k)
    if count and not lib.batch(job, products.ctypes.data, count*products.strides[0],
                               alpha.ctypes.data, count*k):
        raise RuntimeError("Rust rejected full panels")
    if rest:
        cols = (rest+pack-1)//pack
        cm, g, y = np.split(products[-1], [k*B4_IMAGE_WORDS, k*(B4_IMAGE_WORDS+k)])
        tail = np.concatenate((cm[:cols*B4_IMAGE_WORDS], g.reshape(k, k)[:cols, :cols].ravel(),
                               y.reshape(-1, k)[:, :cols].ravel()))
        if not lib.absorb(job, count, tail.ctypes.data, tail.nbytes, alpha[-1].ctypes.data, cols):
            raise RuntimeError("Rust rejected final panel")
    return alpha


def _add_gram(g, tile):
    # JAX/TPU may disable 64-bit dtypes. Keep two unsigned words on device.
    lo, hi = g
    total = lo + tile.astype(jnp.uint32)
    return total, hi + (total < lo).astype(jnp.uint32)


def _gram_triangle(g, k):
    lo, hi = (np.asarray(x, dtype="<u8")[np.tril_indices(k)] for x in g)
    return lo | (hi << 32)


def _shared_gram(engine, packed, k, partial):
    def step(state, bits):
        g, ok = state
        bits = bits.T
        v, valid = engine.cone(bits)
        if partial:
            v = jnp.concatenate((v, bits[1] ^ bits))
        return (_add_gram(g, engine.gram(unpack(v, k))), ok & valid), None

    zero = jnp.zeros((k, k), jnp.uint32)
    return lax.scan(step, ((zero, zero), jnp.bool_(True)), packed)[0]


def _tensor_y(packed, factors, k):
    """TensorBin1 in Rust's padded [panel, wire] coordinate system."""
    a, b, c = factors
    r = len(a)
    stride = max(64, 1 << (packed.shape[2]-1).bit_length())
    # Tile, panel stride and factor lengths are powers of two. Slice
    # consecutive rows of the Cartesian product rather than gathering
    # three full copies of J. A short final tile sees zero-padded wires.
    tile = min(16384, stride)
    count = (packed.shape[2]+tile-1)//tile
    n2, n3 = b.shape[1], c.shape[1]
    outer = max(1, tile//(n2*n3))
    middle = min(n2, tile//n3)
    if tile < n3:
        raise ValueError("tensor axis exceeds panel stride")

    def panel(y, item):
        p, bits = item
        bits = bits.T
        blocks = jnp.pad(bits, ((0, count*tile-len(bits)), (0, 0))).reshape(count, tile, -1)

        def add(i, y):
            base = p*stride + i*tile
            x = lax.dynamic_slice_in_dim(a, base//(n2*n3), outer, axis=1)
            z = lax.dynamic_slice_in_dim(b, (base//n3) & (n2-1), middle, axis=1)
            signs = x[:, :, None] * z[:, None, :]
            j = (signs.reshape(r, -1, 1) * c[:, None, :]).reshape(r, tile)
            return y + dot(j, unpack(blocks[i], k))

        return lax.fori_loop(0, count, add, y), None

    return lax.scan(panel, jnp.zeros((r, k), jnp.int32),
                    (jnp.arange(len(packed)), packed))[0].T


@jax.jit
def _shared_z(packed, alpha):
    def fold(bits):
        # Keep the tall wire dimension last. Padding a trailing 18 to
        # the TPU lane count can be larger than device memory.
        z = dot(alpha.T, unpack(bits.T, len(alpha)).T)
        return z.astype(jnp.int16), jnp.all((z >= -32768) & (z <= 32767))
    z, ok = lax.map(fold, packed)
    return z, jnp.all(ok)


def _standalone_program(engine, rows, k, pack):
    stride = (engine.wires+255)//256*256

    @jax.jit
    def first(planes, key):
        packed = _render_panels(engine, planes, rows, k)
        g, valid = _shared_gram(engine, packed, k, rows % k != 0)
        if key is None:
            words = lax.map(lambda bits: pack_planes(jnp.pad(unpack(bits.T, k).T,
                            ((0, 0), (0, stride-engine.wires)))), packed).reshape(-1, stride//32)
            return packed, words[:rows], None, g, valid
        groups = (len(packed) + pack-1)//pack
        padded = jnp.pad(packed, ((0, groups*pack-len(packed)), (0, 0), (0, 0)))

        def group(bits):
            stacked = jnp.pad(bits.transpose(0, 2, 1), ((0, 0), (0, stride-engine.wires), (0, 0)))
            cm = _stream_images(stacked.reshape(pack*stride, -1), key, k)
            return cm.transpose(0, 1, 3, 2)

        images = lax.map(group, padded.reshape(groups, pack, -1, engine.wires))
        return packed, None, images, g, valid

    return first, jax.jit(partial(_tensor_y, k=k))


def _rounds(lib, job, k, device, program, *, observe=None):
    """Hand control to Rust. Rust calls back with the actual transcript coins."""
    import ctypes as c
    packed, words, images, gram, valid = device
    if not bool(valid):
        raise ValueError("non-Boolean affine row")
    words = np.empty(0, np.uint32) if words is None else np.ascontiguousarray(words, dtype="<u4")
    images = np.empty(0, np.uint32) if images is None else np.ascontiguousarray(images, dtype="<u4")
    out = np.empty(1 << 20, np.uint8)
    factors = (c.POINTER(c.c_int8), c.c_size_t)*3
    project_type = c.CFUNCTYPE(c.c_bool, c.c_size_t, *factors, c.POINTER(c.c_int32), c.POINTER(c.c_uint64))
    fold_type = c.CFUNCTYPE(c.c_bool, c.POINTER(c.c_int16), c.POINTER(c.c_int16))
    errors = []
    view = np.ctypeslib.as_array

    @project_type
    def project(r, a, n1, b, n2, d, n3, y, g):
        try:
            js = tuple(jnp.asarray(view(p, (r, n))) for p, n in ((a, n1), (b, n2), (d, n3)))
            values = program(packed, js)
            view(y, (k, r))[:] = np.asarray(values)
            view(g, (k*(k+1)//2,))[:] = _gram_triangle(gram, k)
            if observe:
                observe("tensor", program, (packed, js))
            return True
        except BaseException as exc:
            errors.append(exc)
            return False

    @fold_type
    def fold(alpha, output):
        try:
            challenge = jnp.asarray(view(alpha, (k, 18)).astype(np.int8))
            z, valid = _shared_z(packed, challenge)
            if not bool(valid):
                raise OverflowError("fold exceeds the signed response range")
            view(output, (len(z), z.shape[2], 18))[:] = np.asarray(z).transpose(0, 2, 1)
            if observe:
                observe("z", _shared_z, (packed, challenge))
            return True
        except BaseException as exc:
            errors.append(exc)
            return False

    size = lib.rounds(job, k, words.ctypes.data, words.size, images.ctypes.data, images.size,
                      project, fold, out.ctypes.data, out.size)
    if errors:
        raise errors[0]
    if not 0 < size <= out.size:
        raise RuntimeError("standalone proof failed")
    return out[:size].tobytes()


def _legacy_y(packed, inner, outer, k, blocks):
    """Two-level Bin1 of the global-fold ABI. Keep only one block unpacked."""
    n = inner.shape[1]
    padded = jnp.pad(packed, ((0, blocks*n-len(packed)), (0, 0))).reshape(blocks, n, -1)

    def step(y, item):
        bits, weights = item
        mid = dot(inner, unpack(bits, k))
        for shift in range(0, n.bit_length(), 7):
            digit = ((jnp.abs(mid) >> shift) & 127) * jnp.sign(mid)
            y += dot(weights, digit.astype(jnp.int8)) << shift
        return y, None

    weights = outer.reshape(256, blocks, 256).transpose(1, 0, 2)
    return lax.scan(step, jnp.zeros((256, k), jnp.int32), (padded, weights))[0].T


class Engine:
    def __init__(self, library, srel, *, pallas=False):
        self.lib = _library(library)
        self.srel, self.pallas = srel, pallas
        words = _get_words(self.lib.schedule, srel, len(srel))
        self.wires, hints, public, ops, self.nv = map(int, words[:5])
        self.inputs = hints + public
        self.code = words[5:5 + 10 * ops].reshape(ops, 10).astype(np.int32)
        off = 5 + 10 * ops
        self.cone = cone_program(words[off:off + 2*self.nv].reshape(self.nv, 2), words[off + 2*self.nv:])
        self.gram = jax.jit(partial(gram_upper, pallas=pallas))
        self.render = jax.jit(trace_program(self.code, self.wires))
        # Bound caches to this engine and relation. Never cache a statement,
        # witness, job, transcript or challenge.
        self._keys = {}
        self._layouts = {}
        self.replay = lru_cache(maxsize=8)(partial(_replay_program, self))
        self.standalone = lru_cache(maxsize=4)(partial(_standalone_program, self))
        self._global = jax.jit(self._global_first, static_argnums=(2, 3))
        self._y = jax.jit(_legacy_y, static_argnums=(3, 4))

    def _prepare(self, words):
        rings = words.size//B4_IMAGE_WORDS
        if rings not in self._keys:
            if len(self._keys) >= 3:
                self._keys.pop(next(iter(self._keys)))
            self._keys[rings] = prepare_key(words.reshape(rings, B4_RANK, 256, 2))
        return self._keys[rings]

    def _inputs(self, inputs, rows):
        if inputs.ndim != 2 or inputs.shape[0] != self.inputs:
            raise ValueError("invalid plane shape")
        if inputs.dtype == np.uint32:
            rows = rows if rows is not None else inputs.shape[1]*32
            if rows <= 0 or (rows+31)//32 != inputs.shape[1]:
                raise ValueError("invalid packed length")
            return jnp.asarray(inputs), rows
        if rows is not None and rows != inputs.shape[1]:
            raise ValueError("invalid unpacked length")
        if isinstance(inputs, np.ndarray) and inputs.dtype.itemsize > 4:
            # Validate before JAX can truncate a non-bit to 32 bits.
            if not np.all((inputs == 0) | (inputs == 1)):
                raise ValueError("invalid bit planes")
        x = jnp.asarray(inputs)
        if not x.shape[1] or not bool(jnp.all((x == 0) | (x == 1))):
            raise ValueError("invalid bit planes")
        return pack_planes(x), x.shape[1]

    def _begin(self, statement, rows):
        job = self.lib.begin(self.srel, len(self.srel), statement, len(statement), rows)
        if not job:
            raise ValueError("Rust rejected job")
        return job

    def verify(self, statement, wire):
        return self.lib.verify(self.srel, len(self.srel), statement, len(statement), wire, len(wire))

    def prove(self, statement, inputs, *, rows=None, check_cpu=False):
        """Return a Rust-verified SPLF60 receipt for a supported direct opening."""
        return self._run(statement, inputs, rows, check_cpu, True, None)

    def fold(self, statement, inputs, *, rows=None, check_cpu=False, k=None):
        """Replay Stage 1. An optional wider K changes the panel transcript."""
        return self._run(statement, inputs, rows, check_cpu, False, k)

    def prove_b4(self, statement, inputs, *, rows=None):
        """Standalone B4, or the shared PM60 layout for a wider table."""
        planes, rows = self._inputs(inputs, rows)
        job = self._begin(statement, rows)
        try:
            wire = self._standalone(job, planes, rows)
            if not self.verify(statement, wire):
                raise RuntimeError("invalid standalone receipt")
            return wire
        finally:
            self.lib.free(job)

    def _standalone(self, job, planes, rows, observe=None):
        layout = self._layouts.get(rows)
        if layout and layout[2] in self._keys:
            k, pack, rings = layout
            key = self._keys[rings]
        elif self.lib.b4_key(job, None, 0):
            params = _get_words(self.lib.b4_key, job)
            k, pack = map(int, params[:2])
            key = self._prepare(params[3:])
            # The public key is a fixed prefix, independent of the statement.
            # Rust revalidates the layout on each call to rounds.
            self._layouts[rows] = k, pack, key.shape[-1]//4
        else:
            if self.wires <= 32768:
                raise ValueError("unsupported B4 layout")
            k, pack, key = min(128, 1 << (rows-1).bit_length()), 1, None
        first, tensor = self.standalone(rows, k, pack)
        state = first(planes, key)
        if observe:
            observe("columns", first, (planes, key))
        return _rounds(self.lib, job, k, state, tensor, observe=observe)

    def _global_first(self, planes, key, rows, k):
        packed = _render_panels(self, planes, rows, k)
        gram, ok = _shared_gram(self, packed, k, False)
        if rows % k:
            last = packed[-1].T
            gram = _add_gram(gram, self.gram(unpack(last[1] ^ last, k)))
        images = _stream_images(packed.transpose(0, 2, 1).reshape(-1, packed.shape[1]), key, k)
        return packed, images.transpose(0, 1, 3, 2), gram, ok

    def global_fold(self, statement, inputs, *, rows=None, check_cpu=False):
        """Shared columns under the two-factor global ABI, including ragged rows."""
        planes, rows = self._inputs(inputs, rows)
        job = self._begin(statement, rows)

        def exchange(phase, data=None):
            fn = getattr(self.lib, "global")
            args = (job, phase, data.ctypes.data if data is not None else None,
                    data.nbytes if data is not None else 0)
            size = fn(*args, None, 0)
            if not size:
                raise ValueError("invalid global stage")
            dst = np.empty(size, np.uint8)
            if fn(*args, dst.ctypes.data, size) != size:
                raise ValueError("invalid global transcript")
            return dst

        try:
            params = exchange(0).view("<u4")
            k, m, entry = map(int, params[:3])
            packed, cm, g, ok = self._global(planes, self._prepare(params[3:]), rows, k)
            if not bool(ok):
                raise ValueError("non-Boolean affine row")
            images = np.ascontiguousarray(cm, dtype="<u4")
            factors = exchange(1, images)
            low, blocks = map(int, factors[:8].view("<u4"))
            n = 1 << low
            inner = jnp.asarray(factors[8:8+256*n].view(np.int8).reshape(256, n))
            outer = jnp.asarray(factors[8+256*n:].view(np.int8).reshape(256, -1))
            y = np.ascontiguousarray(self._y(packed.transpose(0, 2, 1).reshape(m, -1), inner, outer, k, blocks), dtype="<i4")
            gram = _gram_triangle(g, k).astype(f"<u{entry}")
            data = np.concatenate((y.ravel().view("<u4"), gram.view("<u4")))
            alpha = exchange(2, data).view(np.int8).reshape(k, 18)
            z, ok = _shared_z(packed, jnp.asarray(alpha))
            if not bool(ok):
                raise OverflowError("global fold exceeds i16")
            z = np.asarray(z).transpose(0, 2, 1).reshape(m, 18)
            if check_cpu:
                expected = exchange(3, np.ascontiguousarray(planes))
                actual = b"".join(x.tobytes() for x in (images, y, gram, alpha, z))
                if expected.tobytes() != actual:
                    raise AssertionError("Rust and accelerator global folds differ")
            return images, gram, y, alpha, z
        finally:
            self.lib.free(job)

    def _run(self, statement, inputs, rows, check_cpu, finish, k):
        planes, rows = self._inputs(inputs, rows)
        job = self._begin(statement, rows)
        try:
            if k is not None and not self.lib.capacity(job, k):
                raise ValueError("unsupported panel capacity")
            state = self._reduce(job, planes, rows)
            if finish or check_cpu:
                host = np.ascontiguousarray(planes)
            if check_cpu and not self.lib.matches_cpu(job, state.ctypes.data, state.size,
                                                      host.ctypes.data, host.size):
                raise AssertionError("CPU and accelerator folded states differ")
            if not finish:
                return state[:-B4_IMAGE_WORDS].view(np.int32), state[-B4_IMAGE_WORDS:].reshape(B4_RANK, 256, 2)
            out = np.empty(1 << 20, np.uint8)
            n = self.lib.finish(job, state.ctypes.data, state.size, host.ctypes.data, host.size,
                                out.ctypes.data, out.size)
            wire = out[:n].tobytes()
            if not n or n > out.size or not self.verify(statement, wire):
                raise RuntimeError("invalid SPLF60 receipt")
            return wire
        finally:
            self.lib.free(job)

    def _plan(self, job, rows):
        plan = _get_words(self.lib.params, job)
        pack, k, stride, jrows, panels = map(int, plan[:5])
        m = self.wires * pack
        end = 5 + stride // 8 * B4_IMAGE_WORDS
        key = self._prepare(plan[5:end])
        start = end + jrows * stride * 2
        signs = unpack(jnp.asarray(plan[end:start].reshape(2*jrows, stride)), m)
        j = signs[:jrows] - signs[jrows:]
        beta = jnp.asarray(plan[start:].view(np.int32).reshape(panels))
        return pack, k, j, beta, key

    def _reduce(self, job, planes, rows):
        pack, k, j, beta, key = self._plan(job, rows)
        first, second, *_ = self.replay(rows, pack, k)
        packed, products, valid = first(planes, j, key)
        if not bool(valid):
            raise ValueError("non-Boolean affine row")
        alpha = _bind(self.lib, job, products, rows, pack, k)
        return np.ascontiguousarray(second(packed, jnp.asarray(alpha), beta, key))
