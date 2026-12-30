"""SPLIFF panel contractions. W is [wire, instance], LSB first in packed inputs."""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

PRIMES = (2013265921, 2130706433)
PSI = (949217896, 665670555)
B4_RANK = 5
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


def trace_program(code, wires):
    """Levelize the Rust schedule once. Temporary wire IDs can be reused."""
    # Give each gate a fresh pair of slots (low, high). Read both inputs
    # and previous versions of temporaries from the current renaming.
    hints = code[code[:, 0] == 0]
    first = 2 + (int(hints[:, 2].max()) + 1 if len(hints) else 0)
    current = [0] * wires
    current[1] = 1
    for _, dst, src, *_ in hints.tolist():
        current[dst] = src + 2
    depth = [0] * wires
    levels = []
    ops = code[code[:, 0] != 0]
    for i, (kind, dst, *args) in enumerate(ops.tolist()):
        other = args.pop()
        level = max(depth[w] for w in args)
        if level == len(levels):
            levels.append([])
        levels[level].append((i, kind, *(current[w] for w in args)))
        current[dst], depth[dst] = first + 2*i, level + 1
        if kind == 5:
            current[other], depth[other] = first + 2*i + 1, level + 1

    # Put each level's outputs in contiguous order for one slice update.
    # A few fixed vector widths keep a wide first level from padding every
    # subsequent step. Extra lanes write only future (as yet unused) slots.
    lengths = list(map(len, levels))
    starts = np.cumsum([0] + lengths, dtype=np.int32)[:-1]
    sizes = []
    # Stop specializing once the current width is within 3x of the mean.
    # Each additional width gives XLA another copy of the gate evaluator.
    for length in sorted(set(lengths), reverse=True):
        if not sizes or (length * 4 < sizes[-1] and sizes[-1] * len(levels) > 3 * len(ops)):
            sizes.append(length)
    sizes.reverse()
    steps = np.searchsorted(sizes, lengths).astype(np.int32)
    capacity = max((int(i) + sizes[j] for i, j in zip(starts, steps)), default=0)
    slots = np.arange(first + 2*len(ops), dtype=np.int32)
    program = np.zeros((capacity, 8), np.int32)
    if levels:
        rows = np.concatenate(levels).astype(np.int32)
        pairs = slots[first:].reshape(-1, 2)
        pairs[rows[:, 0]] = pairs.copy()
        program[:len(rows), 0] = rows[:, 1]
        program[:len(rows), 1:] = slots[rows[:, 2:]]
    outputs = slots[current]

    def evaluate(inputs):
        one = jnp.uint32(0xffffffff) if inputs.dtype == jnp.uint32 else jnp.int8(1)
        initial = jnp.stack((jnp.zeros(inputs.shape[1], inputs.dtype),
                             jnp.full(inputs.shape[1], one, inputs.dtype)))
        initial = jnp.concatenate((initial, inputs[:first-2]))
        state = jnp.pad(initial, ((0, 2*capacity), (0, 0)))
        if not sizes:
            return state[outputs]
        tape = jnp.asarray(program)

        def maj(x, y, z):
            return (x & y) | ((x ^ y) & z)

        def batch(state, start, *, width):
            ops = lax.dynamic_slice_in_dim(tape, start, width, axis=0)
            op = ops[:, :1]
            x, y, z, d, e, f, g = state[ops[:, 1:].T]
            lo, mid = maj(x, y, z), maj(d, e, f)
            hi = maj(x ^ y ^ z, d ^ e ^ f, g)
            low = jnp.select((op == 1, op == 2, op == 3, op == 4),
                             (x & y, x ^ y, x ^ one, lo), default=lo ^ mid ^ hi)
            result = jnp.stack((low, maj(lo, mid, hi)), axis=1)
            return lax.dynamic_update_slice_in_dim(
                state, result.reshape(2*width, -1), first + 2*start, axis=0)

        branches = tuple(partial(batch, width=w) for w in sizes)

        def step(state, item):
            start, size = item
            return lax.switch(size, branches, state, start), None

        state, _ = lax.scan(step, state, (starts, steps))
        return state[outputs]
    return evaluate


def trace(code, inputs, wires):
    """Evaluate unpacked bits or 32 rows per packed word."""
    return trace_program(code, wires)(inputs)


def gram_upper(v, *, pallas=False):
    """Visit each unordered column pair once. Split diagonal blocks recursively."""
    n = v.shape[1]
    result = jnp.zeros((n, n), jnp.int32)
    if not v.shape[0] or not n:
        return result
    # A power-of-two split permits batching the disjoint rectangles at
    # each depth. The diagonal itself is a binary population count.
    diagonal = jnp.arange(n)
    result = result.at[diagonal, diagonal].set(v.sum(axis=0, dtype=jnp.int32))
    half = 1 << (n - 1).bit_length()
    while half > 1:
        half //= 2
        groups, tail = divmod(n, 2 * half)
        contract = vmem_dot if pallas and half >= 128 else dot
        if groups:
            tiles = v[:, :groups*2*half].T.reshape(groups, 2, half, -1)
            # Use one batched contraction per depth, keeping the XLA
            # program logarithmic in K and the two triangles identical.
            if pallas and half >= 128:
                products = lax.map(lambda t: contract(t[0], t[1].T), tiles)
            else:
                products = jax.vmap(lambda t: dot(t[0], t[1].T))(tiles)
            starts = jnp.arange(groups)[:, None, None] * (2 * half)
            left = starts + jnp.arange(half)[None, :, None]
            right = starts + half + jnp.arange(half)[None, None, :]
            result = result.at[left, right].set(products)
            result = result.at[right, left].set(products)
        if tail > half:
            start = groups * 2 * half
            mid = start + half
            block = contract(v[:, start:mid].T, v[:, mid:])
            result = result.at[start:mid, mid:].set(block)
            result = result.at[mid:, start:mid].set(block.T)
    return result


def cone_program(desc, terms):
    """Decode a checked Rust Cone once into a sparse JAX evaluator."""
    affine = desc[:, 0] >> 31 != 0
    pairs = desc[~affine]
    lhs, rhs = pairs[:, 0] & 0x3fffffff, pairs[:, 1]
    xor = (pairs[:, 0] >> 30 != 0)[:, None]
    counts = desc[affine, 1].astype(np.int32)
    targets = np.repeat(np.arange(len(counts)), counts)
    wires = terms & 0xffffff
    coeff = (terms.view(np.int32) >> 24)[:, None]

    @jax.jit
    def evaluate(w):
        a, b = w[lhs], w[rhs]
        v = jnp.where(xor, a ^ b, a & b)
        if not len(counts):
            return v, jnp.bool_(True)
        sums = jnp.zeros((len(counts), w.shape[1]), jnp.int32)
        sums = sums.at[targets].add(w[wires].astype(jnp.int32) * coeff)
        valid = jnp.all((sums == 0) | (sums == 1))
        # Reordering virtual rows leaves V.T @ V unchanged.
        return jnp.concatenate((v, sums.astype(jnp.int8))), valid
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


def _binary_ntt(bits, q):
    # Fuse all four 256x256 planes into a single MXU contraction. Each
    # digit sum is in [-32768, 32512] even for the all-ones polynomial.
    digits = jnp.matmul(bits.reshape(-1, 256).astype(jnp.int8), jnp.asarray(_twiddle_planes(q)),
                        preferred_element_type=jnp.int32)
    d0, d1, d2, d3 = jnp.split(digits, 4, axis=1)
    low, high = d0 + (d1 << 8), d2 + (d3 << 8)
    # Both primes are m*2**16 + 1. Reduce the nonnegative high part
    # before shifting. |low| <= 32896*256, so even p2 + |low| fits i32.
    p = PRIMES[q]
    m = p >> 16
    quotient = lax.div(high, jnp.int32(m))
    r = ((high - quotient*m) << 16) + low - quotient
    r = jnp.where(r < 0, r + p, r)
    return jnp.where(r >= p, r - p, r).astype(jnp.uint32)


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
    """[ring, rank, frequency, prime] in natural NTT order."""
    return tuple(jnp.asarray(shoup(key[..., q], p)) for q, p in enumerate(PRIMES))


@partial(jax.jit, static_argnames=("binary",))
def commit(z, key, *, binary=False):
    """Linearity permits doing one NTT per folded ring for the final B4 image."""
    padded = jnp.pad(z.reshape(-1), (0, -z.size % 256))
    images = []
    for q, prime in enumerate(PRIMES):
        p = jnp.uint32(prime)
        transformed = _binary_ntt(padded, q) if binary else _ntt(padded, q)
        terms = _mul(transformed[:, None, :], key[q], p)

        while terms.shape[0] > 1:
            if terms.shape[0] % 2:
                terms = jnp.pad(terms, ((0, 1), (0, 0), (0, 0)))
            pair = terms[::2] + terms[1::2]
            terms = jnp.minimum(pair, pair - p)
        images.append(terms[0])
    return jnp.stack(images, axis=-1)


def _library(path):
    import ctypes as c
    from pathlib import Path

    lib = c.CDLL(str(Path(path).resolve()))
    ptr, size = c.c_void_p, c.c_size_t
    signatures = {
        "schedule": (size, [ptr, size, ptr, size]),
        "global": (size, [ptr, c.c_uint32, ptr, size, ptr, size]),
        "begin": (ptr, [ptr, size, ptr, size, size]),
        "b4_key": (size, [ptr, ptr, size]),
        "b4_finish": (size, [ptr, ptr, size, ptr, size, ptr, size]),
        "params": (size, [ptr, ptr, size]),
        "absorb": (c.c_bool, [ptr, size, ptr, size, ptr, size]),
        "matches_cpu": (c.c_bool, [ptr, ptr, size, ptr, size]),
        "finish": (size, [ptr, ptr, size, ptr, size, ptr, size]),
        "verify": (c.c_bool, [ptr, size, ptr, size, ptr, size]),
        "free": (None, [ptr]),
    }
    for name, (ret, args) in signatures.items():
        version = 2 if name == "schedule" else 1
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


@jax.jit
def _images(w, key):
    # Fill an MXU tile with rings from multiple short columns. Keep the
    # eight-column limit for tall panels with large intermediate images.
    batch = min(w.shape[1], max(8, 128 // key[0].shape[0]))
    return lax.map(lambda x: commit(x, key, binary=True), w.T,
                   batch_size=batch)


class Engine:
    def __init__(self, library, srel, *, pallas=False):
        self.lib = _library(library)
        self.srel, self.pallas = srel, pallas
        words = _get_words(self.lib.schedule, srel, len(srel))
        self.wires, hints, public, ops, nv = map(int, words[:5])
        self.inputs = hints + public
        self.code = words[5:5 + 10 * ops].reshape(ops, 10).astype(np.int32)
        off = 5 + 10 * ops
        self.cone = cone_program(words[off:off + 2 * nv].reshape(nv, 2), words[off + 2 * nv:])
        self.gram = jax.jit(partial(gram_upper, pallas=pallas))
        self.render = jax.jit(trace_program(self.code, self.wires))

    def verify(self, statement, wire):
        return self.lib.verify(self.srel, len(self.srel), statement, len(statement), wire, len(wire))

    def prove(self, statement, inputs, *, check_cpu=False):
        """Return a Rust-verified SPLF60 receipt for a supported direct opening."""
        return self._run(statement, inputs, check_cpu=check_cpu, finish=True)

    def fold(self, statement, inputs, *, check_cpu=False):
        """Return Stage 1 Z and B4 residues. This result is not a receipt."""
        return self._run(statement, inputs, check_cpu=check_cpu, finish=False)

    def prove_b4(self, statement, inputs):
        """Render rows and commit B4 columns on device for a standalone receipt."""
        if inputs.ndim != 2 or inputs.shape[0] != self.inputs or not np.isin(inputs, (0, 1)).all():
            raise ValueError("invalid bit planes")
        rows = inputs.shape[1]
        job = self.lib.begin(self.srel, len(self.srel), statement, len(statement), rows)
        if not job:
            raise ValueError("Rust rejected job")
        try:
            params = _get_words(self.lib.b4_key, job)
            k, pack, groups = map(int, params[:3])
            key = prepare_key(params[3:].reshape(-1, B4_RANK, 256, 2))
            stride = (self.wires + 255) // 256 * 256
            height = pack * k
            packed = np.empty((rows, stride // 32), dtype="<u4")
            images = np.empty((groups, k, B4_RANK, 2, 256), dtype="<u4")
            for g in range(groups):
                first = g * height
                live = min(rows - first, height)
                slab = inputs[:, first:first + live].astype(np.uint8, copy=False)
                planes = np.packbits(np.pad(slab, ((0, 0), (0, -live % 32))),
                                     axis=1, bitorder="little").view("<u4")
                raw = unpack(self.render(jnp.asarray(planes)), live).T
                padded = jnp.pad(raw, ((0, height - live), (0, stride - self.wires)))
                packed[first:first + live] = np.asarray(
                    jnp.packbits(padded[:live], axis=1, bitorder="little")).view("<u4")
                columns = padded.reshape(pack, k, stride).transpose(0, 2, 1).reshape(-1, k)
                images[g] = np.asarray(_images(columns, key).transpose(0, 1, 3, 2))
            out = np.empty(1 << 20, np.uint8)
            n = self.lib.b4_finish(job, packed.ctypes.data, packed.size, images.ctypes.data,
                                   images.size, out.ctypes.data, out.size)
            if not 0 < n <= out.size or not self.verify(statement, out[:n].tobytes()):
                raise RuntimeError("B4 standalone receipt failed")
            return out[:n].tobytes()
        finally:
            self.lib.free(job)

    def global_fold(self, statement, inputs, *, check_cpu=False):
        """Return single-table shared-column C, G, Y, alpha and integer Z.

        This materializes the shared columns for a standalone opening. It
        does not publish a proof or use the replay panel weights.
        """
        if inputs.ndim != 2 or inputs.shape[0] != self.inputs or not np.isin(inputs, (0, 1)).all():
            raise ValueError("invalid bit planes")
        rows = inputs.shape[1]
        job = self.lib.begin(self.srel, len(self.srel), statement, len(statement), rows)
        if not job:
            raise ValueError("Rust rejected job")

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
            k, m = map(int, params[:2])
            key = prepare_key(params[2:].reshape(-1, B4_RANK, 256, 2))
            planes = np.packbits(np.pad(inputs.astype(np.uint8), ((0, 0), (0, -rows % 32))),
                                 axis=1, bitorder="little").view("<u4")
            raw = unpack(self.render(jnp.asarray(planes)), rows)
            v, valid = self.cone(raw)
            if not bool(valid):
                raise ValueError("non-Boolean affine row")

            def stack(x):
                padded = jnp.pad(x.T, ((0, -rows % k), (0, 0)))
                return padded.reshape(-1, k, x.shape[0]).transpose(0, 2, 1).reshape(-1, k)

            w, v = stack(raw), stack(v)
            if rows % k:
                last = w[-self.wires:]
                v = jnp.concatenate((v, last[1] - last))
            images = np.ascontiguousarray(_images(w, key).transpose(0, 1, 3, 2), dtype="<u4")
            factors = exchange(1, images)
            low, blocks = map(int, factors[:8].view("<u4"))
            n = 1 << low
            inner = jnp.asarray(factors[8:8+256*n].view(np.int8).reshape(256, n))
            outer = jnp.asarray(factors[8+256*n:].view(np.int8).reshape(256, -1))
            padded = jnp.pad(w, ((0, n*blocks-m), (0, 0))).reshape(blocks, n, k)
            contract = vmem_dot if self.pallas else dot
            mid = lax.map(lambda x: contract(inner, x), padded).reshape(-1, k)
            # Signed radix-128 digits fit int8. Accumulate the second
            # contraction exactly in i32, including negative inner products.
            y = jnp.zeros((256, k), jnp.int32)
            for shift in range(0, low + 1, 7):
                digit = ((jnp.abs(mid) >> shift) & 127) * jnp.sign(mid)
                y += contract(outer, digit.astype(jnp.int8)) << shift
            y = np.ascontiguousarray(y.T, dtype="<i4")
            gram = np.asarray(self.gram(v), dtype="<u4")[np.tril_indices(k)]
            data = np.concatenate((y.ravel().view("<u4"), gram))
            alpha = exchange(2, data).view(np.int8).reshape(k, 18)
            z = np.asarray(contract(w, jnp.asarray(alpha)), dtype="<i2")
            if check_cpu:
                expected = exchange(3, planes)
                actual = b"".join(x.tobytes() for x in (images, y, gram, alpha, z))
                if expected.tobytes() != actual:
                    raise AssertionError("Rust and accelerator global folds differ")
            return images, gram, y, alpha, z
        finally:
            self.lib.free(job)

    def _run(self, statement, inputs, *, check_cpu, finish):
        """inputs is [public planes followed by hints, logical rows], with binary entries."""
        if inputs.ndim != 2 or inputs.shape[0] != self.inputs or not np.isin(inputs, (0, 1)).all():
            raise ValueError("invalid bit planes")
        rows = inputs.shape[1]
        job = self.lib.begin(self.srel, len(self.srel), statement, len(statement), rows)
        if not job:
            raise ValueError("Rust rejected job")
        try:
            planes = np.packbits(np.pad(inputs.astype(np.uint8, copy=False),
                                         ((0, 0), (0, -rows % 32))),
                                 axis=1, bitorder="little").view("<u4")
            state = self._reduce(job, planes, rows)
            if check_cpu:
                if not self.lib.matches_cpu(job, state.ctypes.data, state.size,
                                            planes.ctypes.data, planes.size):
                    raise AssertionError("CPU and accelerator folded states differ")
            if not finish:
                return state[:-B4_IMAGE_WORDS].view(np.int32), state[-B4_IMAGE_WORDS:].reshape(B4_RANK, 256, 2)
            out = np.empty(65536, np.uint8)
            n = self.lib.finish(job, state.ctypes.data, state.size, planes.ctypes.data, planes.size,
                                out.ctypes.data, out.size)
            if not n:
                raise RuntimeError("shared prover did not produce a verified receipt")
            wire = out[:n].tobytes()
            if n > out.size or not self.verify(statement, wire):
                raise RuntimeError("invalid SPLF60 receipt")
            return wire
        finally:
            self.lib.free(job)

    def _reduce(self, job, planes, rows):
        plan = _get_words(self.lib.params, job)
        pack, k, stride, jrows, panels = map(int, plan[:5])
        m = self.wires * pack
        end = 5 + stride // 8 * B4_IMAGE_WORDS
        key = prepare_key(plan[5:end].reshape(-1, B4_RANK, 256, 2))
        start = end + jrows * stride * 2
        signs = unpack(jnp.asarray(plan[end:start].reshape(2 * jrows, stride)), m)
        j = signs[:jrows] - signs[jrows:]
        weights = plan[start:].view(np.int32).reshape(panels)
        z = jnp.zeros((m, 1), jnp.int32)
        for i, coeff in enumerate(weights):
            live = min(k * pack, rows - i * k * pack)
            packed = planes[:, i*k*pack//32:(i+1)*k*pack//32]
            w = unpack(self.render(jnp.asarray(packed)), live)
            w = jnp.pad(w, ((0, 0), (0, -live % pack)))
            w = w.reshape(self.wires, -1, pack).transpose(2, 0, 1).reshape(m, -1)
            v, valid = self.cone(w.reshape(pack, self.wires, -1).transpose(1, 0, 2)
                                 .reshape(self.wires, -1))
            if not bool(valid):
                raise ValueError("non-Boolean affine row")
            gram = self.gram(v.reshape(-1, w.shape[1]))
            bin1 = (vmem_dot if self.pallas else dot)(j, w)
            cm = _images(w, key).transpose(0, 1, 3, 2)
            data = b"".join(np.asarray(x).tobytes() for x in (cm, gram, bin1))
            alpha = np.empty((w.shape[1], 1), np.int8)
            if not self.lib.absorb(job, i, data, len(data), alpha.ctypes.data, alpha.size):
                raise RuntimeError("Rust rejected panel")
            fold = (vmem_dot if self.pallas else dot)(w, jnp.asarray(alpha))
            z = z + fold * coeff
        image = commit(z, key)
        return np.concatenate((np.asarray(z).view(np.uint32).ravel(), np.asarray(image).ravel()))
