"""Serves the stage-1 INT8 kernels to the prover over a Unix socket.

    python -B -m sgl_jax_prove.kernel_service SOCKET [--stats FILE]

The prover connects when SPLIFF_KERNEL_SERVICE names the socket. A request is
`SPKQ`, an operation, 64-bit arguments and length-prefixed buffers; the reply
is `SPKR`, a status and buffers. All integers are little-endian. Nothing the
service returns is trusted by the verifier.
"""

import argparse
import json
import os
import socket
import struct
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import stage1_kernels as k1

OP_INFO, OP_PUT_KEY, OP_COMMIT, OP_GRAM, OP_BIN1, OP_OUTER, OP_FOLD, OP_PACKED_KEY, OP_PACKED = range(9)
OP_BITNESS_INIT, OP_BITNESS_BATCH = 9, 10
OP_COLUMN_INIT, OP_COLUMN_BATCH, OP_COLUMN_END = 11, 12, 13
OP_DIGIT_KEY, OP_DIGIT = 14, 15
NAMES = {OP_INFO: "info", OP_PUT_KEY: "put_key", OP_COMMIT: "commit", OP_GRAM: "gram",
         OP_BIN1: "bin1", OP_OUTER: "outer", OP_FOLD: "fold",
         OP_PACKED_KEY: "packed_key", OP_PACKED: "packed",
         OP_BITNESS_INIT: "bitness_init", OP_BITNESS_BATCH: "bitness_batch",
         OP_COLUMN_INIT: "column_init", OP_COLUMN_BATCH: "column_batch", OP_COLUMN_END: "column_end",
         OP_DIGIT_KEY: "digit_key", OP_DIGIT: "digit"}


def read_exact(conn, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("closed")
        got += r
    return buf


def read_request(conn):
    head = conn.recv(4, socket.MSG_WAITALL)
    if not head:
        return None
    if head != b"SPKQ":
        raise ValueError("request magic")
    op, nargs = struct.unpack("<II", read_exact(conn, 8))
    args = struct.unpack(f"<{nargs}Q", read_exact(conn, 8 * nargs))
    (nbufs,) = struct.unpack("<I", read_exact(conn, 4))
    bufs = []
    for _ in range(nbufs):
        (size,) = struct.unpack("<Q", read_exact(conn, 8))
        bufs.append(read_exact(conn, size))
    return op, args, bufs


def reply(conn, status, bufs):
    conn.sendall(b"SPKR" + struct.pack("<II", status, len(bufs)))
    for b in bufs:
        conn.sendall(struct.pack("<Q", len(b)))
        conn.sendall(b)


class Service:
    def __init__(self, commit_batch, gram_tile, bin1_tile):
        self.keys = {}
        self.commit_batch = commit_batch
        self.gram_tile = gram_tile
        self.bin1_tile = bin1_tile
        self.stats = {name: {"calls": 0, "ms": 0.0, "in_bytes": 0} for name in NAMES.values()}
        self.stats["commit"]["rings"] = 0
        self.stats["outer"]["rings"] = 0
        self.device = str(jax.devices()[0])

    def info(self):
        return {
            "device": self.device,
            "device_kind": getattr(jax.devices()[0], "device_kind", ""),
            "platform": jax.devices()[0].platform,
            "jax": jax.__version__,
            "commit_batch": self.commit_batch,
            "gram_tile_words": self.gram_tile,
            "bin1_tile_words": self.bin1_tile,
        }

    def handle(self, op, args, bufs):
        if op == OP_INFO:
            return [json.dumps(self.info()).encode()]
        if op == OP_COLUMN_INIT:
            from .packed_commit import ColumnFold
            rings, = args
            self.keys["columns"] = ColumnFold(rings, np.frombuffer(bufs[0], "<u8"))
            return []
        if op == OP_COLUMN_BATCH:
            columns, = args
            packed = np.frombuffer(bufs[0], "<u4").reshape(columns, -1, 8)
            freq = np.frombuffer(bufs[1], "<u8").reshape(columns, 256)
            self.keys["columns"].update(packed, freq)
            return []
        if op == OP_COLUMN_END:
            return [self.keys.pop("columns").finish()]
        if op == OP_BITNESS_INIT:
            from .packed_commit import PackedBitness
            s, = args
            lo, hi, table = [np.frombuffer(buf, "<u8") for buf in bufs]
            self.keys["bitness"] = PackedBitness(s, lo.reshape(-1, 3), hi.reshape(-1, 3),
                                                 table.reshape(-1, 2, 3))
            return []
        if op == OP_BITNESS_BATCH:
            offset, count = args
            return [self.keys["bitness"](offset, count, np.frombuffer(bufs[0], np.uint8))]
        if op in (OP_PACKED_KEY, OP_DIGIT_KEY):
            from .packed_commit import PackedCommit
            rings, = args
            key = np.frombuffer(bufs[0], "<u8").reshape(rings, 7, 256)
            twiddles = np.frombuffer(bufs[1], "<u8")
            self.keys[NAMES[op]] = PackedCommit(key, twiddles)
            return []
        if op == OP_PACKED:
            columns, rings = args
            packed = np.frombuffer(bufs[0], "<u4").reshape(columns, rings, 8)
            return [self.keys[NAMES[OP_PACKED_KEY]](packed).tobytes()]
        if op == OP_DIGIT:
            columns, rings = args
            values = np.frombuffer(bufs[0], "<i2").reshape(columns, rings, 256)
            return [self.keys[NAMES[OP_DIGIT_KEY]](values).tobytes()]
        if op == OP_PUT_KEY:
            key_id, rings, rank, limbs, degree = args
            if (rank, limbs, degree) != (k1.RANK, k1.LIMBS, k1.D):
                raise ValueError("key geometry")
            limbs = np.frombuffer(bufs[0], np.int8).reshape(rings, k1.CHANNELS, k1.D)
            self.keys[key_id] = jnp.asarray(limbs)
            return []
        if op == OP_COMMIT:
            key_id, columns, _rings, count = args
            pairs = np.frombuffer(bufs[0], "<u4").reshape(count, 2)
            packed = np.frombuffer(bufs[1], "<u4").reshape(count, 8)
            self.stats["commit"]["rings"] += int(count)
            sums = k1.commit(self.keys[key_id], pairs, packed, columns, self.commit_batch)
            return [sums.astype("<i8").tobytes()]
        if op == OP_OUTER:
            key_id, columns, count = args
            pairs = np.frombuffer(bufs[0], "<u4").reshape(count, 2)
            digits = np.frombuffer(bufs[1], np.int8).reshape(count, 3, k1.D)
            self.stats["outer"]["rings"] += int(count)
            sums = k1.outer(self.keys[key_id], pairs, digits, columns, min(512, self.commit_batch))
            return [sums.astype("<i8", copy=False).tobytes()]
        if op == OP_GRAM:
            columns, words = args
            if columns != 64:
                raise ValueError("gram columns")
            packed = np.frombuffer(bufs[0], "<u4").reshape(64, words)
            return [k1.gram(packed, self.gram_tile).astype("<u8").tobytes()]
        if op == OP_FOLD:
            columns, rings = args
            packed = np.frombuffer(bufs[0], "<u4").reshape(columns, rings, 8)
            terms = np.frombuffer(bufs[1], "<i4").reshape(columns, 48)
            return [k1.fold(packed, terms).astype("<i4", copy=False).tobytes()]
        if op == OP_BIN1:
            columns, words = args
            packed = np.frombuffer(bufs[0], "<u4").reshape(columns, words)
            key = np.frombuffer(bufs[1], "<u4").reshape(256, words, 2)
            return [k1.bin1(packed, key, self.bin1_tile).astype("<i8").tobytes()]
        raise ValueError(f"operation {op}")

    def serve(self, conn):
        while True:
            request = read_request(conn)
            if request is None:
                return
            op, args, bufs = request
            start = time.perf_counter()
            try:
                out = self.handle(op, args, bufs)
                status = 0
            except Exception as exc:  # reported to the prover, which aborts
                out = [repr(exc).encode()]
                status = 1
            entry = self.stats.get(NAMES.get(op, ""), None)
            if entry is not None:
                entry["calls"] += 1
                entry["ms"] += (time.perf_counter() - start) * 1e3
                entry["in_bytes"] += sum(len(b) for b in bufs)
            reply(conn, status, out)


def listen(path, service, stats=None, once=False, ready=None):
    """Accept one prover connection at a time on a Unix socket at `path`."""
    if os.path.exists(path):
        os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)
    if ready:
        ready()
    served = 0
    try:
        while True:
            conn, _ = server.accept()
            with conn:
                service.keys.clear()
                try:
                    service.serve(conn)
                except (ConnectionError, ValueError) as exc:
                    print(f"connection ended: {exc!r}", file=sys.stderr, flush=True)
            served += 1
            if stats:
                # Replaced atomically: a reader never sees a partial file.
                with open(stats + ".tmp", "w") as f:
                    json.dump({"info": service.info(), "connections": served, "kernels": service.stats}, f, indent=1)
                os.replace(stats + ".tmp", stats)
            if once:
                return
    finally:
        server.close()
        if os.path.exists(path):
            os.unlink(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("socket")
    ap.add_argument("--stats", help="rewrite this JSON file after every connection")
    ap.add_argument("--commit-batch", type=int, default=2048, help="live rings per commitment dispatch")
    ap.add_argument("--gram-tile", type=int, default=1 << 15, help="32-bit words per Gram dispatch")
    ap.add_argument("--bin1-tile", type=int, default=1 << 12, help="32-bit words per Bin1 dispatch")
    ap.add_argument("--once", action="store_true", help="exit after the first connection closes")
    args = ap.parse_args()
    service = Service(args.commit_batch, args.gram_tile, args.bin1_tile)
    listen(
        args.socket,
        service,
        args.stats,
        args.once,
        ready=lambda: print(f"ready {json.dumps(service.info())}", flush=True),
    )


if __name__ == "__main__":
    main()
