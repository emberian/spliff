#!/usr/bin/env python3
"""Run the full-graph SIMD128 reader beyond the Node memory64 limit."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
from time import perf_counter

import wasmtime as wt


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wasm", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--memory-gib", type=int, default=64)
    args = parser.parse_args()
    config = wt.Config()
    config.wasm_memory64 = True
    config.wasm_simd = True
    config.memory_reservation = args.memory_gib << 30
    config.memory_may_move = False
    engine = wt.Engine(config)
    module = wt.Module.from_file(engine, str(args.wasm))
    check([(i.module, i.name) for i in module.imports] == [("qwen", "page")],
          "expected the GGUF page callback")
    store = wt.Store(engine)
    store.set_limits(memory_size=args.memory_gib << 30)
    statement = (args.packet / "statement").read_bytes()
    proof = (args.packet / "proof").read_bytes()
    packet = statement + proof
    check(len(packet) < 1 << 32, "packet exceeds the reader ABI")
    with ExitStack() as stack:
        files = [stack.enter_context((args.model / "UD-Q4_K_M" /
                 f"Qwen4-35B-A3B-UD-Q4_K_M-{i:05d}-of-00002.gguf").open("rb"))
                 for i in (1, 2)]
        pages = 0
        corrupt = False

        def page(shard, offset, ptr, length):
            nonlocal pages
            if not (0 <= shard < len(files) and offset >= 0 and ptr >= 0 and
                    0 < length <= memory.data_len(store) - ptr):
                return 0
            data = bytearray(os.pread(files[shard].fileno(), length, offset))
            if len(data) != length:
                return 0
            if corrupt:
                data[0] ^= 1
            memory.write(store, data, ptr)
            pages += 1
            if os.getenv("SPLIFF_QWEN_LOG") and pages % 1024 == 0:
                print(f"Read {pages} pages, Wasm memory {memory.data_len(store) / 2**20} MiB", flush=True)
            return length

        callback = wt.Func(store, module.imports[0].type, page)
        api = wt.Instance(store, module, [callback]).exports(store)
        memory = api["memory"]
        check(memory.type(store).is_64, "expected memory64")
        base = api["input"](store, len(packet))
        memory.write(store, packet, base)

        def verify():
            return api["verify"](store, len(statement))

        def reject(index, bit=1):
            memory.write(store, bytes([packet[index] ^ bit]), base + index)
            check(verify() == 0, f"accepted mutation at {index}")
            memory.write(store, bytes([packet[index]]), base + index)

        for offset in [0, 36, len(statement)-4, len(statement), len(statement)+26*64*8]:
            reject(offset)
        for i in range(25):
            reject(len(statement) + (2*i+1)*len(proof)//50, 1 << (i % 8))
        corrupt = True
        before = pages
        check(verify() == 0 and pages == before + 1, "did not reject the first corrupt page")
        corrupt = False
        pages = 0
        start = perf_counter()
        check(verify() == 1, "valid packet rejected")
        print(f"Wasm accepted in {perf_counter()-start:.9f}s. Read {pages} pages. "
              "Rejected model, prompt, generated token, page and 25/25 proof changes.")


if __name__ == "__main__":
    main()
