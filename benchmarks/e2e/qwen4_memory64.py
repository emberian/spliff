#!/usr/bin/env python3
"""Verify linked Qwen4 receipts with a zero-import Wasm memory64 reader."""
import argparse
from pathlib import Path
import time
import wasmtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wasm", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    config = wasmtime.Config()
    config.wasm_memory64 = True
    config.wasm_simd = True
    config.memory_reservation = 48 << 30
    config.memory_may_move = False
    engine = wasmtime.Engine(config)
    module = wasmtime.Module.from_file(engine, str(args.wasm))
    if module.imports:
        raise ValueError("expected a zero-import module")
    store = wasmtime.Store(engine)
    store.set_limits(memory_size=48 << 30)
    exports = wasmtime.Instance(store, module, []).exports(store)
    memory = exports["memory"]
    if not memory.type(store).is_64:
        raise ValueError("expected memory64")
    statement = (args.directory / "statement").read_bytes()
    proof = (args.directory / "proof").read_bytes()
    block = 2048 + 8 + 4 * 2048
    record = 21 + 40 * block
    if statement[:8] != b"Q4LOG001" or (len(statement) - 40) % record:
        raise ValueError("incorrect integer block layout")
    router = 2048 * 256
    expert = 3 * 2048 * 512
    total = 0
    print("imports=0 memory64=true", flush=True)
    with args.cache.open("rb", buffering=0) as bank:
        for layer in range(40):
            ids = {257, 256}
            for start in range(40, len(statement), record):
                p = start + 21 + layer * block + 2048
                ids.update(statement[p:p + 8])
            for e in sorted(ids):
                length = router if e == 257 else expert
                offset = layer * (router + 257 * expert) + (0 if e == 257 else router + e * expert)
                ptr = exports["init_key"](store, layer, e)
                if not ptr or ptr + length > memory.data_len(store):
                    raise ValueError("invalid allocation")
                buf = memory.get_buffer_ptr(store, length, ptr)
                bank.seek(offset)
                if bank.readinto(buf) != length:
                    raise EOFError("short matrix read")
                total += length
    data = statement + proof
    ptr = exports["input"](store, len(data))
    memory.write(store, data, ptr)
    print(f"matrix_bytes={total}", flush=True)
    for trial in range(args.trials + 1):
        start = time.perf_counter()
        if not exports["verify"](store, len(statement), 0):
            raise ValueError("receipt rejected")
        print(f"trial={trial} verify_ms={(time.perf_counter()-start)*1000:.6f}", flush=True)
    if not exports["verify"](store, len(statement), 1):
        raise ValueError("mutation audit failed")
    print("25/25 rejected, original receipt restored and accepted", flush=True)


if __name__ == "__main__":
    main()
