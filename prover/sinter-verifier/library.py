"""Load a Sinter shared library on the matching native architecture."""
import ctypes as c
import sys
from pathlib import Path

word = c.c_uint64
lib = c.CDLL(str(Path(sys.argv[1]).resolve()))
lib.buffer.argtypes = [c.c_void_p, word]
lib.buffer.restype = word
lib.verify.argtypes = [c.c_void_p, word, word]
lib.verify.restype = word


def verify(pin, proof):
    heap_size, work_size = 1 << 24, 1 << 20
    heap = (word * (heap_size // 8 + 2))()
    work = (word * (work_size // 8 + 2))()
    heap[0], heap[1] = 128, heap_size
    views = (word * 8)(c.addressof(heap), heap_size - 1, heap_size, 0,
                       c.addressof(work), work_size - 1, work_size, 0)

    def load(b):
        if len(b) > 65536:
            raise ValueError("buffer too large")
        addr = lib.buffer(views, len(b) * 2 + 1)
        if not (128 <= addr <= heap_size - 24 - len(b) and addr % 8 == 0
                and heap[addr // 8 + 1] == len(b)):
            raise ValueError("unexpected packed byte array")
        c.memmove(c.addressof(heap) + addr + 24, b, len(b))
        return addr

    result = lib.verify(views, load(pin), load(proof))
    if result not in (1, 3):
        raise ValueError("unexpected tagged Bool")
    return result == 3


for name in sys.argv[2:]:
    base = Path(name)
    pin = base.with_suffix(".pin").read_bytes()
    proof = base.with_suffix(".proof").read_bytes()
    if len(pin) != 32 or not verify(pin, proof):
        raise ValueError("receipt rejected")
    for i in range(25):
        changed = bytearray(proof)
        changed[(len(proof) - 1) * i // 24] ^= 1 << (i % 8)
        if verify(pin, bytes(changed)):
            raise ValueError(f"accepted mutation {i}")
    print(base.name, "accept, 25/25 rejected")
