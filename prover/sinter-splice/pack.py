#!/usr/bin/env python3
"""Package the relocation-free sBPFv3 text as one executable PT_LOAD."""
import struct
import sys
from pathlib import Path


def pack(text):
    if not text or len(text) % 8:
        raise ValueError("unaligned text")
    entry = 1 << 32
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = struct.pack("<16sHHIQQQIHHHHHH", ident, 3, 247, 1, entry, 64, 0, 3,
                         64, 56, 1, 64, 0, 0)
    phdr = struct.pack("<IIQQQQQQ", 1, 1, 120, entry, entry, len(text), len(text), 8)
    return header + phdr + text


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    (folder / "settle.elf").write_bytes(pack((folder / "settle.bin").read_bytes()))
