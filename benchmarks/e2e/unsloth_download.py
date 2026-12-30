#!/usr/bin/env python3
"""Download the original pair and optional Q8_0 embedding table. Python 3.11+."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REV = "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"
FRONT = f"https://huggingface.co/{REPO}/resolve/{REV}/"
FILES = {
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf":
        "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf":
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file":
        "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec",
}
CHUNK = 32 << 20


def fetch(root, name, size, jobs):
    dst = root / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    log = tmp.with_suffix(".ranges")
    if not dst.exists():
        done = set(map(int, log.read_text().split())) if tmp.exists() and log.exists() else set()
        with tmp.open("r+b" if tmp.exists() else "w+b") as out, log.open("a") as journal:
            out.truncate(size)

            def read(start):
                end = min(size, start + CHUNK) - 1
                request = Request(FRONT + name, headers={"Range": f"bytes={start}-{end}"})
                for attempt in range(7):
                    try:
                        with urlopen(request, timeout=120) as response:
                            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                                raise ValueError("invalid range response")
                            data = response.read(CHUNK + 1)
                            if len(data) != end + 1 - start:
                                raise ValueError("short response")
                        break
                    except Exception as error:
                        if attempt == 6:
                            raise
                        print(start, error, flush=True)
                        time.sleep(2 ** attempt)
                if os.pwrite(out.fileno(), data, start) != len(data):
                    raise OSError("short write")
                return start

            with ThreadPoolExecutor(jobs) as pool:
                for offset in pool.map(read, (i for i in range(0, size, CHUNK) if i not in done)):
                    print(offset, file=journal, flush=True)
                    if offset % (1 << 30) == 0:
                        print(name, offset, "/", size, flush=True)
            os.fsync(out.fileno())
    with (dst if dst.exists() else tmp).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != FILES[name]:
            raise ValueError(f"SHA-256 failed for {name}")
    if not dst.exists():
        tmp.rename(dst)
        log.unlink()
    print(name, "verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--with-q8", action="store_true")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    with urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true") as response:
        model = json.load(response)
    if model["sha"] != REV:
        raise ValueError("wrong revision")
    (root / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    (root / "REVISION").write_text(REV + "\n")
    for name in ["README.md", "engram/README.md", "LICENSE"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        with urlopen(FRONT + name) as response:
            (root / name).write_bytes(response.read())
    metadata = {f["rfilename"]: f for f in model["siblings"]}
    checksums = ""
    for name, digest in FILES.items():
        if name.startswith("engram/") and not args.with_q8:
            continue
        if metadata[name]["lfs"]["sha256"] != digest:
            raise ValueError(f"unexpected digest for {name}")
        fetch(root, name, metadata[name]["size"], args.jobs)
        checksums += f"{digest}  {name}\n"
        (root / "SHA256SUMS").write_text(checksums)


if __name__ == "__main__":
    main()
