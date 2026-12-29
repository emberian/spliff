#!/usr/bin/env python3
"""Run a native benchmark from its component directory, serializing local trials."""
import fcntl
import os
from pathlib import Path
import sys

if len(sys.argv) < 2:
    sys.exit("usage: locked.py COMMAND [ARG ...]")
root = Path(__file__).resolve().parents[1]
tmp = Path.cwd() / "tmp"
tmp.mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(tmp), CLANG_MODULE_CACHE_PATH=str(tmp / "modules"),
                  XDG_CACHE_HOME=str(tmp / "cache"), PYTHONDONTWRITEBYTECODE="1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "12")
with (root / ".benchmark.lock").open("ab") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    os.set_inheritable(lock.fileno(), True)
    os.environ["BENCH_LOCK_FD"] = str(lock.fileno())
    os.execvp(sys.argv[1], sys.argv[1:])
