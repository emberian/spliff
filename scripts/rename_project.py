#!/usr/bin/env python3
"""Update the display title and checkout example with a single atomic replacement."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

sys.dont_write_bytecode = True
from hygiene_audit import matches

ROOT = Path(__file__).resolve().parents[1]
TITLE = re.compile(r"^# [^\n]+$", re.MULTILINE)
CHECKOUT = re.compile(r"^cd [a-z0-9]+(?:-[a-z0-9]+)*$", re.MULTILINE)


def rename(name, slug):
    if not (1 <= len(name) <= 80 and name[0].isalnum() and name == name.strip()
            and all(c.isalnum() or c in " .+-" for c in name)):
        raise ValueError("use a plain display name of up to 80 characters")
    if len(slug) > 100 or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug):
        raise ValueError("use lowercase letters, digits and single hyphens for the slug")
    if matches(f"{name}\n{slug}".encode()):
        raise ValueError("name or slug failed the publication rules")

    path = ROOT / "README.md"
    directory = os.open(ROOT, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("README must be a regular file")
        old = path.read_text(encoding="utf-8")
        updated, titles = TITLE.subn(f"# {name}", old)
        updated, checkouts = CHECKOUT.subn(f"cd {slug}", updated)
        if titles != 1 or checkouts != 1 or not updated.startswith(f"# {name}\n"):
            raise ValueError("expected one top-level title and one checkout example")
        if old == updated:
            return
        fd, temporary = tempfile.mkstemp(dir=ROOT, prefix=".rename-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                os.fchmod(fd, stat.S_IMODE(path.stat().st_mode))
                stream.write(updated)
                stream.flush()
                os.fsync(fd)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    finally:
        os.close(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--slug", required=True)
    args = parser.parse_args()
    try:
        rename(args.name, args.slug)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Project title set to {args.name} ({args.slug})")
