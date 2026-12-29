#!/usr/bin/env python3
"""Fail closed on private content, unreadable paths or generated files."""
import os
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 5_000_000
BLOCK = 256 * 1024

# Split literals so the rule definitions can themselves pass the same scan.
# Every rule applies to relative paths and raw content, without file exclusions.
RULES = {
    "local path": [
        ("/Users/", "ember"), ("claude", "-tmp"), (".dww-", "xb", "us"),
        (".local/share/", "toke", "man"),
    ],
    "machine": [
        ("pers", "vati"), ("hb", "ox"), ("es", "park"), ("dregg-", "burst"),
        ("192.", "168."),
    ],
    "internal identifier": [
        ("toke", "man"), ("xb", "us"), ("swarm", "-build"), ("swarm", "-slot"),
        ("bench", "-mode"), ("ast", "ra_opt"), ("ast", "ra_", "co", "lab"),
        ("ast", "ra_", "pers", "vati"), ("halcy", "oxai"), ("cmr", "x64"),
        ("lunar", ".town"), ("sub", "carbon"), ("PROM", "PT.md"),
    ],
}
PATTERNS = [(category, "".join(parts).lower().encode())
            for category, group in RULES.items() for parts in group]
OVERLAP = max(len(word) for _, word in PATTERNS) - 1
BUILD_DIRS = {"target", ".lake"}
ARTIFACTS = {".a", ".o", ".olean", ".proof", ".pyc", ".dylib", ".spv", ".xclbin"}


def matches(data):
    folded = data.lower()
    return {label for label, word in PATTERNS if word in folded}


def scan_file(path):
    issues = set()
    count = 0
    tail = b""
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while chunk := stream.read(BLOCK):
            count += len(chunk)
            window = tail + chunk
            issues.update(matches(window))
            tail = window[-OVERLAP:]
        after = os.fstat(stream.fileno())
    if count > LIMIT:
        issues.add("file exceeds 5 MB")
    if path.suffix.lower() in ARTIFACTS:
        issues.add("compiled or generated artifact")
    if count != before.st_size or before.st_mtime_ns != after.st_mtime_ns:
        issues.add("file changed during audit")
    return issues, count


def audit(root):
    errors = files = size = 0

    def reject(path, reason):
        nonlocal errors
        errors += 1
        print(f"FAIL {str(path.relative_to(root))!r} ({reason})", file=sys.stderr)

    def visit(directory):
        nonlocal files, size
        try:
            children = sorted(directory.iterdir())
        except OSError as exc:
            reject(directory, exc.strerror)
            return
        for path in children:
            if path.name == ".git":
                continue
            issues = matches(os.fsencode(path.relative_to(root)))
            try:
                mode = path.lstat().st_mode
                if stat.S_ISDIR(mode):
                    if path.name.lower() in BUILD_DIRS:
                        issues.add("build directory")
                    visit(path)
                elif stat.S_ISREG(mode):
                    found, length = scan_file(path)
                    files += 1
                    size += length
                    issues.update(found)
                else:
                    issues.add("symlink or special file")
            except OSError as exc:
                issues.add(exc.strerror)
            if issues:
                reject(path, ", ".join(sorted(issues)))

    visit(root)
    if not files:
        reject(root, "no files scanned")
    status = "FAIL" if errors else "PASS"
    print(f"{status}  {files} files, {size} bytes scanned, {errors} violations")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(audit(ROOT))
