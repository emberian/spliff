#!/usr/bin/env python3
"""Fail closed on private content, unreadable paths or generated files."""
import hashlib
import os
from pathlib import Path
import re
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 5_000_000
# The 19 Osaka templates share one canonical verification key. Pin the
# entire oversized fixture and still run all path and content checks.
OSAKA_SIZE = 12_389_743
OSAKA_SHA256 = "b0953ced35898fbbe2c941de1d1a4097892fa9afa786c617010529b56a00e842"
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
        ("bench", "-mode"), ("halcy", "oxai"), ("cmr", "x64"),
        ("lunar", ".town"), ("sub", "carbon"), ("PROM", "PT.md"),
    ],
}
# These two also occur inside ordinary identifiers (a BLAS enum spells the
# first), so they count only when no letter adjoins them.
WHOLE = [("ast", "ra"), ("co", "lab")]
RULES["internal identifier"] += WHOLE
PATTERNS = [(category, "".join(parts).lower().encode())
            for category, group in RULES.items() for parts in group]
BOUNDED = {"".join(parts).encode(): re.compile(rb"(?<![a-z])" + "".join(parts).encode() + rb"(?![a-z])")
           for parts in WHOLE}

# A word written as character escapes or as a hex dump yields the same
# octets once compiled or read, so every such spelling is decoded and matched too.
ESCAPE = re.compile(
    rb"\\[xX]([0-9a-fA-F]{2})|\\u\{([0-9a-fA-F]{1,6})\}|\\U([0-9a-fA-F]{8})|\\u([0-9a-fA-F]{4})"
    rb"|%([0-9a-fA-F]{2})|&#[xX]([0-9a-fA-F]{1,6});|\\([0-7]{1,3})|&#([0-9]{1,7});")
GAP = rb"[\s,:;-]{1,16}(?:0[xX])?"
DUMP = re.compile(rb"[0-9a-fA-F]{2}(?:" + GAP + rb"[0-9a-fA-F]{2}){3,}")
PAIR = re.compile(rb"(?:0[xX])?([0-9a-fA-F]{2})")
HEX = re.compile(rb"[0-9a-fA-F]{8,}")
# The widest spelling of one character is twenty octets: a 0x byte and sixteen separators.
OVERLAP = 20 * max(len(word) for _, word in PATTERNS) - 1
BUILD_DIRS = {"target", ".lake"}
ARTIFACTS = {".a", ".o", ".olean", ".proof", ".pyc", ".dylib", ".spv", ".xclbin"}
BANNED_CPP_EXTS = {".cpp", ".cc", ".hpp", ".mm", ".inc"}
BANNED_STAGERS = {"stage.py", "generate_cap.py", "compact36.py"}
SINGLETON_DEFS = [
    ("VerifierKey", re.compile(r"\bpub\s+struct\s+VerifierKey\b")),
    ("Transcript", re.compile(r"\bpub\s+struct\s+Transcript\b")),
    ("SpliffProof", re.compile(r"\bpub\s+struct\s+SpliffProof\b")),
    ("rice_unpack", re.compile(r"\bpub\s+fn\s+rice_unpack\b")),
    ("prove_relation", re.compile(r"\bpub\s+fn\s+prove_relation\b")),
]


def octet(match):
    index = match.lastindex
    value = int(match.group(index), 8 if index == 7 else 10 if index == 8 else 16)
    return bytes([value]) if value < 256 else b"?"


def spellings(data):
    """Return the data followed by every octet string its escapes and hex dumps spell."""
    parts = [data]
    if b"\\" in data or b"%" in data or b"&#" in data:
        parts.append(ESCAPE.sub(octet, data))
    for run in DUMP.findall(data):
        parts.append(bytes.fromhex(b"".join(PAIR.findall(run)).decode()))
    for run in HEX.findall(data):
        # Either nibble alignment may hold the text.
        for digits in (run[:len(run) & ~1], run[1:][:(len(run) - 1) & ~1]):
            parts.append(bytes.fromhex(digits.decode()))
    return b"\0".join(parts)


def matches(data):
    folded = spellings(data).lower()
    return {label for label, word in PATTERNS
            if (BOUNDED[word].search(folded) if word in BOUNDED else word in folded)}


def scan_file(path):
    issues = set()
    count = 0
    tail = b""
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        osaka = path.parts[-2:] == ("srel", "osaka_evm.srel")
        digest = hashlib.sha256() if osaka else None
        while chunk := stream.read(BLOCK):
            if digest is not None:
                digest.update(chunk)
            count += len(chunk)
            window = tail + chunk
            issues.update(matches(window))
            tail = window[-OVERLAP:]
        after = os.fstat(stream.fileno())
    if digest is not None:
        if count != OSAKA_SIZE or digest.hexdigest() != OSAKA_SHA256:
            issues.add("Osaka relation differs from the pinned fixture")
    elif count > LIMIT:
        issues.add("file exceeds 5 MB")
    if path.suffix.lower() in ARTIFACTS:
        issues.add("compiled or generated artifact")
    if count != before.st_size or before.st_mtime_ns != after.st_mtime_ns:
        issues.add("file changed during audit")
    return issues, count


def audit(root, v03_strict=False):
    errors = files = size = 0
    seen_defs = {name: [] for name, _ in SINGLETON_DEFS}

    def reject(path, reason):
        nonlocal errors
        errors += 1
        print(f"FAIL {str(path.relative_to(root))!r} ({reason})", file=sys.stderr)

    is_git_worktree = (root / ".git").exists()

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
            if is_git_worktree and path.name.lower() in BUILD_DIRS and path.is_dir():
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
                    if v03_strict:
                        if path.suffix.lower() in BANNED_CPP_EXTS:
                            issues.add("banned C++/ObjC++ source in v0.3 unified tree")
                        if path.name in BANNED_STAGERS:
                            issues.add("banned text-surgery staging script in v0.3 unified tree")
                        if path.suffix == ".rs":
                            text = path.read_text(encoding="utf-8", errors="replace")
                            for name, pat in SINGLETON_DEFS:
                                if pat.search(text):
                                    seen_defs[name].append(str(path.relative_to(root)))
                else:
                    issues.add("symlink or special file")
            except OSError as exc:
                issues.add(exc.strerror)
            if issues:
                reject(path, ", ".join(sorted(issues)))

    visit(root)
    if v03_strict:
        for name, locs in seen_defs.items():
            if len(locs) > 1:
                errors += 1
                print(f"FAIL duplicate {name} across {locs}", file=sys.stderr)
    if not files:
        reject(root, "no files scanned")
    status = "FAIL" if errors else "PASS"
    print(f"{status}  {files} files, {size} bytes scanned, {errors} violations")
    return int(bool(errors))


if __name__ == "__main__":
    args = sys.argv[1:]
    strict = "--legacy" not in args
    targets = [Path(a).resolve() for a in args if a not in ("--v03-strict", "--legacy")] or [ROOT]
    rc = 0
    for t in targets:
        rc |= audit(t, v03_strict=strict)
    sys.exit(rc)
