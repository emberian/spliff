#!/usr/bin/env python3
"""Build a scratch Go overlay adapting go-ethereum trie deletion compaction to ethcap-1."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--go", default=os.environ.get("GO", "go"), help="Go binary")
    ap.add_argument("--replay-dir", type=Path, default=Path("replay"), help="Go module directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Scratch directory for trie.go and overlay.json")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    module = subprocess.check_output(
        [args.go, "list", "-m", "-f", "{{.Dir}}", "github.com/ethereum/go-ethereum"],
        cwd=str(args.replay_dir),
        text=True,
    ).strip()
    if not module:
        raise RuntimeError("missing Go module; run `go mod download` in replay/")

    src = Path(module) / "trie" / "trie.go"
    text = src.read_text()
    marker = "cnode, err := t.resolve(n.Children[pos], append(prefix, byte(pos)))"
    if text.count(marker) != 1:
        raise ValueError("unexpected go-ethereum trie/trie.go layout")

    patched = (
        text.replace(
            marker,
            marker
            + """
                if missing, ok := err.(*MissingNodeError); ok && EthcapBranch != nil {
                    if sibling, ok := n.Children[pos].(hashNode); ok && common.BytesToHash(sibling) == missing.NodeHash && EthcapBranch(missing.NodeHash, byte(pos)) {
                        return true, &shortNode{[]byte{byte(pos)}, n.Children[pos], t.newFlag()}, nil
                    }
                }""",
        )
        + "\nvar EthcapBranch func(common.Hash, byte) bool\n"
    )

    dest = out_dir / "trie_overlay.go"
    dest.write_text(patched)
    (out_dir / "overlay.json").write_text(json.dumps({"Replace": {str(src): str(dest)}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
