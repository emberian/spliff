"""Adapt go-ethereum's deletion compaction to ethcap's opaque-branch convention.

Create a build-local overlay. Leave downloaded modules intact. Only a missing
sibling during branch collapse may be carried through unchanged and only when
there is an extension to it in the supplied child trie. See README.md.
"""
from pathlib import Path
import json, subprocess
module = subprocess.check_output(
    ["go", "list", "-m", "-f", "{{.Dir}}", "github.com/ethereum/go-ethereum"],
    cwd="replay", text=True).strip()
if not module:
    raise RuntimeError("missing Go module, run go mod download in replay/")
src=Path(module)/'trie/trie.go'
s=src.read_text()
marker='cnode, err := t.resolve(n.Children[pos], append(prefix, byte(pos)))'
if s.count(marker) != 1:
    raise ValueError("unexpected geth trie source")
s=s.replace(marker,marker+'''
                if missing, ok := err.(*MissingNodeError); ok && EthcapBranch != nil {
                    if sibling, ok := n.Children[pos].(hashNode); ok && common.BytesToHash(sibling) == missing.NodeHash && EthcapBranch(missing.NodeHash,byte(pos)) {
                        return true, &shortNode{[]byte{byte(pos)}, n.Children[pos], t.newFlag()}, nil
                    }
                }''')
s+='\nvar EthcapBranch func(common.Hash, byte) bool\n'
dest=Path('tmp/trie.go').absolute()
dest.write_text(s)
Path('tmp/overlay.json').write_text(json.dumps({'Replace':{str(src):str(dest)}}))
