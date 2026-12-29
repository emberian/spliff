// Alter the actual RLP root branch without changing the sort order of the
// node file. The failure should be a missing authenticated trie root.
package main

import (
	"bytes"
	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/crypto"
	"github.com/ethereum/go-ethereum/rlp"
	"io"
	"os"
	"sort"
)

func main() {
	b, e := io.ReadAll(os.Stdin)
	if e != nil {
		panic(e)
	}
	root := common.HexToHash(os.Args[1])
	nodes := map[common.Hash][]byte{}
	list := []common.Hash{}
	changed := false
	for len(b) > 0 {
		_, _, r, e := rlp.Split(b)
		if e != nil {
			panic(e)
		}
		v := b[:len(b)-len(r)]
		b = r
		h := crypto.Keccak256Hash(v)
		if h == root {
			var children []rlp.RawValue
			if rlp.DecodeBytes(v, &children) != nil || len(children) != 17 || len(children[0]) != 33 {
				panic("root not full branch")
			}
			children[0][7] ^= 1
			v, e = rlp.EncodeToBytes(children)
			if e != nil {
				panic(e)
			}
			h = crypto.Keccak256Hash(v)
			changed = true
		}
		nodes[h] = v
		list = append(list, h)
	}
	if !changed {
		panic("root absent")
	}
	sort.Slice(list, func(i, j int) bool { return bytes.Compare(list[i][:], list[j][:]) < 0 })
	for _, h := range list {
		if _, e := os.Stdout.Write(nodes[h]); e != nil {
			panic(e)
		}
	}
}
