// Package main exports a stateless Osaka replay. All buffers live only for
// the duration of the C call. The verifier supplies no filesystem paths.
package main

/*
#include <stdint.h>
extern void collect(uint32_t,void*,size_t);
*/
import "C"
import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/common/hexutil"
	"github.com/ethereum/go-ethereum/consensus"
	"github.com/ethereum/go-ethereum/consensus/beacon"
	"github.com/ethereum/go-ethereum/consensus/ethash"
	"github.com/ethereum/go-ethereum/core"
	"github.com/ethereum/go-ethereum/core/rawdb"
	"github.com/ethereum/go-ethereum/core/state"
	"github.com/ethereum/go-ethereum/core/types"
	"github.com/ethereum/go-ethereum/core/vm"
	"github.com/ethereum/go-ethereum/crypto"
	"github.com/ethereum/go-ethereum/params"
	"github.com/ethereum/go-ethereum/rlp"
	"github.com/ethereum/go-ethereum/trie"
	"github.com/ethereum/go-ethereum/triedb"
	"math/big"
	"runtime/debug"
	"time"
	"unsafe"
)

type H = common.Hash
type A = common.Address
type header = types.Header
type chain struct {
	tip    *header
	nums   map[uint64]*header
	hashes map[H]*header
	eng    consensus.Engine
}

func (c *chain) Config() *params.ChainConfig        { return params.MainnetChainConfig }
func (c *chain) Engine() consensus.Engine           { return c.eng }
func (c *chain) CurrentHeader() *header             { return c.tip }
func (c *chain) GetHeaderByNumber(n uint64) *header { return c.nums[n] }
func (c *chain) GetHeaderByHash(h H) *header        { return c.hashes[h] }
func (c *chain) GetHeader(h H, n uint64) *header {
	if b := c.hashes[h]; b != nil && b.Number.Uint64() == n {
		return b
	}
	return nil
}
func check(err error) {
	if err != nil {
		panic(err)
	}
}
func need(ok bool, s string) {
	if !ok {
		panic(s)
	}
}
func enc(v any) []byte { b, e := rlp.EncodeToBytes(v); check(e); return b }

type capture struct {
	Number, ChainID       uint64
	Fork, Format          string
	Hash                  H
	Headers, Transactions []hexutil.Bytes
	Withdrawals           []struct {
		Address                  A
		Index, Validator, Amount uint64
	}
	Receipts []struct {
		CumulativeGasUsed, Status, Type uint64
		Logs                            []struct {
			Address A
			Topics  []H
			Data    hexutil.Bytes
		}
	}
	Touched []struct {
		Address A
		Slots   []H
	}
}

func send[T any](id uint32, v []T) {
	if len(v) > 0 {
		C.collect(C.uint32_t(id), unsafe.Pointer(&v[0]), C.size_t(len(v)*int(unsafe.Sizeof(v[0]))))
	}
}

var le = binary.LittleEndian

func hashRows(t *trace, label int, b []byte) H {
	h := crypto.Keccak256Hash(b)
	t.hashes = le.AppendUint32(t.hashes, uint32(label))
	t.hashes = le.AppendUint32(t.hashes, uint32(len(b)))
	t.hashes = append(t.hashes, h[:]...)
	t.hashes = append(t.hashes, b...)
	t.perms[label] += len(b)/136 + 1
	return h
}
func (t *trace) derive(l int, vals types.DerivableList) H {
	return types.DeriveSha(vals, trie.NewStackTrie(func(_ []byte, h H, b []byte) { need(hashRows(t, l, b) == h, "ordered MPT hash") }))
}
func (t *trace) signature(hash H, r, s *big.Int, v byte, want A, kind byte) {
	var sig [65]byte
	r.FillBytes(sig[:32])
	s.FillBytes(sig[32:64])
	sig[64] = v
	pub, e := crypto.Ecrecover(hash[:], sig[:])
	check(e)
	h := hashRows(t, 9, pub[1:])
	need(common.BytesToAddress(h[12:]) == want, "ECDSA recovery mismatch")
	t.sigs = append(t.sigs, signature{hash, common.BigToHash(r), common.BigToHash(s), H(pub[1:33]), H(pub[33:]), v, kind, [6]byte{}})
}

type signature struct {
	Z, R, S, X, Y H
	V, Kind       byte
	Pad           [6]byte
}

func (t *trace) authenticate(tx *types.Transaction, signer types.Signer, raw []byte) {
	from, e := types.Sender(signer, tx)
	check(e)
	v, r, s := tx.RawSignatureValues()
	p := byte(v.Uint64())
	var prefix []byte
	if tx.Type() != 0 {
		prefix = []byte{tx.Type()}
		raw = raw[1:]
	}
	var a []rlp.RawValue
	check(rlp.DecodeBytes(raw, &a))
	a = a[:len(a)-3]
	if tx.Type() == 0 {
		if tx.Protected() {
			p -= byte(35 + 2*tx.ChainId().Uint64())
			a = append(a, enc(tx.ChainId()), enc(uint(0)), enc(uint(0)))
		} else {
			p -= 27
		}
	}
	hash := hashRows(t, 8, append(prefix, enc(a)...))
	need(hash == signer.Hash(tx), "signing RLP")
	t.signature(hash, r, s, p, from, 1)
	for _, au := range tx.SetCodeAuthorizations() {
		hash := hashRows(t, 8, append([]byte{5}, enc([]any{au.ChainID, au.Address, au.Nonce})...))
		need(hash == au.SigHash(), "authority RLP")
		addr, e := au.Authority()
		if e != nil {
			t.invalidAuth++
			continue
		}
		t.signature(hash, au.R.ToBig(), au.S.ToBig(), au.V, addr, 2)
		t.auth++
	}
}
func elapsed(start time.Time) float64 { return float64(time.Since(start)) / 1e6 }
func replay(files [4][]byte) {
	start := time.Now()
	var cap capture
	check(json.Unmarshal(files[0], &cap))
	need(cap.Format == "ethcap-1" && cap.Fork == "bpo2" && cap.ChainID == 1 && len(cap.Headers) == 257, "ethcap envelope")
	t := newTrace()
	c := &chain{nil, map[uint64]*header{}, map[H]*header{}, beacon.New(ethash.NewFaker())}
	for _, raw := range cap.Headers {
		b := new(header)
		check(rlp.DecodeBytes(raw, b))
		h := hashRows(t, 1, raw)
		need(b.Hash() == h, "header encoding")
		n := b.Number.Uint64()
		if c.tip != nil {
			need(c.GetHeader(b.ParentHash, n-1) == c.tip, "ancestor chain")
		}
		c.tip = b
		c.nums[n] = b
		c.hashes[h] = b
	}
	h := c.tip
	parent := c.nums[cap.Number-1]
	need(h.Number.Uint64() == cap.Number && h.Hash() == cap.Hash && parent != nil, "header identity")
	cfg := c.Config()
	rules := cfg.Rules(h.Number, true, h.Time)
	need(rules.IsOsaka && h.Difficulty.Sign() == 0 && h.UncleHash == types.EmptyUncleHash && h.ParentBeaconRoot != nil && h.RequestsHash != nil, "Osaka fields")
	check(c.eng.VerifyHeader(c, h))
	t.jt, _ = vm.LookupInstructionSet(rules)
	t.precompiles = vm.ActivePrecompiledContracts(rules)
	signer := types.MakeSigner(cfg, h.Number, h.Time)
	body := types.Body{Withdrawals: make(types.Withdrawals, 0)}
	blobs := 0
	for _, raw := range cap.Transactions {
		tx := new(types.Transaction)
		check(tx.UnmarshalBinary(raw))
		need(tx.BlobTxSidecar() == nil && tx.Hash() == hashRows(t, 12, raw), "tx bytes")
		t.authenticate(tx, signer, raw)
		body.Transactions = append(body.Transactions, tx)
		blobs += len(tx.BlobHashes())
	}
	need(uint64(blobs)*params.BlobTxBlobGasPerBlob == *h.BlobGasUsed, "blob gas")
	for _, w := range cap.Withdrawals {
		body.Withdrawals = append(body.Withdrawals, &types.Withdrawal{Index: w.Index, Validator: w.Validator, Address: w.Address, Amount: w.Amount})
	}
	need(len(body.Withdrawals) <= 16 && t.derive(5, types.Withdrawals(body.Withdrawals)) == *h.WithdrawalsHash, "withdrawals root")
	need(t.derive(6, types.Transactions(body.Transactions)) == h.TxHash, "transaction root")
	b := types.NewBlockWithHeader(h).WithBody(body)
	disk := rawdb.NewMemoryDatabase()
	defer disk.Close()
	var sizes [4]int
	var post [][]byte
	for i := 1; i < 4; i++ {
		var last H
		for raw := files[i]; len(raw) > 0; {
			kind, content, rest, e := rlp.Split(raw)
			check(e)
			data := raw[:len(raw)-len(rest)]
			raw = rest
			if i == 1 {
				need(kind != rlp.List, "code RLP")
				data = content
			} else {
				need(kind == rlp.List, "node RLP")
			}
			hash := hashRows(t, i+1, data)
			if i == 2 && hash == parent.Root {
				fmt.Printf("PRE_ROOT offset=%d length=%d\n", len(files[i])-len(raw)-len(data), len(data))
			}
			need(bytes.Compare(last[:], hash[:]) < 0, "node/code order")
			last = hash
			sizes[i]++
			switch i {
			case 1:
				rawdb.WriteCode(disk, hash, data)
			case 2:
				rawdb.WriteLegacyTrieNode(disk, hash, data)
			case 3:
				post = append(post, data)
			}
		}
	}
	// ethcap stores deletion siblings only when a short path must be merged.
	// A surviving opaque branch is named in the post-state extension.
	extensions := make(map[H]byte)
	for _, node := range post {
		var parts []rlp.RawValue
		check(rlp.DecodeBytes(node, &parts))
		if len(parts) != 2 {
			continue
		}
		var path []byte
		check(rlp.DecodeBytes(parts[0], &path))
		if len(path) == 0 || path[0] >= 32 {
			continue
		}
		var child H
		if rlp.DecodeBytes(parts[1], &child) == nil {
			extensions[child] = path[len(path)-1] & 15
		}
	}
	trie.EthcapBranch = func(child H, nibble byte) bool {
		v, ok := extensions[child]
		if !ok || v != nibble {
			return false
		}
		fmt.Printf("OPAQUE_BRANCH child=%s nibble=%x\n", child, nibble)
		return true
	}
	defer func() { trie.EthcapBranch = nil }()
	tr := triedb.NewDatabase(disk, triedb.HashDefaults)
	defer tr.Close()
	db := state.NewDatabase(tr, nil)
	s, e := state.New(parent.Root, db)
	check(e)
	t.db = s
	t.initial, e = state.New(parent.Root, db)
	check(e)
	slots, present, existingSlots := 0, 0, 0
	for _, a := range cap.Touched {
		hashRows(t, 10, a.Address[:])
		if s.Exist(a.Address) {
			present++
			existingSlots += len(a.Slots)
		}
		for _, k := range a.Slots {
			hashRows(t, 10, k[:])
			s.GetState(a.Address, k)
			slots++
		}
	}
	check(s.Error())
	pre := elapsed(start)
	result, e := core.NewStateProcessor(c).Process(b, s, vm.Config{Tracer: t.hooks()})
	check(e)
	check(s.Error())
	run := elapsed(start)
	check(core.NewBlockValidator(cfg, nil).ValidateState(b, s, result, false))
	check(s.Error())
	need(t.derive(7, result.Receipts) == h.ReceiptHash, "receipt root")
	need(len(cap.Receipts) == len(result.Receipts), "receipt count")
	bad := 0
	for i, r := range result.Receipts {
		rec := cap.Receipts[i]
		need(r.Status == rec.Status && r.CumulativeGasUsed == rec.CumulativeGasUsed && r.Type == byte(rec.Type) && len(r.Logs) == len(rec.Logs), "receipt mismatch")
		if r.Status == 0 {
			bad++
		}
		for j, l := range r.Logs {
			v := rec.Logs[j]
			need(l.Address == v.Address && bytes.Equal(l.Data, v.Data) && bytes.Equal(enc(l.Topics), enc(v.Topics)), "log mismatch")
		}
	}
	t.closeState()
	root, e := s.Commit(cap.Number, true, true)
	check(e)
	need(root == h.Root, "computed root")
	check(tr.Commit(root, false))
	for _, node := range post {
		need(bytes.Equal(rawdb.ReadLegacyTrieNode(disk, crypto.Keccak256Hash(node)), node), "post node absent from computed trie")
	}
	need(t.systems == 4 && len(t.frames) == 0, "system / frame balance")
	out := append(append(append([]byte{}, parent.Root[:]...), cap.Hash[:]...), root[:]...)
	out = le.AppendUint64(out, result.GasUsed)
	send(0, out)
	fmt.Printf("BLOCK %d parent=%s hash=%s computed_post=%s gas=%d tx=%d failed=%d logs=%d withdrawals=%d systems=%d touched=%d slots=%d codes=%d pre=%d post=%d\n", cap.Number, parent.Root, cap.Hash, root, result.GasUsed, len(body.Transactions), bad, len(result.Logs), len(body.Withdrawals), t.systems, len(cap.Touched), slots, sizes[1], sizes[2], sizes[3])
	fmt.Printf("ROOTS transactions=%s receipts=%s withdrawals=%s requests=%s\n", h.TxHash, h.ReceiptHash, *h.WithdrawalsHash, *h.RequestsHash)
	fmt.Printf("PRESENT accounts=%d slots=%d\n", present, existingSlots)
	t.report()
	finish := elapsed(start)
	t.export()
	fmt.Printf("REPLAY_MS decode_auth_pre=%.3f process_trace=%.3f roots_post=%.3f transfer=%.3f\n", pre, run-pre, finish-run, elapsed(start)-finish)
}

//export RunBlock
func RunBlock(p unsafe.Pointer, n C.size_t) (ok C.int) {
	defer func() {
		if v := recover(); v != nil {
			fmt.Println("REJECT execution", v)
			ok = 0
		}
	}()
	data := unsafe.Slice((*byte)(p), int(n))
	var f [4][]byte
	for i := range f {
		l := le.Uint64(data)
		f[i] = data[8 : 8+l]
		data = data[8+l:]
	}
	need(len(data) == 0, "capture framing")
	replay(f)
	// The C++ collector owns copies of all trace sections at this boundary.
	debug.FreeOSMemory()
	return 1
}
func main() {}
