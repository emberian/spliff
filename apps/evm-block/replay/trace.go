package main

import (
	"bytes"
	"fmt"
	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/core/state"
	"github.com/ethereum/go-ethereum/core/tracing"
	"github.com/ethereum/go-ethereum/core/types"
	"github.com/ethereum/go-ethereum/core/vm"
	"github.com/ethereum/go-ethereum/crypto"
	"github.com/holiman/uint256"
	"math/big"
	"strings"
)

type step struct {
	Frame, PC, Gas, Cost, Mem uint32
	Sp                        uint16
	Op, Fault                 byte
}
type port struct {
	Key         uint64
	Clock, Mode uint32
	Value       H
}
type alu struct {
	Clock, Op  uint32
	A, B, C, Z H
}
type account struct {
	Address     A
	Kind, Epoch uint32
	Slot        H
}
type change struct {
	Id, Frame, Clock, Mode uint32
	Old, New               H
}
type call struct {
	Id, Parent, In, Out, Typ, Status, Gas, Spent uint32
	From, To                                     A
	Input, Output, Code                          H
}
type frame struct {
	id                    uint32
	checkpoint            int
	seen                  bool
	input                 []byte
	prev                  step
	clock                 uint32
	delta, push           int
	args                  [7]H
	outputOff, outputSize int
}
type trace struct {
	db                                                                                                                                    *state.StateDB
	initial                                                                                                                               *state.StateDB
	jt                                                                                                                                    vm.JumpTable
	precompiles                                                                                                                           vm.PrecompiledContracts
	hashes                                                                                                                                []byte
	perms                                                                                                                                 [16]int
	sigs                                                                                                                                  []signature
	steps                                                                                                                                 []step
	ports                                                                                                                                 []port
	arith                                                                                                                                 []alu
	calls                                                                                                                                 []call
	frames                                                                                                                                []*frame
	rom                                                                                                                                   []byte
	pcs                                                                                                                                   []byte
	accountIDs                                                                                                                            map[account]uint32
	accounts                                                                                                                              []account
	changes                                                                                                                               []change
	journal                                                                                                                               []int
	systemSteps, systems, auth, invalidAuth, epoch, failed, reverts, oog, child, code, txcode, undo, sundo, aligned, unaligned, delegated int
	preCount                                                                                                                              map[A]int
	hist                                                                                                                                  [256]int
}

func newTrace() *trace {
	return &trace{steps: make([]step, 0, 1300000), ports: make([]port, 0, 2100000), arith: make([]alu, 0, 220000), hashes: make([]byte, 0, 20000000), accountIDs: map[account]uint32{}, preCount: map[A]int{}}
}
func (t *trace) export() {
	send(1, t.steps)
	send(2, t.ports)
	send(3, t.arith)
	send(4, t.calls)
	send(5, t.accounts)
	send(6, t.changes)
	send(7, t.hashes)
	send(8, t.sigs)
	send(9, t.rom)
	send(10, t.pcs)
}
func (t *trace) report() {
	fmt.Printf("TRACE opcodes=%d frames=%d code_frames=%d tx_code_frames=%d nested=%d failed_frames=%d revert=%d oog=%d delegation_entries=%d ports=%d alu=%d aligned=%d unaligned=%d world_keys=%d world_events=%d undos=%d storage_undos=%d\n", len(t.steps), len(t.calls), t.code, t.txcode, t.child, t.failed, t.reverts, t.oog, t.delegated, len(t.ports), len(t.arith), t.aligned, t.unaligned, len(t.accounts), len(t.changes), t.undo, t.sundo)
	pc := 0
	for _, n := range t.preCount {
		pc += n
	}
	fmt.Printf("FRAMES ordinary=%d precompile=%d selfdestruct=%d system=%d tx_steps=%d\n", len(t.calls)-pc-t.hist[255]-t.systems, pc, t.hist[255], t.systems, len(t.steps)-t.systemSteps)
	fmt.Printf("SIG total=%d auth=%d invalid_auth=%d precompiles=%v\n", len(t.sigs), t.auth, t.invalidAuth, t.preCount)
	fmt.Printf("KECCAK [0 headers code pre post wd tx receipts signing pubkey keys op rawtx newcode calls other] %v\n", t.perms)
	fmt.Print("HIST")
	for x, n := range t.hist {
		if n > 0 {
			fmt.Printf(" %02x=%d", x, n)
		}
	}
	fmt.Println()
}

func (t *trace) top() *frame { return t.frames[len(t.frames)-1] }
func (t *trace) birth() uint32 {
	if len(t.frames) > 0 {
		return t.top().id
	}
	return 0
}
func (t *trace) enter(depth int, typ byte, from, to A, input []byte, gas uint64, value *big.Int) {
	need(depth == len(t.frames), "frame depth")
	parent := t.birth()
	id := uint32(len(t.calls) + 1)
	if parent != 0 {
		t.child++
	}
	f := &frame{id: id, checkpoint: len(t.journal), input: bytes.Clone(input)}
	t.calls = append(t.calls, call{Id: id, Parent: parent, In: uint32(len(t.steps)), Typ: uint32(typ), Gas: uint32(gas), From: from, To: to, Input: crypto.Keccak256Hash(input)})
	t.frames = append(t.frames, f)
}
func (t *trace) exit(depth int, out []byte, gas uint64, err error, rev bool) {
	f := t.top()
	c := &t.calls[f.id-1]
	c.Spent = uint32(gas)
	c.Out = uint32(len(t.steps))
	c.Output = crypto.Keccak256Hash(out)
	if pc := t.precompiles[c.To]; pc != nil && !f.seen && c.Typ != 0xff {
		t.preCount[c.To]++
		value, _, e := vm.RunPrecompiledContract(pc, bytes.Clone(f.input), uint64(c.Gas), nil)
		need(bytes.Equal(value, out) && (e == nil) == (err == nil), "precompile replay")
		t.pcs = le.AppendUint32(t.pcs, f.id)
		for _, a := range [][]byte{f.input, out} {
			t.pcs = le.AppendUint32(t.pcs, uint32(len(a)))
			t.pcs = append(t.pcs, a...)
		}
		if c.To == (A{19: 1}) && len(out) == 32 {
			b := common.RightPadBytes(f.input, 128)
			t.signature(H(b[:32]), new(big.Int).SetBytes(b[64:96]), new(big.Int).SetBytes(b[96:128]), b[63]-27, A(out[12:]), 3)
		}
	}
	if rev {
		t.failed++
		c.Status = 1
		if strings.Contains(err.Error(), "revert") {
			t.reverts++
			c.Status = 2
		}
		if strings.Contains(err.Error(), "out of gas") {
			t.oog++
			c.Status = 3
		}
		for i := len(t.journal) - 1; i >= f.checkpoint; i-- {
			w := t.changes[t.journal[i]]
			w.Old, w.New = w.New, w.Old
			w.Mode = 2
			w.Clock = uint32(len(t.steps))
			t.changes = append(t.changes, w)
			t.undo++
			if t.accounts[w.Id].Kind == 1 {
				t.sundo++
				if t.sundo <= 4 {
					fmt.Printf("STORAGE_UNDO event=%d writer=%d reverted_frame=%d depth=%d reason=%v slot=%s\n", len(t.changes)-1, w.Frame, f.id, depth, err, t.accounts[w.Id].Slot)
				}
			}
		}
		t.journal = t.journal[:f.checkpoint]
	}
	t.frames = t.frames[:depth]
	if depth == 0 {
		t.journal = t.journal[:0]
	}
}
func (t *trace) world(kind uint32, addr A, key, before, after H, write bool, creator bool) {
	a := account{Address: addr, Kind: kind, Slot: key}
	if kind == 2 {
		a.Epoch = uint32(t.epoch)
	}
	id, ok := t.accountIDs[a]
	if !ok {
		id = uint32(len(t.accounts))
		t.accountIDs[a] = id
		t.accounts = append(t.accounts, a)
		val := t.readWorld(t.initial, a)
		t.changes = append(t.changes, change{id, 0, 0, 3, val, val})
	}
	mode := uint32(0)
	if write {
		mode = 1
		if len(t.frames) > 0 {
			t.journal = append(t.journal, len(t.changes))
			// CREATE increments the creator's nonce in the parent checkpoint.
			if creator {
				t.top().checkpoint++
			}
		}
	}
	t.changes = append(t.changes, change{id, t.birth(), uint32(len(t.steps)), mode, before, after})
}
func (t *trace) readWorld(db *state.StateDB, a account) H {
	switch a.Kind {
	case 1:
		return db.GetState(a.Address, a.Slot)
	case 2:
		return H{}
	case 3:
		return db.GetBalance(a.Address).Bytes32()
	case 4:
		return common.BigToHash(new(big.Int).SetUint64(db.GetNonce(a.Address)))
	case 5:
		return crypto.Keccak256Hash(db.GetCode(a.Address))
	}
	panic("unknown world key")
}
func (t *trace) closeState() {
	for id, a := range t.accounts {
		if a.Kind != 2 {
			val := t.readWorld(t.db, a)
			t.changes = append(t.changes, change{uint32(id), 0, uint32(len(t.steps)), 4, val, val})
		}
	}
	check(t.initial.Error())
	check(t.db.Error())
}
func (t *trace) hooks() *tracing.Hooks {
	return &tracing.Hooks{
		OnEnter: t.enter, OnExit: t.exit, OnOpcode: t.op,
		OnFault: func(_ uint64, _ byte, _, _ uint64, _ tracing.OpContext, _ int, _ error) {
			t.steps[len(t.steps)-1].Fault = 2
		},
		OnTxStart:         func(_ *tracing.VMContext, _ *types.Transaction, _ A) { t.epoch++ },
		OnSystemCallStart: func() { t.systems++; t.epoch++ },
		OnStorageChange:   func(a A, k, b, n H) { t.world(1, a, k, b, n, true, false) },
		OnBalanceChange: func(a A, b, n *big.Int, _ tracing.BalanceChangeReason) {
			t.world(3, a, H{}, common.BigToHash(b), common.BigToHash(n), true, false)
		},
		OnNonceChangeV2: func(a A, b, n uint64, r tracing.NonceChangeReason) {
			t.world(4, a, H{}, common.BigToHash(new(big.Int).SetUint64(b)), common.BigToHash(new(big.Int).SetUint64(n)), true, r == tracing.NonceChangeContractCreator)
		},
		OnCodeChange: func(a A, b H, _ []byte, n H, code []byte) {
			need(hashRows(t, 13, code) == n, "installed code")
			t.world(5, a, H{}, b, n, true, false)
		},
	}
}

// Mode 0 consumes a cell, 1 assigns it. For RAM the upper bytes encode
// [start,end) within an aligned 32-byte word. Copy reads precede writes.
func (t *trace) stack(f *frame, clock uint32, index int, mode uint32, v H) {
	t.ports = append(t.ports, port{1<<56 | uint64(f.id)<<32 | uint64(index), clock, mode, v})
}
func (t *trace) memory(f *frame, clock uint32, mem []byte, off, n int, mode uint32) {
	if n == 0 {
		return
	}
	need(off >= 0 && n >= 0 && off+n <= 128<<20, "memory bound")
	for i := off &^ 31; i < off+n; i += 32 {
		var v H
		if i < len(mem) {
			copy(v[:], mem[i:])
		}
		lo, hi := max(0, off-i), min(32, off+n-i)
		t.ports = append(t.ports, port{2<<56 | uint64(f.id)<<32 | uint64(i/32), clock, mode | uint32(lo<<8|hi<<16), v})
	}
}
func small(h H) int { return int(new(uint256.Int).SetBytes(h[:]).Uint64()) }
func (t *trace) finish(f *frame, st []uint256.Int, mem, ret []byte, addr A) {
	p := f.prev
	op := p.Op
	clock := f.clock
	need(len(st) == int(p.Sp)+f.delta, "stack delta")
	var z H
	if f.push > 0 {
		z = st[len(st)-1].Bytes32()
		t.stack(f, clock, len(st)-1, 1, z)
		if op >= 0x90 && op <= 0x9f {
			j := len(st) - 2 - int(op-0x90)
			t.stack(f, clock, j, 1, st[j].Bytes32())
		}
	}
	if op >= 1 && op <= 0x0b || op >= 0x10 && op <= 0x1e {
		t.arith = append(t.arith, alu{clock, uint32(op), f.args[0], f.args[1], f.args[2], z})
	}
	if op == 0x20 {
		need(z == f.args[2], "KECCAK256 output")
	}
	if op == 0x54 || op == 0x5c {
		t.world(1+uint32(op-0x54)/8, addr, f.args[0], z, z, false, false)
	}
	if op == 0x5d {
		t.world(2, addr, f.args[0], f.args[2], t.db.GetTransientState(addr, f.args[0]), true, false)
	}
	if f.outputSize > 0 {
		n := f.outputSize
		if op == 0xf1 || op == 0xf2 || op == 0xf4 || op == 0xfa {
			n = min(n, len(ret))
		}
		t.memory(f, clock, mem, f.outputOff, n, 1)
	}
}
func (t *trace) op(pc uint64, op byte, gas, cost uint64, scope tracing.OpContext, ret []byte, depth int, err error) {
	f := t.top()
	st, mem := scope.StackData(), scope.MemoryData()
	addr := scope.Address()
	if !f.seen {
		f.seen = true
		t.code++
		if t.epoch > 2 && t.systems == 2 {
			t.txcode++
		}
		code := scope.ContractCode()
		c := &t.calls[f.id-1]
		c.Code = crypto.Keccak256Hash(code)
		if _, ok := types.ParseDelegation(t.db.GetCode(c.To)); ok {
			t.delegated++
		}
		t.rom = le.AppendUint32(t.rom, f.id)
		t.rom = le.AppendUint32(t.rom, uint32(len(code)))
		t.rom = append(t.rom, code...)
	} else {
		t.finish(f, st, mem, ret, addr)
	}
	s := step{f.id, uint32(pc), uint32(gas), uint32(cost), uint32(len(mem)), uint16(len(st)), op, 0}
	if err != nil {
		s.Fault = 1
	}
	t.steps = append(t.steps, s)
	t.hist[op]++
	if t.epoch <= 2 || t.systems > 2 {
		t.systemSteps++
	}
	if err != nil {
		return
	}
	clock := uint32(len(t.steps))
	pops, limit := t.jt[op].Stack()
	f.delta = 1024 - limit
	f.push = pops + f.delta
	f.prev = s
	f.clock = clock
	f.args = [7]H{}
	f.outputSize = 0
	for i := 0; i < pops; i++ {
		if op >= 0x80 && op <= 0x8f && i != pops-1 {
			continue
		}
		if op >= 0x90 && op <= 0x9f && i != 0 && i != pops-1 {
			continue
		}
		j := len(st) - 1 - i
		v := H(st[j].Bytes32())
		t.stack(f, clock, j, 0, v)
		if i < 7 {
			f.args[i] = v
		}
	}
	a := func(i int) int { return small(f.args[i]) }
	read := func(i, n int) { t.memory(f, clock, mem, i, n, 0) }
	write := func(i, n int) { f.outputOff = i; f.outputSize = n }
	switch op {
	case 0x20:
		i, n := a(0), a(1)
		read(i, n)
		data := make([]byte, n)
		if n > 0 && i < len(mem) {
			copy(data, mem[i:])
		}
		f.args[2] = hashRows(t, 11, data)
	case 0x51, 0x52:
		if a(0)%32 == 0 {
			t.aligned++
		} else {
			t.unaligned++
		}
		if op == 0x51 {
			read(a(0), 32)
		} else {
			write(a(0), 32)
		}
	case 0x53:
		write(a(0), 1)
	case 0x55:
		old := t.db.GetState(addr, f.args[0])
		t.world(1, addr, f.args[0], old, old, false, false)
	case 0x5d:
		f.args[2] = t.db.GetTransientState(addr, f.args[0])
	case 0x37, 0x39, 0x3e:
		write(a(0), a(2))
	case 0x3c:
		write(a(1), a(3))
	case 0x5e:
		read(a(1), a(2))
		write(a(0), a(2))
	case 0xf0, 0xf5:
		read(a(1), a(2))
	case 0xf1, 0xf2:
		read(a(3), a(4))
		write(a(5), a(6))
	case 0xf4, 0xfa:
		read(a(2), a(3))
		write(a(4), a(5))
	case 0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xf3, 0xfd:
		read(a(0), a(1))
	}
}
