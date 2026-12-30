//! Offline ethcap-1 execution. The inspector observes actual retirement order,
//! including nested calls. Only compact inputs survive into the batch streams.
use super::*;
use alloy_consensus::{
    proofs, transaction::SignerRecoverable, Header, Receipt, ReceiptEnvelope, Transaction,
    TxEnvelope,
};
use alloy_eips::{
    eip2718::Decodable2718, eip2935::HISTORY_STORAGE_ADDRESS, eip4788::BEACON_ROOTS_ADDRESS,
    eip4895::Withdrawal, eip7002::WITHDRAWAL_REQUEST_PREDEPLOY_ADDRESS,
    eip7251::CONSOLIDATION_REQUEST_PREDEPLOY_ADDRESS, eip7892::BPO2_BASE_UPDATE_FRACTION,
};
use revm::{
    context::{BlockEnv, TxEnv},
    context_interface::ContextTr,
    database::InMemoryDB,
    interpreter::{
        interpreter_types::Jumps, CallInputs, CallOutcome, CreateInputs, CreateOutcome, Interpreter,
    },
    primitives::{hardfork::SpecId, hex, Bytes},
    Context, DatabaseCommit, InspectCommitEvm, InspectSystemCallEvm, Inspector, MainBuilder,
    MainContext,
};
use std::collections::BTreeMap;

pub(super) struct Step {
    pub pc: u32,
    pub frame: u32,
    pub op: u8,
    pub gas: u32,
    pub remaining: u32,
    pub sp: u16,
    pub next_sp: u16,
}
pub(super) struct Access {
    pub addr: u32,
    pub diff: [u32; 8],
    pub signs: u8,
}
impl Access {
    pub(super) fn new(addr: u32, old: U256, new: U256) -> Self {
        let mut signs = 0;
        let diff = std::array::from_fn(|i| {
            let limb = |x: U256| (x.as_limbs()[i / 2] >> (32 * (i % 2))) as u32;
            let (v, b) = limb(new).overflowing_sub(limb(old));
            signs |= (b as u8) << i;
            v
        });
        Self { addr, diff, signs }
    }
}
#[derive(Default)]
struct Frame {
    id: u32,
    stack: Vec<U256>,
    memory: Vec<u8>,
    undo: usize,
    pending: Option<(usize, usize)>,
}

#[derive(Default)]
pub(super) struct Trace {
    pub steps: Vec<Step>,
    pub access: [Vec<Access>; 5],
    pub alu: Vec<(u32, U256, U256, U256, bool)>,
    pub mul: Vec<(u32, U256, U256)>,
    pub pairs: Vec<(u32, U256, U256)>,
    pub nodes: Vec<(B256, u8, usize)>,
    pub accounts: Vec<(Address, alloy_trie::TrieAccount, alloy_trie::TrieAccount)>,
    pub receipts: Vec<(u64, u64, [u8; 256], [u8; 256])>,
    pub sha: Vec<hashes::Block>,
    pub signatures: Vec<(B256, [u8; 65], Address, u8)>,
    pub kzg: Vec<[u8; 192]>,
    pub operands: Vec<U256>,
    pub messages: Vec<Vec<u8>>,
    pub gas_limit: u32,
    pub withdrawals_root: B256,
    frames: Vec<Frame>,
    next_frame: u32,
    args: [U256; 3],
    values: BTreeMap<(u32, Address, U256), (u32, U256)>,
    undo: Vec<((u32, Address, U256), U256)>,
    epoch: u32,
}

impl Trace {
    pub fn hash(&mut self, msg: &[u8]) {
        self.messages.push(msg.to_vec());
    }
    fn enter(&mut self, addr: Address) {
        let id = self.next_frame;
        self.next_frame += 1;
        self.access[4].push(Access::new(
            id,
            U256::ZERO,
            U256::from_be_slice(addr.as_slice()),
        ));
        self.frames.push(Frame {
            id,
            undo: self.undo.len(),
            ..Frame::default()
        });
    }
    fn exit(&mut self, success: bool) {
        let frame = self.frames.pop().expect("balanced REVM calls");
        if !success {
            for (key, old) in self.undo.drain(frame.undo..).rev() {
                let (id, v) = self.values.get_mut(&key).unwrap();
                self.access[2 + usize::from(key.0 != 0)].push(Access::new(*id, *v, old));
                *v = old;
            }
        }
        if self.frames.is_empty() {
            self.undo.clear();
            self.epoch += 1;
        }
    }
    fn memory(&mut self, it: &Interpreter) {
        let frame = self.frames.last_mut().unwrap();
        if let Some((off, len)) = frame.pending.take() {
            let bytes = it.memory.context_memory();
            if len == 0 || off.saturating_add(len) > bytes.len() {
                return;
            }
            let end = (off + len).next_multiple_of(32);
            if frame.memory.len() < end {
                frame.memory.resize(end, 0);
            }
            for p in (off / 32 * 32..end).step_by(32) {
                let old = &mut frame.memory[p..p + 32];
                let new = &bytes[p..p + 32];
                // Allocate distinct physical windows for each call frame.
                let addr = (frame.id << 19) | (p as u32 / 32);
                self.access[1].push(Access::new(
                    addr,
                    U256::from_le_slice(old),
                    U256::from_le_slice(new),
                ));
                old.copy_from_slice(new);
            }
        }
    }
    fn stack(&mut self, it: &Interpreter, start: usize) {
        let frame = self.frames.last_mut().unwrap();
        let s = it.stack.data();
        if frame.stack.len() < s.len() {
            frame.stack.resize(s.len(), U256::ZERO);
        }
        for (i, &word) in s.iter().enumerate().skip(start) {
            if i != s.len() - 1 && i != start {
                continue;
            }
            let previous = std::mem::replace(&mut frame.stack[i], word);
            self.access[0].push(Access::new((frame.id << 10) | i as u32, previous, word));
        }
    }
}

impl<C: ContextTr> Inspector<C> for Trace {
    fn call(&mut self, ctx: &mut C, inputs: &mut CallInputs) -> Option<CallOutcome> {
        self.enter(inputs.target_address);
        let addr = inputs.bytecode_address;
        if addr[..19] == [0; 19] {
            let data = inputs.input.bytes(ctx);
            match addr[19] {
                1 if data.len() >= 128 && matches!(data[63], 27 | 28) => {
                    let mut sig = [0; 65];
                    sig[..64].copy_from_slice(&data[64..128]);
                    sig[64] = data[63] - 27;
                    let h = B256::from_slice(&data[..32]);
                    if let Ok(s) = alloy_primitives::Signature::try_from(sig.as_slice()) {
                        if let Ok(a) = s.recover_address_from_prehash(&h) {
                            self.signatures.push((h, sig, a, 0));
                        }
                    }
                }
                2 => {
                    hashes::sha_chain(&mut self.sha, hashes::IV, 0, &[&data]);
                }
                10 if data.len() == 192 => {
                    self.kzg.push(data[..].try_into().unwrap());
                    hashes::sha_chain(&mut self.sha, hashes::IV, 0, &[&data[96..144]]);
                }
                _ => {}
            }
        }
        None
    }
    fn call_end(&mut self, _: &mut C, _: &CallInputs, out: &mut CallOutcome) {
        self.exit(out.result.result.is_ok());
    }
    fn create(&mut self, _: &mut C, input: &mut CreateInputs) -> Option<CreateOutcome> {
        self.enter(input.caller());
        None
    }
    fn create_end(&mut self, _: &mut C, _: &CreateInputs, out: &mut CreateOutcome) {
        self.exit(out.result.result.is_ok());
    }
    fn step(&mut self, it: &mut Interpreter, _: &mut C) {
        self.memory(it);
        // Each retirement reads the bytecode window beginning at its PC.
        let bytes = it.bytecode.original_byte_slice();
        let pc = it.bytecode.pc().min(bytes.len());
        self.operands
            .push(U256::from_le_slice(&bytes[pc..(pc + 32).min(bytes.len())]));
        let op = it.bytecode.opcode();
        let sp = it.stack.len();
        // A CALL/CREATE places its return value on the parent's stack
        // after step_end. Record that value at resumption.
        if sp > 0 && self.frames.last().unwrap().stack.get(sp - 1) != it.stack.data().last() {
            self.stack(it, sp - 1);
        }
        let f = self.frames.last_mut().unwrap();
        let pops = revm::bytecode::OpCode::new(op).map_or(0, |o| o.inputs() as usize);
        for i in 0..pops.min(sp) {
            if (0x80..=0x9f).contains(&op) && i + 1 != pops && !(op >= 0x90 && i == 0) {
                continue;
            }
            let addr = (f.id << 10) | (sp - 1 - i) as u32;
            self.access[0].push(Access::new(addr, U256::ZERO, U256::ZERO));
        }
        self.steps.push(Step {
            pc: it.bytecode.pc() as u32,
            frame: f.id,
            gas: it.gas.remaining() as u32,
            remaining: 0,
            sp: sp as u16,
            next_sp: 0,
            op,
        });
        self.args = std::array::from_fn(|i| it.stack.peek(i).unwrap_or_default());
        let arg = |i: usize| {
            it.stack
                .peek(i)
                .unwrap_or_default()
                .saturating_to::<usize>()
        };
        f.pending = match op {
            0x51 | 0x52 => Some((arg(0), 32)),
            0x53 => Some((arg(0), 1)),
            0x20 | 0xf3 | 0xfd | 0xa0..=0xa4 => Some((arg(0), arg(1))),
            0x37 | 0x39 | 0x3e | 0x5e => Some((arg(0), arg(2))),
            0x3c => Some((arg(1), arg(3))),
            0xf1 | 0xf2 => Some((arg(5), arg(6))),
            0xf4 | 0xfa => Some((arg(4), arg(5))),
            _ => None,
        };
    }
    fn step_end(&mut self, it: &mut Interpreter, _: &mut C) {
        let cycle = self.steps.len() as u32 - 1;
        let s = self.steps.last_mut().unwrap();
        let op = s.op;
        s.remaining = it.gas.remaining() as u32;
        s.next_sp = it.stack.len() as u16;
        let [a, b, _] = self.args;
        let z = it.stack.peek(0).unwrap_or_default();
        match op {
            0x01 | 0x03 => self.alu.push((cycle, a, b, z, op == 3)),
            0x02 => self.mul.push((cycle, a, b)),
            0x16..=0x18 => self.pairs.push((cycle, a, b)),
            0x20 => {
                let (off, len) = (a.saturating_to::<usize>(), b.saturating_to::<usize>());
                if len == 0 {
                    self.hash(&[])
                } else if off.saturating_add(len) <= it.memory.len() {
                    self.hash(&it.memory.slice_len(off, len));
                }
            }
            0x54 | 0x55 | 0x5c | 0x5d => {
                let trans = op >= 0x5c;
                let key = (
                    if trans { self.epoch + 1 } else { 0 },
                    it.input.target_address,
                    a,
                );
                let next = self.values.len() as u32;
                let (id, old) = self.values.entry(key).or_insert((next, U256::ZERO));
                let new = if op & 1 == 0 { z } else { b };
                if op & 1 != 0 {
                    self.undo.push((key, *old));
                }
                self.access[2 + usize::from(trans)].push(Access::new(*id, *old, new));
                *old = new;
            }
            _ => {}
        }
        if !matches!(op, 0xf1 | 0xf2 | 0xf4 | 0xfa) {
            self.memory(it);
        }
        let outputs = revm::bytecode::OpCode::new(op).map_or(0, |o| o.outputs() as usize);
        if outputs > 0 && !matches!(op, 0xf0..=0xf2 | 0xf4 | 0xf5 | 0xfa) {
            self.stack(
                it,
                it.stack
                    .len()
                    .saturating_sub(if op >= 0x90 && op <= 0x9f { outputs } else { 1 }),
            );
        }
    }
}

fn number(v: &Value) -> Result<u64> {
    v.as_u64().ok_or_else(|| "expected integer".into())
}
fn array(v: &Value) -> Result<&[Value]> {
    Ok(v.as_array().ok_or("expected array")?)
}
fn bytes(v: &Value) -> Result<Vec<u8>> {
    Ok(hex::decode(text(v)?)?)
}

pub(super) fn run(height: u64, dir: &Path) -> Result<(Fixture, Trace)> {
    let child = dir.join(height.to_string());
    let dir = if child.is_dir() { &child } else { dir };
    let first = height.checked_sub(256).ok_or("missing ancestor history")?;
    let j: Value = serde_json::from_reader(fs::File::open(dir.join("block.json"))?)?;
    if j["format"] != "ethcap-1"
        || j["chainId"] != 1
        || j["fork"] != "bpo2"
        || j["number"] != height
        || array(&j["headers"])?.len() != 257
    {
        return Err("invalid ethcap envelope".into());
    }
    let mut db = InMemoryDB::default();
    let mut trace = Trace::default();
    // The anchor starts with a zero operand register.
    trace.operands.push(U256::ZERO);
    let mut headers = vec![];
    for (i, raw) in array(&j["headers"])?.iter().enumerate() {
        let data = bytes(raw)?;
        let h: Header = alloy_rlp::decode_exact(&data)?;
        if h.number != first + i as u64
            || (i > 0
                && db.cache.block_hashes.get(&U256::from(h.number - 1)) != Some(&h.parent_hash))
        {
            return Err("invalid ancestor link".into());
        }
        db.cache
            .block_hashes
            .insert(U256::from(h.number), keccak256(&data));
        trace.hash(&data);
        headers.push(h);
    }
    let h = &headers[256];
    let hash = h.hash_slow();
    if bytes(&j["hash"])? != hash.0 || db.cache.block_hashes.get(&U256::from(height)) != Some(&hash) {
        return Err("ethcap hash differs from the encoded header".into());
    }
    let mut statement = [0u8; 96];
    statement[..32].copy_from_slice(blake3::Hash::from_hex(FIXTURE_CONFIG)?.as_bytes());
    statement[32..64].copy_from_slice(h.parent_hash.as_slice());
    statement[64..].copy_from_slice(hash.as_slice());
    let f = Fixture {
        number: height,
        gas: h.gas_used,
        roots: [headers[255].state_root.0, hash.0, h.state_root.0],
        statement,
    };
    if pinned(height)?.is_some_and(|pin| pin != f) {
        return Err("header differs from Osaka fixture".into());
    }
    let state = trie::State::load(dir, &f, &j, &mut db, &mut trace)?;
    for (addr, a) in &db.cache.accounts {
        for (&k, &v) in &a.storage {
            trace.values.insert((0, *addr, k), (0, v));
        }
    }
    for (i, (id, initial)) in trace.values.values_mut().enumerate() {
        *id = i as u32;
        if !initial.is_zero() {
            trace.access[2].push(Access::new(*id, U256::ZERO, *initial));
        }
    }
    let mut withdrawals = vec![];
    for v in array(&j["withdrawals"])? {
        withdrawals.push(Withdrawal {
            index: number(&v["index"])?,
            validator_index: number(&v["validator"])?,
            address: text(&v["address"])?.parse()?,
            amount: number(&v["amount"])?,
        });
    }
    let mut txs = vec![];
    for raw in array(&j["transactions"])? {
        let data = bytes(raw)?;
        let mut p = &data[..];
        txs.push(TxEnvelope::decode_2718(&mut p)?);
        if !p.is_empty() {
            return Err("trailing transaction bytes".into());
        }
        trace.hash(&data);
    }
    let receipts = array(&j["receipts"])?;
    if txs.len() != receipts.len()
        || proofs::calculate_transaction_root(&txs) != h.transactions_root
        || Some(proofs::calculate_withdrawals_root(&withdrawals)) != h.withdrawals_root
    {
        return Err("body root mismatch".into());
    }
    let mut block = BlockEnv {
        number: U256::from(h.number),
        timestamp: U256::from(h.timestamp),
        beneficiary: h.beneficiary,
        gas_limit: h.gas_limit,
        basefee: h.base_fee_per_gas.ok_or("missing base fee")?,
        prevrandao: Some(h.mix_hash),
        ..Default::default()
    };
    block.set_blob_excess_gas_and_price(
        h.excess_blob_gas.ok_or("missing excess blob gas")?,
        BPO2_BASE_UPDATE_FRACTION,
    );
    let ctx = Context::mainnet()
        .with_db(db)
        .with_block(block)
        .modify_cfg_chained(|c| c.set_spec_and_mainnet_gas_params(SpecId::OSAKA));
    let mut evm = ctx.build_mainnet_with_inspector(trace);
    let mut gas = 0u64;
    let mut bloom = [0u8; 256];
    let mut envelopes = vec![];
    for (address, input) in [
        (
            BEACON_ROOTS_ADDRESS,
            h.parent_beacon_block_root.ok_or("missing beacon root")?,
        ),
        (HISTORY_STORAGE_ADDRESS, h.parent_hash),
    ] {
        let r = evm.inspect_system_call(address, input.0.into())?;
        if !r.result.is_success() {
            return Err("system prelude failed".into());
        }
        evm.ctx.db_mut().commit(r.state);
    }
    for (i, tx) in txs.iter().enumerate() {
        let caller = tx.recover_signer()?;
        let mut sig = tx.signature().as_bytes();
        sig[64] = tx.signature().v() as u8;
        evm.inspector
            .signatures
            .push((tx.signature_hash(), sig, caller, 1));
        for auth in tx.authorization_list().unwrap_or_default() {
            let mut sig = auth.signature()?.as_bytes();
            sig[64] = auth.signature()?.v() as u8;
            evm.inspector.signatures.push((
                auth.signature_hash(),
                sig,
                auth.recover_authority()?,
                2,
            ));
        }
        let env = TxEnv {
            tx_type: tx.tx_type() as u8,
            caller,
            gas_limit: tx.gas_limit(),
            gas_price: tx.max_fee_per_gas(),
            kind: tx.kind(),
            value: tx.value(),
            data: tx.input().clone(),
            nonce: tx.nonce(),
            chain_id: tx.chain_id(),
            access_list: tx.access_list().cloned().unwrap_or_default(),
            gas_priority_fee: tx.max_priority_fee_per_gas(),
            blob_hashes: tx.blob_versioned_hashes().unwrap_or_default().to_vec(),
            max_fee_per_blob_gas: tx.max_fee_per_blob_gas().unwrap_or_default(),
            authorization_list: tx
                .authorization_list()
                .unwrap_or_default()
                .iter()
                .cloned()
                .map(revm::context_interface::either::Either::Left)
                .collect(),
        };
        let r = evm.inspect_tx_commit(env)?;
        let used = r.gas_used();
        gas = gas.checked_add(used).ok_or("gas overflow")?;
        let rec = &receipts[i];
        let logs = array(&rec["logs"])?;
        if number(&rec["cumulativeGasUsed"])? != gas
            || number(&rec["type"])? != tx.tx_type() as u64
            || number(&rec["status"])? != u64::from(r.is_success())
            || logs.len() != r.logs().len()
        {
            return Err(format!("receipt #{i} mismatch at {gas} gas").into());
        }
        for (a, b) in logs.iter().zip(r.logs()) {
            let topics = array(&a["topics"])?;
            if bytes(&a["address"])? != b.address.as_slice()
                || bytes(&a["data"])? != b.data.data.as_ref()
                || topics.len() != b.data.topics().len()
            {
                return Err("log differs".into());
            }
            for (x, y) in topics.iter().zip(b.data.topics()) {
                if bytes(x)? != y.as_slice() {
                    return Err("topic differs".into());
                }
            }
        }
        let receipt = Receipt {
            status: r.is_success().into(),
            cumulative_gas_used: gas,
            logs: r.logs().to_vec(),
        }
        .with_bloom();
        let before = bloom;
        for (v, x) in bloom.iter_mut().zip(receipt.logs_bloom.as_slice()) {
            *v |= *x;
        }
        evm.inspector
            .receipts
            .push((gas - used, used, before, *receipt.logs_bloom.0));
        envelopes.push(ReceiptEnvelope::from_typed(tx.tx_type(), receipt));
    }
    if gas != f.gas
        || h.logs_bloom.as_slice() != bloom
        || proofs::calculate_receipt_root(&envelopes) != h.receipts_root
    {
        return Err("computed gas, receipt root or bloom mismatch".into());
    }
    for addr in [
        WITHDRAWAL_REQUEST_PREDEPLOY_ADDRESS,
        CONSOLIDATION_REQUEST_PREDEPLOY_ADDRESS,
    ] {
        let r = evm.inspect_system_call(addr, Bytes::new())?;
        if !r.result.is_success() {
            return Err("request system call failed".into());
        }
        evm.ctx.db_mut().commit(r.state);
    }
    for wd in withdrawals {
        let db = evm.ctx.db_mut();
        let mut info = db.load_account(wd.address)?.info().unwrap_or_default();
        info.balance += wd.amount_wei();
        db.insert_account_info(wd.address, info);
    }
    let mut trace = evm.inspector;
    state.finish(evm.ctx.db_mut(), &f, &mut trace)?;
    trace.gas_limit = h.gas_limit.try_into()?;
    trace.withdrawals_root = h.withdrawals_root.ok_or("no withdrawals root")?;
    Ok((f, trace))
}
