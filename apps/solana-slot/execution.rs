//! One VM pass per transaction. Each wave depends only on earlier waves.
//! Every read follows the previous write. Every write follows all previous readers.
use super::*;
use solana_account::AccountSharedData;
use solana_sbpf::witness::{finish, start, Trace};
use solana_transaction::sanitized::SanitizedTransaction;
use std::cell::RefCell;
use std::sync::OnceLock;

pub struct Plan {
    txs: Vec<SanitizedTransaction>,
    waves: Vec<Vec<usize>>,
    pub writable: HashSet<Address>,
    recent: Vec<bool>,
    pub loaded: usize,
    initial: HashMap<Address, [u32; 10]>,
    reference: OnceLock<Reference>,
}

impl Plan {
    pub fn build(
        svm: &mut LiteSVM,
        records: &ledger::Entries,
        programs: &HashSet<Address>,
        queue: &[[u8; 32]],
    ) -> Self {
        let txs: Vec<_> = records
            .txs
            .par_iter()
            .map(|tx| svm.sanitize_transaction(tx.clone(), false).unwrap())
            .collect();
        let mut locks = HashMap::<Address, (usize, usize)>::new();
        let mut waves: Vec<Vec<usize>> = vec![];
        let mut writable = HashSet::new();
        let mut needed = HashSet::new();
        let mut recent = vec![];
        for (i, tx) in txs.iter().enumerate() {
            let msg = tx.message();
            let hash = msg.recent_blockhash().to_bytes();
            recent.push(queue.iter().rev().take(151).any(|h| *h == hash));
            let keys = msg.account_keys();
            let mut level = 0;
            for (j, k) in keys.iter().enumerate() {
                if let Some(&(write, access)) = locks.get(k) {
                    level = level.max(if msg.is_writable(j) { access } else { write });
                }
                if programs.contains(k) {
                    needed.insert(*k);
                }
            }
            for (j, k) in keys.iter().enumerate() {
                let lock = locks.entry(*k).or_default();
                lock.1 = lock.1.max(level + 1);
                if msg.is_writable(j) {
                    writable.insert(*k);
                    lock.0 = level + 1;
                }
            }
            if waves.len() == level {
                waves.push(vec![]);
            }
            waves[level].push(i);
        }
        let mut needed: Vec<_> = needed.into_iter().collect();
        needed.sort();
        for k in &needed {
            let acc = svm.get_account(k).unwrap();
            svm.set_account(*k, acc).expect("load ELF");
        }
        let initial = locks
            .keys()
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|k| (*k, port(k, svm.accounts_db().inner.get(k))))
            .collect();
        Self {
            initial,
            reference: OnceLock::new(),
            txs,
            waves,
            writable,
            recent,
            loaded: needed.len(),
        }
    }
}

#[derive(Default)]
pub struct Stats {
    pub ok: usize,
    pub breakdown: [f64; 4],
    pub b3: Vec<[u32; 48]>,
    pub ports: Vec<[u32; 10]>,
    pub lt: Vec<[u64; 4]>,
    pub cu: u64,
    pub counters: Vec<u32>,
    pub pre_lattice: Vec<u8>,
    pub post_lattice: Vec<u8>,
    pub cpi: usize,
    pub fees: Vec<[u64; 4]>,
    pub waves: usize,
    pub texts: HashSet<usize>,
    pub rom: Vec<u8>,
    pub counts: [u64; 4],
    pub steps: u64,
    pub memory: usize,
    pub traces: Vec<Trace>,
    pub privileges: Vec<u8>,
    pub arithmetic: usize,
    pub pda: Vec<[u8; 33]>,
    pub digest: String,
    pub changed: usize,
    pub tx_changes: usize,
}
thread_local! { static PDAS: RefCell<Vec<[u8;33]>> = const {RefCell::new(Vec::new())}; }

thread_local! { static DEBITS: RefCell<Vec<[u64;3]>> = const {RefCell::new(Vec::new())}; }

#[no_mangle]
extern "C" fn slot_debit(before: u64, fee: u64, after: u64) {
    DEBITS.with_borrow_mut(|v| v.push([before, fee, after]));
}

// The staged address crate calls this for bump attempts as well as successful PDAs.
// Check the sign-masked y separately from the Edwards decompression test.
#[no_mangle]
unsafe extern "C" fn slot_pda(data: *const u8, len: usize, digest: *const u8, on_curve: bool) {
    let bytes = std::slice::from_raw_parts(data, len);
    let d = ledger::hash(&[bytes]);
    assert!(bytes.ends_with(b"ProgramDerivedAddress"));
    assert_eq!(d, std::slice::from_raw_parts(digest, 32));
    let mut y = d;
    y[31] &= 127;
    let mut prime = [255; 32];
    prime[0] = 237;
    prime[31] = 127;
    assert!(y.iter().rev().lt(prime.iter().rev()), "noncanonical PDA y");
    assert_eq!(
        curve25519_dalek::edwards::CompressedEdwardsY(d)
            .decompress()
            .is_some(),
        on_curve
    );
    let mut point = [0; 33];
    point[..32].copy_from_slice(&d);
    point[32] = on_curve as u8;
    PDAS.with_borrow_mut(|v| v.push(point));
}

// Track overlapping byte ranges between VM/syscall boundaries. The first read of
// each byte is an initial value. Syscalls can change guest bytes out of band.
type Word = (u64, u64, u64);
#[derive(Default)]
struct Shadow {
    // Two-level page table for the five guest regions. Allocate only touched
    // pages and use epochs to invalidate bytes on CPI, syscall and tx entry.
    pages: Vec<Option<Box<[Word]>>>,
    epoch: u64,
}
thread_local! {static SHADOW: RefCell<Shadow> = RefCell::default();}
impl Shadow {
    fn memory(&mut self, trace: &Trace, mutation: &str) -> usize {
        if self.pages.is_empty() {
            self.pages.resize_with(5 << 16, || None);
        }
        let mut epoch = self.epoch.checked_add(1).unwrap();
        let stale = mutation == "stale_read";
        let mut count = 0;
        for &[packed, value] in trace.accesses.rows() {
            if packed == 0 {
                epoch = epoch.checked_add(1).unwrap();
                continue;
            }
            let op = packed >> 56;
            let addr = packed & ((1 << 40) - 1);
            let n = [4, 2, 1, 8][((op >> 3) & 3) as usize];
            let mut i = 0;
            while i < n {
                let p = addr + i;
                let bits = 8 * (p % 8);
                let width = (n - i).min(8 - p % 8);
                let mask = (u64::MAX >> (64 - width * 8)) << bits;
                let page = self.pages[(p >> 16) as usize]
                    .get_or_insert_with(|| vec![Word::default(); 8192].into_boxed_slice());
                let (at, known, word) = &mut page[(p as usize & 65535) / 8];
                if *at != epoch {
                    *at = epoch;
                    *known = 0;
                }
                let mut next = ((value >> (8 * i)) << bits) & mask;
                if op & 7 == 1 {
                    let same = mask & *known;
                    if stale && same != 0 {
                        next ^= 1 << same.trailing_zeros();
                    }
                    assert_eq!((*word ^ next) & same, 0, "stale memory read");
                }
                *word = (*word & !mask) | next;
                *known |= mask;
                i += width;
            }
            count += 1;
        }
        self.epoch = epoch;
        count
    }
}

impl Plan {
    pub fn execute(
        &self,
        base: &LiteSVM,
        mutation: &str,
        buffers: &mut Vec<Trace>,
        self_check: bool,
    ) -> (Stats, LiteSVM) {
        let initial = Instant::now();
        let mut svm = base.clone();
        let mut stats = Stats {
            waves: self.waves.len(),
            counters: vec![0; self.txs.len()],
            fees: vec![[0; 4]; self.txs.len()],
            ..Stats::default()
        };
        buffers.resize_with(self.txs.len(), Trace::default);
        let mut records = vec![String::new(); self.txs.len()];
        let mut bus = Bus::default();
        let mut failed = false;
        let mut seen = HashSet::new();
        stats.breakdown[0] = ms(initial);
        for wave in &self.waves {
            let timer = Instant::now();
            let mut pending: Vec<_> = wave
                .iter()
                .map(|&i| (i, std::mem::take(&mut buffers[i])))
                .collect();
            if pending.len() > 2 {
                pending.sort_by_key(|(_, trace)| std::cmp::Reverse(trace.fetched.rows().len()));
            }
            let run = |(i, storage): (usize, Trace)| {
                let tx = &self.txs[i];
                start(storage);
                PDAS.with_borrow_mut(Vec::clear);
                DEBITS.with_borrow_mut(Vec::clear);
                let (r, payer) = svm.capture_execute(tx, self.recent[i]);
                let trace = finish();
                let debits = DEBITS.with(|d| d.take());
                let pda = PDAS.with(|p| p.take());

                (i, r, payer, trace, pda, debits)
            };
            let mut result: Vec<_> = if wave.len() > 1 {
                pending.into_par_iter().map(run).collect()
            } else {
                pending.into_iter().map(run).collect()
            };
            result.sort_by_key(|x| x.0);
            stats.breakdown[1] += ms(timer);
            let commit = Instant::now();
            for (i, r, payer, trace, pda, debits) in result {
                let tx = &self.txs[i];
                let msg = tx.message();
                let payer = payer.expect("missing payer");
                assert!(r.included && payer == *msg.fee_payer() && msg.is_writable(0));
                assert!(seen.insert(*tx.signature()), "duplicate transaction");
                let ok = r.tx_result.is_ok();
                let fee = r.fee;
                let actual = svm.get_balance(&payer).unwrap();
                let &[[before, observed_fee, debit]] = debits.as_slice() else {
                    panic!("expected one fee debit")
                };
                assert!(before == actual && fee == observed_fee, "fee payer input");
                assert!(
                    before >= fee && debit.checked_add(fee) == Some(before),
                    "fee overflow"
                );
                let keys = msg.account_keys();
                let nonce = tx.get_durable_nonce().copied();
                stats.ok += ok as usize;
                stats.cu += r.compute_units_consumed;
                let sigs = tx.signatures().len();
                assert!((1..=256).contains(&sigs) && r.compute_units_consumed < 1 << 21);
                stats.counters[i] = (r.compute_units_consumed as u32) | ((sigs as u32 - 1) << 21);
                for calls in &r.inner_instructions {
                    let mut depth = 1;
                    for call in calls {
                        assert!(
                            call.stack_height >= 2
                                && call.stack_height <= depth + 1
                                && (call.instruction.program_id_index as usize) < keys.len(),
                            "CPI frame"
                        );
                        depth = call.stack_height;
                        stats.cpi += 1;
                    }
                }
                records[i] = format!(
                    "{i} {:?} {} {fee} {} {:?}\n",
                    r.tx_result, r.compute_units_consumed, r.included, r.inner_instructions
                );
                for k in keys.iter() {
                    bus.read(base, &svm, k, seen.len() as u32, self.initial[k]);
                }
                svm.capture_commit(tx, r, Some(payer));
                for (j, k) in keys.iter().enumerate() {
                    let preserve = !msg.is_writable(j) || (!ok && *k != payer && Some(*k) != nonce);
                    bus.write(&svm, k, preserve, ok, &mut stats.fees);
                }
                if !ok {
                    let mut after = svm.get_balance(&payer).unwrap_or_default();
                    if mutation == "rollback" && !failed {
                        after = actual;
                    }
                    failed = true;
                    assert_eq!(after, debit, "rollback payer");
                }
                // The committed payer row always represents the debit. For a
                // failed transaction the rollback balance was checked above.
                let mut row = [before, fee, debit, 6 | u64::from(!ok)];
                if mutation == "success_after" && ok {
                    row = [10000, 5000, u64::MAX, 6];
                }
                if (mutation == "fee_wrap" && ok) || (mutation == "failed_fee_wrap" && !ok) {
                    row[0] = 0;
                    row[2] = 0u64.wrapping_sub(fee);
                }
                stats.fees[i] = row;
                for (a, b) in stats.counts.iter_mut().zip(trace.vm) {
                    *a += b;
                }

                stats.privileges.extend_from_slice(&trace.privileges);
                stats.steps += trace.fetched.rows().len() as u64;
                stats.arithmetic += trace.arithmetic.rows().len();
                buffers[i] = trace;
                stats.pda.extend(pda);
            }
            stats.breakdown[2] += ms(commit);
        }
        let digest_start = Instant::now();
        stats.traces = std::mem::take(buffers);
        let (memory, ports) = rayon::join(
            || {
                stats
                    .traces
                    .par_iter()
                    .map(|trace| SHADOW.with_borrow_mut(|s| s.memory(trace, mutation)))
                    .sum()
            },
            || bus.close(&svm, mutation),
        );
        stats.memory = memory;
        stats.ports = ports;
        // Assign stable IDs in ledger order. Host pointers never enter W.
        let mut ids = HashMap::new();
        stats.rom.extend(0u32.to_le_bytes());
        let mut frames = Vec::new();
        for (tx, trace) in stats.traces.iter().enumerate() {
            for (index, version, text) in &trace.texts {
                let key = text.as_ptr() as usize;
                let id = *ids.entry(key).or_insert_with(|| {
                    stats.texts.insert(key);
                    stats.rom.extend((text.len() as u32).to_le_bytes());
                    stats.rom.extend_from_slice(text);
                    stats.texts.len() as u32 - 1
                });
                frames.extend((tx as u32).to_le_bytes());
                frames.extend((*index as u32).to_le_bytes());
                frames.extend(id.to_le_bytes());
                frames.push(*version);
            }
        }
        stats.rom[..4].copy_from_slice(&(ids.len() as u32).to_le_bytes());
        stats.rom.extend(frames);
        // Never report a cached digest for unchecked execution results.
        stats.digest = if self_check {
            self.reference
                .get_or_init(|| Reference::new(&records, &svm))
                .check(&records, &svm)
                .to_owned()
        } else {
            let state = Reference::sorted(&svm);
            Reference::hash(&records, &state)
        };
        stats.breakdown[3] = ms(digest_start);
        (stats, svm)
    }
}

// Cache the SHA-256 result only for byte-identical execution records and
// final account sets. AccountSharedData uses copy-on-write for account data.
struct Reference {
    records: Vec<String>,
    state: Vec<(Address, AccountSharedData)>,
    digest: String,
}
impl Reference {
    fn sorted(svm: &LiteSVM) -> Vec<(&Address, &AccountSharedData)> {
        let mut state: Vec<_> = svm.accounts_db().inner.iter().collect();
        state.sort_unstable_by_key(|x| x.0);
        state
    }
    fn hash(records: &[String], state: &[(&Address, &AccountSharedData)]) -> String {
        let mut digest = Sha256::new();
        for line in records {
            digest.update(line.as_bytes());
        }
        for &(k, a) in state {
            digest.update(k.as_ref());
            digest.update(a.lamports().to_le_bytes());
            digest.update(a.owner().as_ref());
            digest.update([a.executable() as u8]);
            digest.update(a.rent_epoch().to_le_bytes());
            digest.update((a.data().len() as u64).to_le_bytes());
            digest.update(a.data());
        }
        hex::encode(digest.finalize())
    }
    fn new(records: &[String], svm: &LiteSVM) -> Self {
        let state = Self::sorted(svm);
        Self {
            records: records.to_vec(),
            digest: Self::hash(records, &state),
            state: state.into_iter().map(|(k, a)| (*k, a.clone())).collect(),
        }
    }
    fn check(&self, records: &[String], svm: &LiteSVM) -> &str {
        let now = &svm.accounts_db().inner;
        assert!(
            self.records == records
                && self.state.len() == now.len()
                && self
                    .state
                    .par_iter()
                    .all(|(k, a)| same_account(Some(a), now.get(k))),
            "Agave state changed"
        );
        &self.digest
    }
}

// Each account version retains one immutable view. Reads compare against the
// actual VM view. Hash changed data once per version in parallel at close.
struct Version {
    id: u32,
    time: u32,
    account: Option<AccountSharedData>,
    index: usize,
}
#[derive(Default)]
struct Bus {
    versions: HashMap<Address, Version>,
    fingerprints: Vec<[u32; 10]>,
    pending: Vec<(usize, Address, Option<AccountSharedData>)>,
    send: Vec<(usize, u32, u32)>,
    receive: Vec<(usize, u32, u32)>,
}
fn port(key: &Address, account: Option<&AccountSharedData>) -> [u32; 10] {
    let mut h = blake3::Hasher::new();
    h.update(key.as_ref());
    if let Some(a) = account.filter(|a| a.lamports() != 0) {
        h.update(&a.lamports().to_le_bytes())
            .update(a.owner().as_ref())
            .update(&[a.executable() as u8])
            .update(a.data());
    }
    let mut msg = [0; 10];
    for (v, b) in msg[2..]
        .iter_mut()
        .zip(blake3::Hasher::finalize(&h).as_bytes().chunks_exact(4))
    {
        *v = u32::from_le_bytes(b.try_into().unwrap());
    }
    msg
}
pub fn same_account(
    a: Option<&solana_account::AccountSharedData>,
    b: Option<&solana_account::AccountSharedData>,
) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => {
            x.lamports() == y.lamports()
                && x.owner() == y.owner()
                && x.executable() == y.executable()
                && x.rent_epoch() == y.rent_epoch()
                && (std::ptr::eq(x.data(), y.data()) || x.data() == y.data())
        }
        (None, None) => true,
        _ => false,
    }
}
impl Bus {
    fn read(&mut self, base: &LiteSVM, svm: &LiteSVM, k: &Address, ts: u32, initial: [u32; 10]) {
        let id = self.versions.len() as u32;
        let v = self.versions.entry(*k).or_insert_with(|| {
            let index = self.fingerprints.len();
            self.fingerprints.push(initial);
            self.send.push((index, id, 0));
            Version {
                id,
                time: 0,
                account: base.accounts_db().inner.get(k).cloned(),
                index,
            }
        });
        assert!(v.time < ts, "account timestamp");
        assert!(
            same_account(v.account.as_ref(), svm.accounts_db().inner.get(k)),
            "account read"
        );
        self.receive.push((v.index, v.id, v.time));
        v.time = ts;
    }
    fn write(
        &mut self,
        svm: &LiteSVM,
        k: &Address,
        preserve: bool,
        ok: bool,
        fees: &mut Vec<[u64; 4]>,
    ) {
        let v = self.versions.get_mut(k).unwrap();
        let current = svm.accounts_db().inner.get(k);
        let changed = !same_account(v.account.as_ref(), current);
        if preserve {
            let was = v.account.as_ref().map_or(0, |a| a.lamports());
            let now = current.map_or(0, |a| a.lamports());
            fees.push([was, 0, now, u64::from(!ok) | (u64::from(changed) << 3)]);
            assert!(!changed, "rollback or readonly frame");
        }
        if changed {
            v.index = self.fingerprints.len();
            v.account = current.cloned();
            self.fingerprints.push([0; 10]);
            self.pending.push((v.index, *k, v.account.clone()));
        }
        self.send.push((v.index, v.id, v.time));
    }
    fn close(mut self, svm: &LiteSVM, mutation: &str) -> Vec<[u32; 10]> {
        let mut last: Vec<_> = self.versions.into_iter().collect();
        last.sort_unstable_by_key(|e| e.1.id);
        for (k, v) in last {
            assert!(
                same_account(v.account.as_ref(), svm.accounts_db().inner.get(&k)),
                "account close"
            );
            self.receive.push((v.index, v.id, v.time));
        }
        let updates: Vec<_> = self
            .pending
            .into_par_iter()
            .map(|(i, k, a)| (i, port(&k, a.as_ref())))
            .collect();
        for (i, h) in updates {
            self.fingerprints[i] = h;
        }
        let expand = |(index, id, ts): (usize, u32, u32)| {
            let mut row = self.fingerprints[index];
            row[0] = id;
            row[1] = ts;
            row
        };
        assert_eq!(self.send.len(), self.receive.len());
        // Align the two independently produced multisets by the unique
        // version key. Each matched pair occupies one committed column.
        rayon::join(
            || self.send.par_sort_unstable_by_key(|&(_, id, ts)| (id, ts)),
            || {
                self.receive
                    .par_sort_unstable_by_key(|&(_, id, ts)| (id, ts))
            },
        );
        let mut rows: Vec<_> = self
            .send
            .into_iter()
            .zip(self.receive)
            .flat_map(|(a, b)| [expand(a), expand(b)])
            .collect();
        if mutation == "account_bus" {
            rows[1][4] ^= 1;
        }
        rows
    }
}
