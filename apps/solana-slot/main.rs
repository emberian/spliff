#![recursion_limit = "256"]
mod bank;
mod finality;
mod ledger;
mod native;
mod wire;
mod write;
use litesvm::LiteSVM;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use solana_account::{Account, ReadableAccount};
use solana_address::Address;
use solana_transaction::versioned::VersionedTransaction;
use std::{
    collections::{HashMap, HashSet},
    env, fs,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    time::Instant,
};

mod epoch;
mod execution;
use serde_json::json;
use std::path::Path;
fn take<'a>(s: &mut &'a [u8], n: usize) -> &'a [u8] {
    assert!(n <= s.len(), "truncated capture");
    let (a, b) = s.split_at(n);
    *s = b;
    a
}
fn var(s: &mut &[u8]) -> u64 {
    let mut x = 0;
    for i in 0..10 {
        let n = take(s, 1)[0];
        assert!(i < 9 || n <= 1, "overflowing varint");
        x |= ((n & 127) as u64) << (i * 7);
        if n < 128 {
            return x;
        }
    }
    panic!("bad varint")
}
fn fields(mut s: &[u8]) -> impl Iterator<Item = (u64, u64, &[u8])> {
    std::iter::from_fn(move || {
        if s.is_empty() {
            return None;
        }
        let t = var(&mut s);
        let (n, b) = match t & 7 {
            0 => (var(&mut s), &[][..]),
            1 => (
                u64::from_le_bytes(take(&mut s, 8).try_into().unwrap()),
                &[][..],
            ),
            2 => {
                let len = var(&mut s);
                (0, take(&mut s, len as usize))
            }
            _ => panic!("bad wire type {t}"),
        };
        Some((t >> 3, n, b))
    })
}
fn val(s: &[u8], tag: u64) -> u64 {
    fields(s).find(|e| e.0 == tag).unwrap().1
}
fn bytes(s: &[u8], tag: u64) -> &[u8] {
    fields(s).find(|e| e.0 == tag).unwrap().2
}
fn key(s: &[u8], tag: u64) -> Address {
    Address::try_from(bytes(s, tag)).unwrap()
}
fn word(s: &mut &[u8]) -> u32 {
    u32::from_le_bytes(take(s, 4).try_into().unwrap())
}
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

fn main() {
    let mut args = env::args().skip(1);
    let mut root = env::var("SOLCAP_DIR").ok();
    let mut slot = 0u64;
    let mut warm = 0usize;
    let mut mutation = String::new();
    let mut strict = false;
    let mut self_check = env::var("SLOT_SELF_CHECK").as_deref() == Ok("1");
    let mut output = None;
    let mut export = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--self-check" => self_check = true,
            "--cuda-export" => export = Some(args.next().expect("private staging directory")),
            "--out" => output = Some(args.next().expect("output directory")),
            "--solcap-dir" => root = args.next(),
            "--slot" => slot = args.next().unwrap().parse().unwrap(),
            "--warm" => warm = args.next().unwrap().parse().unwrap(),
            "--mutate" => mutation = args.next().unwrap(),
            "--require-finality" => strict = true,
            _ => panic!("unknown argument {arg}"),
        }
    }
    assert!(
        mutation.is_empty() || warm == 0,
        "mutations must run separately"
    );
    if let Some(dir) = &export {
        assert!(
            output.is_none() && mutation.is_empty(),
            "CUDA export is a separate mode"
        );
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .expect("create private staging directory");
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(12)
        .build_global()
        .unwrap();
    let root = root.expect("--solcap-dir or SOLCAP_DIR");
    let root = Path::new(&root);
    let dir = root.join(format!("block-{slot}"));
    let read = |ext: &str| fs::read(dir.join(format!("block-{slot}.{ext}"))).unwrap();
    let oracle: Vec<_> = include_str!("evidence.tsv")
        .lines()
        .skip(1)
        .find(|l| l.starts_with(&format!("{slot}\t")))
        .expect("unsupported slot")
        .split('\t')
        .collect();
    let start = Instant::now();
    for line in include_str!("cones/cones.sha256").lines() {
        let row: Vec<_> = line.split_whitespace().collect();
        let data = fs::read(Path::new("cones").join(row[0])).unwrap();
        assert_eq!(hex::encode(Sha256::digest(data)), row[2], "cone SHA-256");
    }
    let ctx = read("blockctx");
    let bank = bytes(&ctx, 6);
    assert_eq!(val(bank, 4), slot);
    let parent = val(bank, 5);
    let parent_hash: [u8; 32] = bytes(bank, 11).try_into().unwrap();
    let poh: [u8; 32] = bytes(bank, 10).try_into().unwrap();
    let queue: Vec<[u8; 32]> = fields(bank)
        .filter(|e| e.0 == 1)
        .map(|e| bytes(e.2, 1).try_into().unwrap())
        .collect();
    let ids: Vec<_> = fields(bytes(bank, 16)).map(|x| x.1).collect();
    let mut pre = LiteSVM::capture_features(&ids);
    pre.set_epoch_stakes(
        fields(bank)
            .filter(|x| x.0 == 17)
            .map(|x| (key(x.2, 1), val(x.2, 3))),
    )
    .unwrap();
    pre.set_latest_blockhash((*queue.last().unwrap()).into());
    let mut seen = HashSet::new();
    let mut programs = HashSet::new();
    for (_, _, b) in fields(&ctx).filter(|e| e.0 == 2) {
        let k = key(b, 1);
        assert!(seen.insert(k), "duplicate account");
        let executable = val(b, 4) != 0;
        let owner = key(b, 6);
        if executable && owner != solana_sdk_ids::native_loader::ID {
            programs.insert(k);
        }
        let data = bytes(b, 9).to_vec();
        pre.set_account_no_checks(
            k,
            Account {
                lamports: val(b, 2),
                owner,
                executable,
                data,
                rent_epoch: u64::MAX,
            }
            .into(),
        );
    }
    let mut base = pre.clone();
    base.capture_slot(slot, parent, parent_hash, None);
    let mut wire = read("wire");
    if mutation == "truncated_wire" {
        wire.pop();
    }
    let entries = read("entries");
    let footer = read("footer");
    let doc = serde_json::from_slice(&read("footer.json")).expect("footer JSON");
    let journal = fs::read(dir.join(format!("banks/block-{slot}.bank"))).expect("SBNK journal");
    let mut plan = None;
    let mut original = None;
    let mut buffers = Vec::new();
    let setup = ms(start);
    for iteration in 0..=warm {
        let t = Instant::now();
        let opened = ledger::open(root, slot, &mutation);
        assert_eq!(opened.parent, parent);
        let mut records = ledger::entries(
            &opened,
            &wire,
            &entries,
            *queue.last().unwrap(),
            poh,
            &mutation,
        );
        if mutation == "ed25519" {
            records.txs[0].signatures[0] = Default::default();
        }
        let ledger_ms = ms(t);
        assert_eq!(records.txs.len(), oracle[1].parse::<usize>().unwrap());
        if iteration == 0 {
            assert_eq!(records.txs.len(), fields(&ctx).filter(|e| e.0 == 1).count());
            plan = Some(execution::Plan::build(
                &mut base, &records, &programs, &queue,
            ));
            if self_check {
                original = Some(records.txs.clone());
            }
        }
        if let Some(txs) = &original {
            assert_eq!(txs, &records.txs);
        }
        let plan = plan.as_ref().unwrap();
        let (stats, certs) = rayon::join(
            || {
                let ((mut stats, svm, exec_ms), delta) = rayon::join(
                    || {
                        let st = Instant::now();
                        let (stats, svm) = plan.execute(&base, &mutation, &mut buffers, self_check);
                        (stats, svm, ms(st))
                    },
                    || {
                        bank::Bank::read(
                            &journal,
                            bank,
                            &pre,
                            records.sigs,
                            footer[16..48].try_into().unwrap(),
                            &mutation,
                        )
                    },
                );
                assert_eq!(hex::encode(delta.post), oracle[5]);
                (stats.changed, stats.tx_changes) =
                    delta.compare(&base, &svm, &plan.writable, &mutation);
                stats.b3 = delta.b3;
                stats.pre_lattice = delta.pre_lattice;
                stats.post_lattice = delta.post_lattice;
                stats.lt = delta.transitions;
                (stats, exec_ms)
            },
            || {
                let (_, c) = rayon::join(
                    || {
                        records.txs.par_iter().for_each(|tx| {
                            tx.verify_and_hash_message().expect("Ed25519");
                        })
                    },
                    || {
                        let registry = finality::registry(&footer, bank, &opened, &mutation);
                        let cert = registry.check(&opened, &mutation);
                        finality::crosscheck(&doc, &opened, &cert, records.txs.len(), poh);
                        assert_eq!(hex::encode(registry.root), wire::REGISTRY, "registry pin");
                        let mut same = None;
                        let mut successor = Vec::new();
                        let mut wide = registry.arithmetic(&cert, &mutation);
                        if root
                            .join(format!("blocks/shreds-{}.bin", slot + 1))
                            .exists()
                        {
                            let next = ledger::open(root, slot + 1, "");
                            assert!(
                                next.parent == slot
                                    && next.parent_id == opened.block_id
                                    && next.version == opened.version
                            );
                            let signed = registry.check(&next, "");
                            assert!(
                                signed.slot == slot && signed.id == opened.block_id,
                                "successor certificate target"
                            );
                            wide.extend(registry.arithmetic(&signed, ""));
                            same = Some(registry.report(&signed));
                            successor = next.inclusion;
                        }
                        assert!(!strict || same.is_some(), "missing same-slot finality");
                        (
                            wide,
                            successor,
                            registry.root,
                            json!({"epoch_stake_root":hex::encode(registry.root),"carried":registry.report(&cert),"same_slot":same}),
                        )
                    },
                );
                c
            },
        );
        let (stats, exec_ms) = stats;
        let (wide, successor, registry, certs) = certs;
        assert_eq!(stats.ok, oracle[2].parse::<usize>().unwrap());
        assert_eq!(stats.cu, oracle[3].parse::<u64>().unwrap());
        assert_eq!(stats.cpi, oracle[4].parse::<usize>().unwrap());
        assert_eq!(stats.digest, oracle[7], "Agave digest");
        let mut header = Vec::with_capacity(wire::HEADER);
        header.extend(slot.to_le_bytes());
        header.extend(parent.to_le_bytes());
        header.extend(parent_hash);
        header.extend(opened.block_id);
        header.extend_from_slice(&footer[16..48]);
        header.extend(poh);
        header.extend((records.txs.len() as u64).to_le_bytes());
        header.extend(stats.cu.to_le_bytes());
        header.extend(registry);
        header.push(u8::from(!successor.is_empty()));
        let body = write::prefix(records.sigs, &opened.inclusion, &successor, &stats);
        let claim = wire::Claim::new(
            wire::Shreds::new(&header, &opened.inclusion).expect("shred profile"),
            wire::binding(&header, &body),
            records.txs.len() as u64,
            stats.cu,
            records.sigs,
            &stats.pre_lattice,
            &stats.post_lattice,
        );
        let produce = output.is_some() && mutation.is_empty();
        let opening_control = matches!(
            mutation.as_str(),
            "bridge_residue"
                | "bridge_quotient"
                | "shred_payload"
                | "path_swap"
                | "cpi_opening"
                | "ed_opening"
                | "poh_link"
                | "muldiv_opening"
                | "step_opening"
                | "blake3_message"
                | "blake3_opening"
                | "ed_product"
                | "memory_link"
                | "memory_opening"
        );
        let mut proof = vec![
            0u8;
            if produce || opening_control {
                wire::MAX - body.len()
            } else {
                0
            }
        ];
        let intake_ms = ms(t);
        // Rebuild the entire slab on warm trials. Serialize just the final one.
        let staging = export.as_ref().filter(|_| iteration == warm).map(|dir| {
            let dir = Path::new(dir);
            let path = dir.join(format!(".{slot}.{}.witness", std::process::id()));
            let file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
                .expect("create private witness");
            (dir, path, file)
        });
        let mode = match &staging {
            Some((_, _, file)) => native::Mode::Export(file),
            None if export.is_some() => native::Mode::Pack,
            None => native::Mode::Prove,
        };
        let native = native::check(
            &stats,
            &wide,
            &records,
            &opened.packets,
            &claim,
            &mut proof,
            mode,
            &mutation,
            self_check,
        );
        let witness_ms = ms(t);
        if let Some((dir, path, file)) = staging {
            drop(file);
            fs::rename(path, dir.join(format!("{slot}.witness")))
                .expect("publish complete witness");
            fs::write(dir.join(format!("{slot}.header")), &header).unwrap();
            fs::write(dir.join(format!("{slot}.prefix")), &body).unwrap();
        }
        let proof_bytes = output
            .as_ref()
            .filter(|_| produce)
            .map(|out| write::files(Path::new(out), slot, &header, body, &proof));
        let report = json!({"stage":"private_witness","slot":slot,"iteration":iteration,"parent_slot":parent,"parent_bank_hash":hex::encode(parent_hash),
        "block_id":hex::encode(opened.block_id),"post_bank_hash":oracle[5],"poh_hash":hex::encode(poh),
        "native":native,"finality":certs,"mul384":wide.wide.len(),"shreds":opened.fec*32,"fec_sets":opened.fec,"last_batch_root":hex::encode(opened.last),
        "entries_with_txs":records.entries.len(),"transactions":records.txs.len(),"versions":records.versions,"signatures":records.sigs,
        "ok":stats.ok,"failed":records.txs.len()-stats.ok,"cu":stats.cu,"cpi":stats.cpi,
        "agave_sha256":stats.digest,"bank_changes":stats.changed,"tx_changes":stats.tx_changes,
        "program_accounts":plan.loaded,"invoked_texts":stats.texts.len(),"waves":stats.waves,"vm_calls":stats.counts,"steps":stats.steps,
        "memory":stats.memory,"arithmetic":stats.arithmetic,"pda":stats.pda.len(),
        "cuda_export":export.is_some(),"intake_ms":intake_ms,"setup_ms":setup,"ledger_ms":ledger_ms,"exec_parts_ms":stats.breakdown,"execution_ms":exec_ms,"witness_ms":witness_ms,"ledger_proof_bytes":proof_bytes,"header_bytes":header.len(),"total_ms":ms(t)});
        if !mutation.is_empty() {
            eprintln!("mutation escaped rejection: {mutation}");
            std::process::exit(2);
        }
        buffers = stats.traces;
        println!("{report}");
    }
}
