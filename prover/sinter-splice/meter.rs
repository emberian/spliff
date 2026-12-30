// SPDX-License-Identifier: AGPL-3.0-only
use litesvm::LiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{error::InstructionError, AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;
use solana_transaction_error::TransactionError;
use std::{fs, path::PathBuf};

const P: u64 = 1152921504606846577;

fn put(bytes: &mut [u8], offset: usize, n: u64) {
    bytes[offset..offset + 8].copy_from_slice(&n.to_le_bytes());
}

// The same 10-instruction pointer setup and 2-instruction return on each run.
// Only the executable segment length and its contents change.
fn measure(svm: &mut LiteSVM, payer: &Keypair, template: &[u8], probe: &[u8], body: &[u8]) -> u64 {
    assert_eq!(probe.len(), 96);
    let size = (probe.len() + body.len()) as u64;
    let mut elf = template[..120].to_vec();
    put(&mut elf, 96, size);
    put(&mut elf, 104, size);
    elf.extend_from_slice(&probe[..80]);
    elf.extend_from_slice(body);
    elf.extend_from_slice(&probe[80..]);
    let program_id = Address::new_unique();
    svm.add_program(program_id, &elf).unwrap();
    let ix = Instruction {
        program_id,
        accounts: vec![],
        data: vec![],
    };
    let msg = Message::new(&[ix], Some(&payer.pubkey()));
    let tx = Transaction::new(&[payer], msg, svm.latest_blockhash());
    svm.send_transaction(tx).unwrap().compute_units_consumed
}

fn main() {
    let dir = PathBuf::from(std::env::args_os().nth(1).expect("bytes directory"));
    let read = |name| fs::read(dir.join(name)).unwrap();
    let mut svm = LiteSVM::new();
    let pid = Address::new_unique();
    let payer = Keypair::new();
    svm.add_program(pid, &read("settle.elf")).unwrap();
    svm.airdrop(&payer.pubkey(), 1_000_000_000).unwrap();
    let template = read("settle.elf");
    let probe = read("probe.bin");
    let control = measure(&mut svm, &payer, &template, &probe, &[]);
    assert_eq!(control, 12);
    let mut costs = String::from("body,control_cu,with_body_cu,net_cu\n");
    for (name, n) in [("pm60_mul.bin", 79), ("pm60_slot8_mul.bin", 5880)] {
        let total = measure(&mut svm, &payer, &template, &probe, &read(name));
        assert_eq!(total, control + n);
        costs.push_str(&format!("{name},{control},{total},{n}\n"));
    }
    fs::write(dir.join("bodies.csv"), costs).unwrap();
    let cases = fs::read_to_string(dir.join("trjitt.csv")).unwrap();
    println!("case,status,agave_cu");
    for row in cases.lines().skip(1) {
        let mut columns = row.split(',');
        let name = columns.next().unwrap();
        let code: u32 = columns.next().unwrap().parse().unwrap();
        let expected_cu: u64 = columns.next().unwrap().parse().unwrap();
        let mut account = read("order.bin");
        let mut proof = read("opening.bin");
        match name {
            "settle" | "unsigned" | "readonly" | "owner" => (),
            "length" => account.truncate(136),
            "tag" => put(&mut account, 0, 0),
            "inactive" => put(&mut account, 8, 2),
            "truncated" => proof.truncate(831),
            "zero" => put(&mut account, 32, 0),
            "underflow" => put(&mut account, 16, 1),
            "overflow" => put(&mut account, 24, u64::MAX),
            "price" => put(&mut account, 40, P),
            "opening" => put(&mut proof, 0, 1),
            "canonical" => put(&mut proof, 576, P),
            "r1" => put(&mut proof, 640, 13),
            "round" => put(&mut proof, 704, 13),
            "claim" => put(&mut account, 80, 123),
            _ => panic!("unknown case {name}"),
        }
        let key = Keypair::new();
        svm.set_account(
            key.pubkey(),
            Account {
                lamports: 10_000_000,
                owner: if name == "owner" { Address::new_unique() } else { pid },
                data: account.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        let ix = Instruction {
            program_id: pid,
            accounts: vec![if name == "readonly" {
                AccountMeta::new_readonly(key.pubkey(), true)
            } else {
                AccountMeta::new(key.pubkey(), name != "unsigned")
            }],
            data: proof,
        };
        let message = Message::new(&[ix], Some(&payer.pubkey()));
        let mut signers = vec![&payer];
        if name != "unsigned" {
            signers.push(&key);
        }
        let tx = Transaction::new(&signers, message, svm.latest_blockhash());
        let result = svm.send_transaction(tx);
        let meta = match result {
            Ok(meta) => {
                assert_eq!(code, 0, "{name}");
                account = read("expected.bin");
                meta
            }
            Err(failure) => {
                assert_ne!(code, 0, "{failure:?}");
                assert_eq!(
                    failure.err,
                    TransactionError::InstructionError(0, InstructionError::Custom(code))
                );
                failure.meta
            }
        };
        assert_eq!(svm.get_account(&key.pubkey()).unwrap().data, account);
        println!("{name},{code},{}", meta.compute_units_consumed);
        assert_eq!(meta.compute_units_consumed, expected_cu, "{name} CU");
    }
}
