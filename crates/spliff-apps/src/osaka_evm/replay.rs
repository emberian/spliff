//! Offline ethcap-1 execution and comparison against the recorded boundary.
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
    primitives::{hardfork::SpecId, hex, Bytes},
    Context, DatabaseCommit, InspectCommitEvm, InspectSystemCallEvm, Inspector, MainBuilder,
    MainContext,
};

struct Replay;
impl<C: ContextTr> Inspector<C> for Replay {}

fn number(v: &Value) -> Result<u64> {
    v.as_u64().ok_or_else(|| "expected integer".into())
}
fn array(v: &Value) -> Result<&[Value]> {
    Ok(v.as_array().ok_or("expected array")?)
}
fn bytes(v: &Value) -> Result<Vec<u8>> {
    Ok(hex::decode(text(v)?)?)
}

pub(super) fn run(height: u64, dir: &Path) -> Result<Fixture> {
    let child = dir.join(height.to_string());
    let dir = if child.is_dir() { &child } else { dir };
    let first = height.checked_sub(256).ok_or("missing ancestor history")?;
    let file = fs::File::open(dir.join("block.json"))?;
    let j: Value = serde_json::from_reader(std::io::BufReader::new(file))?;
    if j["format"] != "ethcap-1"
        || j["chainId"] != 1
        || j["fork"] != "bpo2"
        || j["number"] != height
        || array(&j["headers"])?.len() != 257
    {
        return Err("invalid ethcap envelope".into());
    }
    let mut db = InMemoryDB::default();
    let mut headers = Vec::with_capacity(257);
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
        headers.push(h);
    }
    let h = &headers[256];
    if h.gas_used > h.gas_limit {
        return Err("block gas used exceeds limit".into());
    }
    let hash = h.hash_slow();
    if bytes(&j["hash"])? != hash.0 || db.cache.block_hashes.get(&U256::from(height)) != Some(&hash)
    {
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
    let state = trie::State::load(dir, &f, &j, &mut db)?;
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
    let mut evm = ctx.build_mainnet_with_inspector(Replay);
    let mut gas = 0u64;
    let mut bloom = [0u8; 256];
    let mut envelopes = Vec::with_capacity(txs.len());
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
        if tx.gas_limit() > h.gas_limit.saturating_sub(gas) {
            return Err(format!("transaction #{i} exceeds remaining block gas").into());
        }
        let caller = tx.recover_signer()?;
        for auth in tx.authorization_list().unwrap_or_default() {
            auth.recover_authority()?;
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
        for (v, x) in bloom.iter_mut().zip(receipt.logs_bloom.as_slice()) {
            *v |= *x;
        }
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
        info.balance = info
            .balance
            .checked_add(wd.amount_wei())
            .ok_or("withdrawal overflow")?;
        db.insert_account_info(wd.address, info);
    }
    state.finish(evm.ctx.db_mut(), &f)?;
    Ok(f)
}
