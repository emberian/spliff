//! Packet handling for the reduced relation. The public shape and layout
//! digest must match exactly before any circuit or proving work starts.
use super::blocks;
use crate::{
    descriptor::{small_header, small_layout, BLOCK_BYTES, ROOT_LABEL},
    millis,
    outer::cm_digits,
    q4_circuit::Circuit,
    q4_proof::{self, Witness},
    read_file, save,
    transcript::Tape,
    Result,
};
use qwen4_wasm_verify::{parse_request, small_image};
use std::{fs, os::unix::fs::DirBuilderExt, path::Path, time::Instant};

// The shared terminal calls three C entry points synchronously on this thread.
struct PlaneOrder(bool);
extern "C" {
    fn q4_plane_order(enabled: bool) -> bool;
}
impl PlaneOrder {
    fn enter() -> Self {
        Self(unsafe { q4_plane_order(true) })
    }
}
impl Drop for PlaneOrder {
    fn drop(&mut self) {
        unsafe {
            q4_plane_order(self.0);
        }
    }
}

const MODEL: &str = "qwen4_35b.model";

fn weights(dir: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for p in small_layout() {
        let path = dir.join(&p.name);
        let meta = fs::symlink_metadata(&path)?;
        if !meta.is_file() || meta.len() != p.bytes as u64 {
            return Err("invalid fixture tensor".into());
        }
        bytes.extend(fs::read(path)?);
    }
    Ok(bytes)
}

pub fn setup(dir: &Path, key: &Path) -> Result<()> {
    weights(dir)?;
    let start = Instant::now();
    let opening = blocks::Opening::fresh();
    let image = blocks::commit(
        dir,
        &small_layout(),
        BLOCK_BYTES,
        ROOT_LABEL,
        &opening,
        |_, _, _| Ok(()),
    )?;
    let mut model = small_header();
    model.extend(image.into_iter().flat_map(u64::to_le_bytes));
    fs::DirBuilder::new().mode(0o700).create(key)?;
    opening.save(key)?;
    let size = save(&key.join(MODEL), &model)?;
    println!(
        "{{\"layers\":2,\"model_bytes\":{size},\"blocks\":1,\"offline_ms\":{:.3}}}",
        millis(start)
    );
    Ok(())
}

pub fn prove(dir: &Path, key: &Path, req: &str, dest: &Path) -> Result<()> {
    let start = Instant::now();
    let model = fs::read(key.join(MODEL))?;
    let image = small_image(&model).ok_or("unsupported Q4TEXT relation")?;
    let request = read_file(req, 272)?;
    let ids = parse_request(&request).ok_or("request encoding")?;
    let opening = blocks::Opening::read(key)?;
    let raw = weights(dir)?;
    let circuit = Circuit::build(&ids, Some(&raw))?;
    let mut root_digits = vec![];
    let expected = blocks::commit(
        dir,
        &small_layout(),
        BLOCK_BYTES,
        ROOT_LABEL,
        &opening,
        |bits, _, images| {
            if !bits.starts_with(&raw) {
                return Err("weights changed".into());
            }
            root_digits = cm_digits(images);
            Ok(())
        },
    )?;
    if expected != image {
        return Err("weight opening mismatch".into());
    }
    root_digits.extend(opening.blind(1));
    let witness = Witness {
        blind: opening.blind(0),
        root_digits,
    };
    let mut tr = Tape::new(None, &model, &request);
    let _order = PlaneOrder::enter();
    q4_proof::run(&mut tr, &circuit.cone, image, Some(witness))?;
    let prove_ms = millis(start);
    verify(&model, &request, tr.bytes.clone())?;
    let n = save(dest, &tr.bytes)?;
    println!("{{\"layers\":2,\"proof_bytes\":{n},\"prove_ms\":{prove_ms:.3},\"gates\":{},\"products\":{},\"bits\":{}}}",circuit.cone.gates.len(), circuit.cone.products.len(),circuit.cone.bits);
    Ok(())
}

pub fn verify(model: &[u8], request: &[u8], proof: Vec<u8>) -> Result<()> {
    let image = small_image(model).ok_or("unsupported Q4TEXT relation")?;
    let ids = parse_request(request).ok_or("request encoding")?;
    let mut circuit = Circuit::build(&[0; 64], None)?;
    circuit.bind(&ids)?;
    let mut tr = Tape::new(Some(proof), model, request);
    let _order = PlaneOrder::enter();
    q4_proof::run(&mut tr, &circuit.cone, image, None)?;
    Ok(())
}
