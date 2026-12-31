//! Prepare the public integer weight cache outside timed GPU runs.
//! Every loaded matrix is checked again against the public MoE key.
use rayon::prelude::*;
use spliff_apps::{unsloth_gguf::IntegerBank, Result};
use std::{fs::File, io::Write, path::Path};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = args.next().ok_or("expected GGUF directory and cache path")?;
    let bank = IntegerBank::open(Path::new(&root))?;
    let mut dst = File::create_new(args.next().ok_or("expected cache path")?)?;
    for layer in 0..40 {
        let experts = (0..257)
            .into_par_iter()
            .map(|id| bank.expert(layer, id))
            .collect::<Result<Vec<_>>>()?;
        for matrix in std::iter::once(bank.router(layer)?).chain(experts.iter().map(Vec::as_slice)) {
            // SAFETY: i8 and u8 share all bit patterns and alignment.
            dst.write_all(unsafe {
                std::slice::from_raw_parts(matrix.as_ptr().cast::<u8>(), matrix.len())
            })?;
        }
        eprintln!("cached layer {layer}");
    }
    dst.sync_all()?;
    Ok(())
}
