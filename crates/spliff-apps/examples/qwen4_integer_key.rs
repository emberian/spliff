//! Rebuild the public integer MoE key from authenticated GGUF matrices.
use spliff_apps::{unsloth_gguf::IntegerBank, Result};
use std::{io::Write, path::Path};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = args
        .next()
        .ok_or("expected GGUF directory and output key")?;
    let path = args.next().ok_or("missing output key")?;
    let key = IntegerBank::open(Path::new(&root))?.public_key()?;
    eprintln!("Qwen integer catalog {}", blake3::hash(&key));
    std::fs::File::create_new(path)?.write_all(&key)?;
    Ok(())
}
