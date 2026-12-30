//! Same table, challenges and samples as the CPU example.
#[path = "../../spliff-cpu/examples/support/mod.rs"]
mod support;
fn main() -> Result<(), String> {
    support::run(&spliff_metal::MetalAmxEngine::try_new()?);
    Ok(())
}
