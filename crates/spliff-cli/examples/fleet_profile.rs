//! Use folded_profile's arguments with SPLIFF_ENGINE=cpu|metal|cuda|vulkan|...
//! (default auto). SPLIFF_FOLDED_ROUTES=1 records individual stage decisions.
//! Wide requests K=1024 and uses the selected engine's column family.
#[path = "../../spliff-prover/examples/folded_profile.rs"]
mod folded_profile;

use spliff_ffi::fleet::Fleet;

fn main() -> spliff_apps::Result<()> {
    folded_profile::run(|_| {
        let name = std::env::var_os("SPLIFF_ENGINE").unwrap_or_else(|| "auto".into());
        let fleet = Fleet::open(name.to_str().ok_or("invalid SPLIFF_ENGINE")?)?;
        Ok(Some(fleet.into_backend()))
    })
}
