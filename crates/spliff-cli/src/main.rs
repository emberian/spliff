mod apps;
mod ratchet;

fn main() {
    let command = std::env::args_os().nth(1).unwrap_or_else(|| "info".into());
    let result = match command.to_str() {
        Some("help" | "-h" | "--help" | "info") => {
            println!(
                "SPLIFF {}  ·  experimental proof system\n",
                env!("CARGO_PKG_VERSION")
            );
            println!(
                "{}\n\n{}\n{}",
                spliff_ffi::fleet::capabilities(),
                apps::HELP,
                ratchet::USAGE
            );
            Ok(())
        }
        Some("ratchet") => ratchet::run(),
        Some(_) => std::env::args_os()
            .skip(1)
            .map(|arg| arg.into_string().map_err(|_| "invalid argument encoding".into()))
            .collect::<spliff_apps::Result<Vec<_>>>()
            .and_then(|args| apps::run(args.into_iter())),
        None => Err("invalid command encoding".into()),
    };
    if let Err(error) = result {
        eprintln!("spliff: {error}");
        std::process::exit(1);
    }
}
