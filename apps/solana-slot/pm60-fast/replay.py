"""Build from the release cache, or stage a portable replay crate with --cargo."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
app = here.parent
out = Path(sys.argv[1]).resolve()
if app.parents[1] in out.parents or app.parents[1] == out:
    sys.exit("use a private replay directory outside the checkout")
out.mkdir(parents=True, exist_ok=True, mode=0o700)

# Keep the account/ledger checks and the SVM execution order, replace the
# native job before it allocates either the local or the outer bit table.
main = (app / "main.rs").read_text()
assert main.count("        let claim = wire::Claim::new(") == 1
main = main.split("        let claim = wire::Claim::new(")[0]
main = main.replace("mod native;", "mod compact;").replace("let body = write::prefix", "let mut body = write::prefix")
main = main.replace('"--cuda-export"', '"--compact"')
main = main.replace('let mut output = None;', 'let output: Option<String> = None;').replace(
    '            "--out" => output = Some(args.next().expect("output directory")),', '')
main = main.replace("        let t = Instant::now();", """        if env::var_os("SLOT_STEP").is_some() {
            println!("READY");
            let mut line=String::new();
            if std::io::stdin().read_line(&mut line).unwrap()==0 {return}
            assert_eq!(line.trim(), "1");
        }
        let t = Instant::now();""")
main += """
        let counts = if slot == 482653434 {(25626941,9217991)} else {(7650624,2221286)};
        assert_eq!((stats.steps,stats.memory),counts,"incomplete interpreter recording");
        let intake = ms(t);
        body[..8].copy_from_slice(b"SLPM60A1");
        let dest = Path::new(export.as_ref().expect("--compact DIR"));
        let metrics = compact::emit(dest, slot, &header, &body, &stats, &wide, iteration == warm || env::var_os("SLOT_STEP").is_some());
        println!("{}", json!({"slot":slot,"trial":iteration,"setup_ms":setup,"intake_ms":intake,
            "execution_ms":exec_ms,"ledger_ms":ledger_ms,"replay_pack_ms":ms(t),"finality":certs,
            "steps":stats.steps,"cu":stats.cu,"tx":stats.counters.len(),"compact":metrics}));
        buffers = stats.traces;
    }
}
"""
for name in ("bank.rs", "execution.rs", "epoch.rs", "finality.rs", "ledger.rs",
             "wire.rs", "write.rs", "evidence.tsv"):
    shutil.copyfile(app / name, out / name)
shutil.copytree(app / "cones", out / "cones", dirs_exist_ok=True)
shutil.copyfile(here / "compact.rs", out / "compact.rs")
(out / "replay.rs").write_text(main)
if "--cargo" in sys.argv:
    for name in ("batch.rs","observe.rs","Cargo.lock","lt_hash.h","mul384.hpp","pairing.hpp","pairing.cpp"):
        shutil.copyfile(app / name, out / name)
    for name in ("litesvm-0.18.3","solana-sbpf-0.23.0","solana-address-2.8.0",
                 "solana-program-runtime-4.3.2","blst-0.3.16","lt"):
        shutil.copytree(app / "build" / name, out / "build" / name, dirs_exist_ok=True)
    # The recording hooks are in the interpreter. Native x86 replay
    # otherwise takes the JIT path and returns no fetch or access records.
    runtime = out / "build/solana-program-runtime-4.3.2/src/vm.rs"
    text = runtime.read_text()
    selector = "let mut execution_mode = ExecutionMode::PreferJit;"
    assert text.count(selector) == 1
    runtime.write_text(text.replace(selector, selector.replace("PreferJit", "Interpreted")))
    manifest = (app / "Cargo.toml").read_text()
    manifest = manifest.split("[[bin]]")[0] + '[[bin]]\nname="replay"\npath="replay.rs"\n\n[dependencies]\n' + manifest.split("[dependencies]")[1]
    (out / "Cargo.toml").write_text(manifest)
    shutil.copyfile(here / "build_replay.rs", out / "build.rs")
    native = (app / "native.hpp").read_text()
    # Pairing needs the POD types and checked integer arithmetic only.
    native = native.split("using Inputs")[1].split("template <size_t N, size_t M, typename Generate>")[0]
    (out / "native.hpp").write_text("""#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>
using std::array;
using std::vector;
using u8=uint8_t;
using u16=uint16_t;
using u32=uint32_t;
using u64=uint64_t;
using i64=int64_t;
using u128=__uint128_t;
using i128=__int128_t;
template<class F> void par_for(int n,F f){for(int i=0;i<n;i++)f(i);}
using Inputs""" + native)
    sys.exit(0)

release = Path(os.getenv("CARGO_TARGET_DIR", app / "target")).resolve() / "release"
# Select exactly the rlibs Cargo used, including when several sha2 versions coexist.
fp = release / ".fingerprint"
manifest = max(fp.glob("solcap-witness*/**/bin-prove_slot.json"), key=lambda p: p.stat().st_mtime)
libs = max(release.glob("build/solcap-witness*/**/out/libslot_lt.a"), key=lambda p: p.stat().st_mtime).parent
opts = ["-L", f"dependency={release / 'deps'}", "-L", f"native={libs}"]
for _, name, _, fingerprint in json.loads(manifest.read_text())["deps"]:
    if name == "build_script_build":
        continue
    path, = [p for p in fp.glob("**/lib-" + name)
             if p.read_text() == fingerprint.to_bytes(8, "little").hex()]
    lib = release / "deps" / ("lib" + name + "-" + path.parent.name.split("-")[-1] + ".rlib")
    if not lib.is_file():
        lib = release / "deps" / ("lib" + name + "-" + path.parent.name + ".rlib")
    assert lib.is_file(), lib
    opts += ["--extern", f"{name}={lib}"]
for dep in ("gmp", "lz4"):
    prefix = os.environ.get(dep.upper() + "_PREFIX") or subprocess.check_output(
        ["brew", "--prefix", dep], text=True).strip()
    opts += ["-L", f"native={prefix}/lib"]

subprocess.run(["rustc", "--edition=2021", "-O", "-Adead_code", "replay.rs", *opts,
                "-lstatic=slot_lt", "-lstatic=slot_pairing", "-lc++", "-lgmpxx", "-lgmp", "-llz4"],
               check=True, cwd=out)
