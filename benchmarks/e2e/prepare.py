"""Install examples and two timing probes in a disposable source export only."""
from pathlib import Path
from shutil import copyfile

root = Path.cwd()
if (root / ".git").exists() or not (root / "crates/spliff-cli").is_dir():
    raise SystemExit("run in a scratch export of the workspace without .git")
src = Path(__file__).resolve().parent
examples = root / "crates/spliff-cli/examples"

# Keep the public entry point and algorithm intact. Time through the last
# pre-sumcheck commitment. Count trace work only if the whole trace succeeds.
def replace(path, edits):
    text = path.read_text()
    for before, after in edits:
        if text.count(before) != 1:
            raise ValueError(f"unexpected source for {path} at {before}")
        text = text.replace(before, after)
    path.write_text(text)

folded = root / "crates/spliff-prover/src/folded.rs"
replace(folded, [
    ("pub fn prove_folded_standalone_with_engine(",
     """pub static STAGE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static RESIDENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static FALLBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn prove_folded_standalone_with_engine("""),
    ("ProveError::Unsupported => PackedWitness::build(s, &l, &fl, streams, statement),",
     """ProveError::Unsupported => {
                    FALLBACK.store(true, std::sync::atomic::Ordering::Relaxed);
                    PackedWitness::build(s, &l, &fl, streams, statement)
                },"""),
    ('    mark("commit_w0");',
     '''    STAGE_NS.store(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    mark("commit_w0");'''),
    ("let pw = if let Some(state) = &mut resident {",
     """let pw = if let Some(state) = &mut resident {
        RESIDENT.store(true, std::sync::atomic::Ordering::Relaxed);"""),
])

for name in ("e2e.rs", "native.rs"):
    copyfile(src / name, examples / name)

replace(root / "crates/spliff-cpu/src/composite.rs", [
    ("impl FusedTableEngine for CompositeEngine {",
     """pub static TRACE: Mutex<Vec<(&'static str, usize)>> = Mutex::new(Vec::new());
impl FusedTableEngine for CompositeEngine {"""),
    ("return shares[0].0.trace_table(spec, input, privacy, sink);",
     """TRACE.lock().unwrap().push((shares[0].0.name(), panels));
            return shares[0].0.trace_table(spec, input, privacy, sink);"""),
    ("let parts = ranges",
     """TRACE.lock().unwrap().extend(ranges.iter().map(|(e,r)| (e.name(), r.len())));
            let parts = ranges"""),
])

# Optional trace-only CUDA width for the hash sweep. The shared PCS still
# uses the protocol's original row width. Keep Plan's arena/input checks.
if (root / "cuda-trace-1024").is_file():
    replace(root / "crates/spliff-cuda/src/lib.rs", [
        ("let (pack, k) = b4::layout(spec.num_wires as usize).ok_or(ProveError::Unsupported)?;",
         """let (pack, _) = b4::layout(spec.num_wires as usize).ok_or(ProveError::Unsupported)?;
        let k = 1024;"""),
    ])
    replace(examples / "e2e.rs", [
        ("    let w;","    assert_eq!(&args[3..], &[\"cuda\"]);\n    let w;"),
        ("let (pack, k) = spliff_core::b4::layout(t.num_wires as usize).unwrap();",
         "let (pack, _) = spliff_core::b4::layout(t.num_wires as usize).unwrap(); let k = 1024;"),
        ('"panels":panels,', '"trace_k":1024,"panels":panels,'),
        ("let fallback = FALLBACK.swap(false, Relaxed);",
         "let fallback = FALLBACK.swap(false, Relaxed); assert!(!fallback && !resident && stage > 0);"),
    ])
