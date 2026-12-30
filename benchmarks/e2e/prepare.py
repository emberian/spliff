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
# Later implementations may keep folded data on the device. A resident
# fold bypasses trace_table, so a trace split cannot be inferred for it.
resident = "let mut resident = match engine" in folded.read_text()
edits = [
    ("pub fn prove_folded_standalone_with_engine(",
     """pub static STAGE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static RESIDENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static FALLBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn prove_folded_standalone_with_engine("""),
    ("    let fl = FoldedLayout::new(s, &l).ok_or(ProveError::Layout)?;",
     """    let fl = FoldedLayout::new(s, &l).ok_or(ProveError::Layout)?;
    let bench = std::time::Instant::now();"""),
    (".or_else(|_| PackedWitness::build(s, &l, &fl, streams, statement))?",
     """.or_else(|_| {
                FALLBACK.store(true, std::sync::atomic::Ordering::Relaxed);
                PackedWitness::build(s, &l, &fl, streams, statement)
            })?"""),
    ('    tr.absorb_rings(b"folded/u-0", &tree_0.root);',
     '''    tr.absorb_rings(b"folded/u-0", &tree_0.root);
    STAGE_NS.store(bench.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);'''),
]
if resident:
    edits.append(("let pw = if let Some(state) = &mut resident {",
                  """let pw = if let Some(state) = &mut resident {
        RESIDENT.store(true, std::sync::atomic::Ordering::Relaxed);"""))
replace(folded, edits)

for name in ("e2e.rs", "native.rs"):
    copyfile(src / name, examples / name)

replace(root / "crates/spliff-cpu/src/composite.rs", [
    ("impl FusedTableEngine for CompositeEngine {",
     """pub static TRACE: Mutex<Vec<(&'static str, usize)>> = Mutex::new(Vec::new());
impl FusedTableEngine for CompositeEngine {"""),
    ("        if shares.len() == 1 {",
     """        TRACE.lock().unwrap().extend(shares.iter().map(|(e,r)| (e.name(), r.len())));
        if shares.len() == 1 {"""),
])

# Optional trace-only CUDA width for the hash sweep. The shared PCS still
# uses the protocol's original row width. Keep Plan's arena/input checks.
if (root / "cuda-trace-1024").is_file():
    replace(root / "crates/spliff-cuda/src/lib.rs", [
        ("let mut plan = Plan::new(spec, pack, k, privacy).map_err",
         "let k = 1024;\n        let mut plan = Plan::trace(spec, pack, k, privacy).map_err"),
        ("let (pack, k) = b4::layout(spec.num_wires as usize).ok_or(ProveError::Unsupported)?;",
         "let (pack, _) = b4::layout(spec.num_wires as usize).ok_or(ProveError::Unsupported)?;"),
    ])
    replace(root / "crates/spliff-cuda/src/plan.rs", [
        ("        let width = spec.num_wires as usize;",
         """        Self::checked(spec, pack, columns, mode, false)
    }

    pub fn trace(spec: &TableSpec, pack: usize, columns: usize, mode: PrivacyMode) -> Result<Self> {
        Self::checked(spec, pack, columns, mode, true)
    }

    fn checked(spec: &TableSpec, pack: usize, columns: usize, mode: PrivacyMode, trace: bool) -> Result<Self> {
        let width = spec.num_wires as usize;"""),
        ("        if (words + vwords) * columns * 4 > RING_BYTES {",
         """        let vwords = if trace { 0 } else { vwords };
        if (words + vwords) * columns * 4 > RING_BYTES {"""),
        ("            .min(INPUT_WORDS / per.max(1))",
         "            .min(if trace { 1 } else { 64 })\n            .min(INPUT_WORDS / per.max(1))"),
    ])
    replace(examples / "e2e.rs", [
        ("    let w;","    assert_eq!(&args[3..], &[\"cuda\"]);\n    let w;"),
        ("let (pack, k) = spliff_core::b4::layout(t.num_wires as usize).unwrap();",
         "let (pack, _) = spliff_core::b4::layout(t.num_wires as usize).unwrap(); let k = 1024;"),
        ('"panels":panels,', '"trace_k":1024,"panels":panels,'),
        ("let fallback = FALLBACK.swap(false, Relaxed);",
         "let fallback = FALLBACK.swap(false, Relaxed); assert!(!fallback && !resident && stage > 0);"),
    ])
