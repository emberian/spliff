"""Stage pinned upstream Rust crates in scratch, never modify the Cargo cache."""
import hashlib
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request


def stage(name, version, digest):
    stem = f"{name}-{version}"
    cache = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry/cache"
    archive = next(cache.glob(f"*/{stem}.crate"), Path("build") / f"{stem}.crate")
    if not archive.exists():
        urllib.request.urlretrieve(f"https://static.crates.io/crates/{name}/{stem}.crate", archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError(f"checksum mismatch for {stem}")
    dest = Path("build") / stem
    if dest.exists():
        shutil.rmtree(dest)
    with tarfile.open(archive) as tf:
        tf.extractall("build", filter="data")
    return dest


def edit(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"staging anchor missing or ambiguous in {path}")
    path.write_text(text.replace(old, new))


Path("build").mkdir(exist_ok=True)
lite = stage("litesvm", "0.18.3", "d1cac29be8a4ac3500882a897a2e7e98a02cf4c8436618a46c20c9445fdbc52f")
sbpf = stage("solana-sbpf", "0.23.0", "ccbbc7c304b4b3bf26b91b39431013d3305312d0d025cf0a82db94b88996035b")
stage("blst", "0.3.16", "dcdb4c7013139a150f9fc55d123186dbfaba0d912817466282c73ac49e71fb45")
lib = lite / "src/lib.rs"
edit(lib, "    payer_account.checked_sub_lamports(fee).unwrap();",
     """    payer_account.checked_sub_lamports(fee).unwrap();
    unsafe extern "C" { fn slot_debit(before: u64, fee: u64, after: u64); }
    unsafe { slot_debit(payer_lamports, fee, payer_account.lamports()); }""")
edit(lib, "    fn sanitize_transaction(", "    pub fn sanitize_transaction(")
with lib.open("a") as out:
    out.write('\ninclude!("../../../batch.rs");\n')
types = lite / "src/types.rs"
text = types.read_text()
result = text[text.index("pub(crate) struct ExecutionResult {"):].split("\n}")[0]
edit(types, result, result.replace("pub(crate)", "pub"))

# Observe retired operations in the same interpreter invocation used by LiteSVM.
# For these captures v0 and v3 share the legacy load/store and ALU encodings.
interp = sbpf / "src/interpreter.rs"
# Keep the decode cache on the relocated ELF itself. Replaced programs get a
# fresh cache even when their old addresses are reused.
elf = sbpf / "src/elf.rs"
edit(elf, "    /// Loaded and executable elf",
     """    pub(crate) decoded: std::sync::OnceLock<crate::witness::Program>,
    /// Loaded and executable elf""")
src = elf.read_text()
assert src.count("        Ok(Self {") == 3
elf.write_text(src.replace("        Ok(Self {", "        Ok(Self {\n            decoded: Default::default(),"))
edit(interp, "    pub(crate) program: &'a [u8],",
     "    trace: crate::witness::Recorder,\n    decoded: &'a [ebpf::Insn],\n    pub(crate) program: &'a [u8],")
edit(interp, "            reg: registers,",
     """            decoded: &image.decoded,
            trace: crate::witness::enter(executable.get_sbpf_version() as u8, &image.text),
            reg: registers,""")
edit(interp, "ebpf::get_insn_unchecked(self.program, self.reg[11] as usize)",
     "self.decoded[self.reg[11] as usize].clone()")
edit(interp, "        let (program_vm_addr, program) = executable.get_text_bytes();",
     """        let (program_vm_addr, program) = executable.get_text_bytes();
        let image = executable.decoded.get_or_init(|| crate::witness::decode(program));""")
edit(interp, "        match insn.opc {", """        let pc = self.reg[11] as usize;
        let x = self.reg[dst];
        let y = if insn.opc & 8 != 0 && insn.opc != ebpf::BE { self.reg[src] } else { insn.imm as u64 };
        let meter_left = self.vm.previous_instruction_meter - self.vm.due_insn_count;
        let word = u64::from_le_bytes(std::convert::TryInto::try_into(&self.program[8*pc..8*pc+8]).unwrap());
        let row = crate::witness::fetch(&self.trace, word, pc as u64, meter_left);
        match insn.opc {""")
edit(interp, "        self.reg[11] = next_pc;", """        let mut trace = self.trace.borrow_mut();
        match insn.opc & 7 {
            5 | 6 => crate::witness::check_jump(insn.opc, x, y, insn.off, pc as u64, next_pc),
            4 | 7 => crate::witness::alu(&mut trace, insn.opc, x, y, self.reg[dst]),
            1 => crate::witness::access(&mut trace, insn.opc, self.reg[dst], read_addr, insn.off),
            2 | 3 => crate::witness::access(&mut trace, insn.opc,
                if insn.opc & 7 == 2 { insn.imm as u64 } else { self.reg[src] },
                x.wrapping_add(insn.off as u64), insn.off),
            _ => {}
        }
        crate::witness::retire(&mut trace, row, next_pc);
        self.reg[11] = next_pc;""")
edit(interp, "        let pc = self.reg[11] as usize;",
     """        let read_addr = self.reg[src].wrapping_add(insn.off as u64);
        let pc = self.reg[11] as usize;""")
# A syscall (including CPI) can change memory via host pointers.
edit(interp, "        self.vm.invoke_function(function);", """        self.vm.invoke_function(function);
        crate::witness::barrier();""")
with (sbpf / "src/lib.rs").open("a") as out:
    out.write('\n#[allow(missing_docs)] pub mod witness { include!("../../../observe.rs"); }\n')

address = stage("solana-address", "2.8.0", "ea4126c5e3b30cec8e2f8155842a8f031dda8df986437f1ebb0c781715b132d3")
edit(address / "src/syscalls.rs", "            if bytes_are_curve_point(hash.as_ref()) {",
     """            let on_curve = bytes_are_curve_point(hash.as_ref());
            unsafe extern "C" {
                fn slot_pda(bytes: *const u8, len: usize, digest: *const u8, on_curve: bool);
            }
            let mut preimage = std::vec::Vec::new();
            for seed in seeds { preimage.extend_from_slice(seed); }
            preimage.extend_from_slice(program_id.as_ref());
            preimage.extend_from_slice(PDA_MARKER);
            unsafe { slot_pda(preimage.as_ptr(), preimage.len(), hash.as_ref().as_ptr(), on_curve); }
            if on_curve {""")

runtime = stage("solana-program-runtime", "4.3.2", "88c8bc45f8c07f5eb88dd0621e1ec4541accfaa33c0bdf03de40082e88ee5f49")
edit(runtime / "src/invoke_context.rs", "                // Readonly in caller cannot become writable in callee",
     """                solana_sbpf::witness::privilege(
                    caller_instruction_account.is_writable(),
                    instruction_account.is_writable(),
                    caller_instruction_account.is_signer() || signers.contains(account_key),
                    instruction_account.is_signer(),
                );
                // Readonly in caller cannot become writable in callee""")

# A separate scalar BLAKE3 instance exposes every account XOF quarter round.
# Keep the transcript hasher independent and leave the repository library alone.
b3 = Path("../../third_party/blake3")
lt = Path("build/lt")
lt.mkdir(exist_ok=True)
for f in ("blake3.h", "blake3_impl.h", "blake3.c", "blake3_dispatch.c", "blake3_portable.c"):
    (lt / f.replace("blake3_", "slot_lt_")).write_text(
        (b3 / f).read_text().replace("blake3_", "slot_lt_"))
portable = lt / "slot_lt_portable.c"
edit(portable, '#include "slot_lt_impl.h"', '#include "slot_lt_impl.h"\n#include "../../lt_hash.h"')
edit(portable, "  round_fn(state, &block_words[0], 0);",
     """  if (!remaining) __builtin_trap();
  uint32_t *row = *compressions++;
  --remaining;
  memcpy(row, state, 64);
  memcpy(row + 16, block_words, 64);
  round_fn(state, &block_words[0], 0);""")
edit(portable, "  round_fn(state, &block_words[0], 6);",
     """  round_fn(state, &block_words[0], 6);
  memcpy(row + 32, state, 64);""")
