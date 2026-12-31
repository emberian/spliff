//! Compare the guest text and every byte of the resulting loader buffer
//! with the interpreter version pinned by the slot capture application.
use solana_sbpf::{
    ebpf,
    elf::Executable,
    memory_region::{MemoryMapping, MemoryRegion},
    program::{BuiltinProgram, FunctionRegistry, SBPFVersion},
    verifier::RequisiteVerifier,
    vm::{CallFrame, ContextObject, EbpfVm, ExecutionMode},
};
use spliff_apps::solana_slot::sbpf_vm;
use std::{ptr::NonNull, sync::Arc};

struct Context {
    remaining: u64,
    mapping: MemoryMapping,
}
impl ContextObject for Context {
    fn consume(&mut self, amount: u64) {
        self.remaining = self.remaining.saturating_sub(amount);
    }
    fn get_remaining(&self) -> u64 {
        self.remaining
    }
    fn active_mapping_ptr(&mut self) -> NonNull<MemoryMapping> {
        NonNull::from(&mut self.mapping)
    }
}

fn interpret(text: &[u8], input: &mut [u8], version: SBPFVersion) -> (u64, u64) {
    let loader = Arc::new(BuiltinProgram::<Context>::new_mock());
    let exe =
        Executable::from_text_bytes(text, loader.clone(), version, FunctionRegistry::default())
            .unwrap();
    exe.verify::<RequisiteVerifier>().unwrap();
    let config = exe.get_config();
    let mut stack = vec![0u8; config.stack_size()];
    let mut heap = vec![0u8; 32 * 1024];
    let regions = vec![
        exe.get_ro_region(),
        MemoryRegion::new(&raw mut stack[..], ebpf::MM_STACK_START),
        MemoryRegion::new(&raw mut heap[..], ebpf::MM_HEAP_START),
        MemoryRegion::new(&raw mut *input, ebpf::MM_INPUT_START),
    ];
    // SAFETY: the executable and all three distinct byte buffers outlive
    // the mapping. Only the interpreter accesses them while it is active.
    let mapping = unsafe { MemoryMapping::new(regions, config, version) }.unwrap();
    let mut context = Context {
        remaining: 65536,
        mapping,
    };
    let mut vm = EbpfVm::new(loader, version, &mut context, config.stack_size());
    vm.registers[1] = ebpf::MM_INPUT_START;
    let mut frames = vec![CallFrame::default(); config.max_call_depth];
    let (cycles, result) = vm.execute_program(&exe, &mut ExecutionMode::Interpreted, &mut frames);
    (cycles, result.unwrap())
}

#[test]
fn sbpf_vm_interop() -> spliff_apps::Result<()> {
    for token in [false, true] {
        let (accounts, bank) = sbpf_vm::example(token);
        let (text, mut input) = sbpf_vm::transfer_parameters(&accounts, 257)?;
        let (steps, result) = interpret(&text, &mut input, SBPFVersion::V3);
        assert_eq!(result, 0);
        let tx = sbpf_vm::transfer(accounts, 257, &bank, Some(&text))?;
        let (_, expected) = sbpf_vm::transfer_parameters(&tx.after, 257)?;
        assert_eq!(input, expected);
        assert_eq!(steps, tx.witness.streams()[0].total_rows());
    }
    Ok(())
}

#[test]
fn sbpf_vm_alu32() -> spliff_apps::Result<()> {
    for (version, reference) in [
        (sbpf_vm::Version::V2, SBPFVersion::V2),
        (sbpf_vm::Version::V3, SBPFVersion::V3),
    ] {
        // Observe r0 after each operation so a later narrowing cannot
        // hide a wrong sign extension. The register shift uses only 5 bits.
        for code in [
            ebpf::ADD32_IMM,
            ebpf::ADD32_REG,
            ebpf::SUB32_IMM,
            ebpf::SUB32_REG,
            ebpf::OR32_IMM,
            ebpf::OR32_REG,
            ebpf::AND32_IMM,
            ebpf::AND32_REG,
            ebpf::XOR32_IMM,
            ebpf::XOR32_REG,
            ebpf::MOV32_IMM,
            ebpf::MOV32_REG,
            ebpf::LSH32_IMM,
            ebpf::LSH32_REG,
            ebpf::RSH32_IMM,
            ebpf::RSH32_REG,
            ebpf::ARSH32_IMM,
            ebpf::ARSH32_REG,
            ebpf::NEG32,
        ] {
            if code == ebpf::NEG32 && version == sbpf_vm::Version::V2 {
                continue;
            }
            for initial in [i32::MAX, i32::MIN, -17] {
                let (src, imm) = if code & 8 != 0 {
                    (2, 0)
                } else if code == ebpf::NEG32 {
                    (0, 0)
                } else {
                    (0, 3)
                };
                let mut text = vec![];
                for (op, regs, value) in [
                    (ebpf::MOV64_IMM, 0, initial),
                    (ebpf::MOV64_IMM, 2, -33),
                    (code, src << 4, imm),
                    (ebpf::EXIT, 0, 0),
                ] {
                    text.extend([op, regs, 0, 0]);
                    text.extend(value.to_le_bytes());
                }
                let (_, r0) = interpret(&text, &mut [0; 8], reference);
                let w = sbpf_vm::execute(&text, version, 4)?;
                assert_eq!(r0.to_le_bytes(), w.statement[..8], "{version:?} {code:#x}");
                // Exercise the generated relation, including all register links.
                spliff_prover::links::prove(&w.srel, &w.statement, &w.streams())
                    .map_err(|e| format!("{version:?} {code:#x} links: {e:?}"))?;
            }
        }
    }
    Ok(())
}

#[test]
fn sbpf_vm_pqr() -> spliff_apps::Result<()> {
    // Signed -17 / 3 and -17 % 3, then a low multiply by -5.
    for op in [
        ebpf::SDIV64_IMM,
        ebpf::SREM64_IMM,
        ebpf::LMUL64_IMM,
        ebpf::UDIV64_IMM,
    ] {
        let mut text = vec![];
        for (code, imm) in [
            (ebpf::MOV64_IMM, -17i32),
            (op, 3),
            (ebpf::LMUL64_IMM, -5),
            (ebpf::EXIT, 0),
        ] {
            text.extend([code, 0, 0, 0]);
            text.extend(imm.to_le_bytes());
        }
        let (_, r0) = interpret(&text, &mut [0; 8], SBPFVersion::V2);
        let w = sbpf_vm::execute(&text, sbpf_vm::Version::V2, 4)?;
        assert_eq!(r0.to_le_bytes(), w.statement[..8]);
    }
    Ok(())
}
