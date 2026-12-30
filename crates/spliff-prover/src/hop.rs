//! Device-backed direct proofs for a pair of ring-aligned rows.
use crate::ProveError;
use spliff_core::PM60_D;

/// Trace two rows under a prepared key and open them together in one column.
pub fn try_prove_pair(
    engine: &dyn crate::FusedTableEngine,
    vk: &spliff_verify::VerifierKey,
    statement: &[u8],
    input: &dyn crate::TableInputStream,
    privacy: spliff_core::PrivacyMode,
    profile: spliff_core::TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    let [table] = vk.srel.tables.as_slice() else {
        return Err(ProveError::Layout);
    };
    let width = table.num_wires as usize;
    if input.total_rows() != 2 || width % PM60_D != 0 || !table.check_schedule() {
        return Err(ProveError::Layout);
    }
    let tables = vec![spliff_core::TableFoldSummary {
        table_idx: 0,
        active_rows: 2,
        num_panels: 1,
        pack_rows: 1,
        stage1_digest: [0; 32],
    }];
    let (sys, None) = spliff_verify::relation::compile_packed(&vk.srel, &tables, statement)
        .ok_or(ProveError::Layout)?
    else {
        return Err(ProveError::Unsupported);
    };
    let rounds = (sys.equations.len() + 2).next_power_of_two().ilog2() as usize;
    let mut x = crate::terminal_buffer(profile, sys.coords.div_ceil(PM60_D), rounds);
    engine.trace_table(table, input, privacy, &mut |n, pack, words| {
        if n == 0 || n > (sys.coords - x.len()) / width || !(1..=64).contains(&pack) {
            return Err(ProveError::Layout);
        }
        let stride = (pack * width).div_ceil(256) * 8;
        if words.len() != n.div_ceil(pack) * stride {
            return Err(ProveError::Layout);
        }
        for i in 0..n {
            let start = i / pack * stride + i % pack * (width / 32);
            for &word in &words[start..start + width / 32] {
                x.extend((0..32).map(|j| i64::from((word >> j) & 1)));
            }
        }
        Ok(())
    })?;
    crate::prove_direct(
        vk,
        *blake3::hash(statement).as_bytes(),
        profile,
        tables,
        sys,
        None,
        x,
    )
}
