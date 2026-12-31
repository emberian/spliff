//! A PM60 identity-hint table needs the packed rows themselves, not
//! additional gate planes. Stream row batches into their final positions
//! and contract the physical Gram in stripes of the resident trace.
use super::{device, failure, Gpu, Proof, Table, ARENA_WORDS};
use spliff_core::{OneHotChunkSpec, TableSpec};
use spliff_prover::{stage1::packed_hints, ProveError::*, TableInputStream};

pub(super) fn hints<'a>(
    spec: &TableSpec,
    stream: &'a dyn TableInputStream,
    n: usize,
) -> Option<&'a [u64]> {
    // One invocation per 32-bit word. Other cone coordinates still
    // need the scheduled writer, even for an all-hint input.
    if spec.num_wires.div_ceil(256) * 8 > 65535 * 128
        || spec.constraints.iter().any(|g| {
            g.mul_pair.is_some() || g.bilinear().is_some() || g.is_affine_bit()
        })
    {
        return None;
    }
    packed_hints(spec, stream, n)
}

pub(super) fn trace(
    gpu: &mut Gpu,
    table: &Table,
    k: usize,
    n: usize,
    words: &[u64],
    chunks: &[OneHotChunkSpec],
) -> Proof<()> {
    if chunks.len() >= (ARENA_WORDS / 2) as usize {
        return Err(Unsupported);
    }
    let mut checks = Vec::with_capacity(chunks.len() * 2);
    for c in chunks {
        let len = 1u32.checked_shl(c.log_width.into()).ok_or(Layout)?;
        if len > table.width || c.base_wire > table.width - len {
            return Err(Layout);
        }
        checks.extend([c.base_wire, len]);
    }
    let invalid = checks.len() as u32;
    let pitch = (table.width as usize - 2).div_ceil(64);
    // At most 64 MiB per staging upload. A row never crosses uploads.
    let batch = (8 << 20) / pitch;
    let cols = k as u32;
    for (p, panel) in words.chunks(k * pitch).enumerate() {
        let live = panel.len() / pitch;
        let dst = table.offset + p as u32 * cols * table.pitch;
        for first in (0..k).step_by(batch) {
            let rows = batch.min(k - first);
            let at = first.min(live) * pitch;
            let end = (first + rows).min(live) * pitch;
            let uploaded = gpu.upload_u64(&panel[at..end]);
            gpu.begin(0..uploaded, 0..0).map_err(failure)?;
            gpu.stamp(1);
            let mut args = [0; 19];
            args[0] = 7;
            args[1] = table.width;
            args[4] = live.saturating_sub(first).min(rows) as u32;
            args[9] = dst + first as u32 * table.pitch;
            args[14] = 2 * pitch as u32;
            gpu.dispatch(device::TRACE_BITSLICE, &args, table.pitch.div_ceil(128), rows as u32);
            gpu.finish(0..0).map_err(failure)?;
        }
        gpu.upload(0, &checks);
        gpu.begin(0..invalid, invalid..invalid+1).map_err(failure)?;
        gpu.stamp(1);
        // Reuse the selector validator on complete logical rows, so
        // one-hot chunks may span any number of words or Gram stripes.
        let limit = 65535 * 128 / cols;
        for base in (0..chunks.len() as u32).step_by(limit as usize) {
            let count = limit.min(chunks.len() as u32 - base);
            let mut args = [0; 19];
            args[..5].copy_from_slice(&[8, table.width, cols, 1, live as u32]);
            args[9] = dst;
            args[13] = table.width;
            args[15..18].copy_from_slice(&[invalid, 2*base, count]);
            gpu.dispatch(device::TRACE_BITSLICE, &args, (cols*count).div_ceil(128), 1);
        }
        // Read W in place and accumulate one triangular u64 per pair.
        // For partial tables every panel also contributes live - W.
        const STRIPE: u32 = 4096;
        for first in (0..table.width.div_ceil(32)).step_by(STRIPE as usize) {
            let width = (table.width - first * 32).min(STRIPE * 32);
            let mut args = [0; 15];
            args[0] = live as u32;
            args[1] = dst + first;
            args[6] = cols;
            args[8] = table.pitch;
            args[9] = width.div_ceil(32);
            args[10] = if n % k == 0 { 0 } else { width };
            args[14] = 2;
            gpu.dispatch(device::GRAM_BIN1, &args, cols/16, cols/16);
            gpu.barrier();
        }
        gpu.finish(invalid..invalid+1).map_err(failure)?;
        if gpu.read(invalid..invalid+1)[0]!=0 {
            return Err(InvalidRow);
        }
    }
    Ok(())
}
