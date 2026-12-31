//! Assemble each W0 shard from the first-level tree buffers, the remaining
//! host intervals and implicit zero gaps. Only the host intervals cross
//! the bus. The device fills gaps before applying the radix-four bias.
use super::*;
use spliff_prover::{stage1::FoldedLayout, ProveError::InvalidRow};

pub(crate) fn cached<'a>(
    engine: &'a VulkanRdnaEngine,
    source: DigitSource<'_>,
    width: usize,
    fl: &FoldedLayout,
    c: &Storage<'_>,
    z: &Storage<'_>,
    yg: Option<&Storage<'_>>,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    if !source.narrow || source.rings < fl.w0_total {
        return Err(Unsupported);
    }
    let mut spans = Vec::new();
    for (levels, len, retained) in [
        (&fl.w0_c_levels, fl.c_total, Some(c)),
        (&fl.w0_ygz_levels, fl.ygz_total, yg),
        (&fl.w0_z_levels, fl.z_total, Some(z)),
    ] {
        if retained.is_some() && levels.first().map(|v| v.1) != Some(len) {
            return Err(Unsupported);
        }
        for (i, &(seg, n, _, _)) in levels.iter().enumerate() {
            spans.push((seg.offset, n, if i == 0 { retained } else { None }));
        }
    }
    for seg in [fl.w0_c_ulo, fl.w0_ygz_ulo, fl.w0_z_ulo] {
        spans.push((seg.offset, seg.len, None));
    }
    spans.push((fl.w0_total, source.rings - fl.w0_total, None));
    spans.retain(|&(_, n, _)| n != 0);
    spans.sort_unstable_by_key(|s| s.0);
    let mut end = 0;
    for &(first, n, _) in &spans {
        if first < end || first > source.rings || n > source.rings - first {
            return Err(Layout);
        }
        end = first + n;
    }

    let pitch = range_pitch(16);
    let (capacity, storage) = allocate(engine, source.rings, width, MAX_SHARD, pitch)?;
    let mut live = Vec::with_capacity(source.rings);
    let mut shards = Vec::with_capacity(storage.len());
    for bytes in storage {
        let base = live.len();
        let n = capacity.min(source.rings - base);
        let mut host = Vec::new();
        let mut parts = Vec::new();
        for &(first, len, src) in &spans {
            let start = first.max(base);
            let stop = (first + len).min(base + n);
            if start < stop {
                if src.is_none() {
                    host.push((start, stop - start));
                }
                parts.push((start - base, stop - start, src, start - first));
            }
        }
        // The reader may call back into the engine.
        let rows = source.gather(&host)?;
        let mut gpu = Lease::new(&engine.gpu, MODE).map_err(failure)?;
        gpu.bind_aux(Some(&bytes));
        let flags = n as u32 * 32;
        let range = flags..flags + (n as u32).div_ceil(16);
        gpu.begin(0..0, range.clone()).map_err(failure)?;
        let mut cursor = 0;
        let mut end = 0;
        for (first, len, src, offset) in parts {
            let dst = first as u32 * 32;
            gpu.clear(end..dst);
            end = dst + len as u32 * 32;
            if let Some(src) = src {
                let start = offset as u32 * 32;
                gpu.load(src, start..start + len as u32 * 32, dst);
            } else {
                gpu.upload_digits(dst, rows[cursor..cursor + len].as_flattened())
                    .map_err(failure)?;
                gpu.copy_upload(dst..end);
                cursor += len;
            }
        }
        gpu.clear(end..flags);
        gpu.barrier();
        gpu.stamp(1);
        let groups = (n as u32).div_ceil(4);
        let y = groups.div_ceil(65535);
        gpu.dispatch(
            device::DIGIT_ENCODE,
            &[0, 1, n as u32 * 64, flags],
            groups.div_ceil(y),
            y,
        );
        gpu.finish(range.clone()).map_err(failure)?;
        let bits = gpu.read(range);
        if bits.iter().any(|word| word & 0xaaaa_aaaa != 0) {
            return Err(InvalidRow);
        }
        live.extend((0..n).map(|i| (bits[i / 16] >> (2 * (i % 16))) & 1 != 0));
        shards.push(shard(bytes, &live[base..], width));
    }
    Ok(Box::new(Digits {
        engine,
        shards,
        index: Default::default(),
        width: width as u32,
        narrow: true,
        capacity,
        pitch,
        live,
    }))
}
