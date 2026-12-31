//! The prover consumes the two marginals for its degree-nine and degree-five
//! prefix. From the third plane onward each callback sees just six E4s.
use super::*;
use spliff_prover::stage1::{Radix4Bind, Radix4Tail};

const CODES: usize = 65536;
const GROUPS: usize = 8192;
// Bound the duration of individual dispatches on the display GPU.
const WINDOW: usize = 1 << 20;
const HIST_WORDS: usize = (CODES + 128 * 128) * 24;

struct Round {
    shape: Buffer,
    groups: Buffer,
    count: usize,
    pairs: usize,
    stride: usize,
}

struct Range<'a> {
    job: &'a Job<'a>,
    codes: &'a Buffer,
    shape: Buffer,
    hi: Buffer,
    low: Buffer,
    indices: Buffer,
    slots: Buffer,
    extra: Buffer,
    bins: Buffer,
    quads: Option<Buffer>,
    tile: Buffer,
    params: Buffer,
    fixed: Buffer,
    grid: Buffer,
    lut: Buffer,
    w: Buffer,
    rows: Buffer,
    rounds: Vec<Round>,
    windows: Vec<Buffer>,
    rings: usize,
}

// SAFETY: caller has waited for the last GPU writer. Every field element
// consists of four u64s in the same order as the Metal struct.
unsafe fn fields(buf: &Buffer, count: usize) -> &[E4] {
    let ptr = buf.read(8 * count).as_ptr().cast::<E4>();
    assert!(ptr.is_aligned());
    std::slice::from_raw_parts(ptr, count)
}

fn physical_rings(w: &Radix4Weights<'_>) -> Proof<usize> {
    let rings = w.tau_hi.len();
    let data = w.linear.shape.data;
    let pads = w.linear.pads.len();
    if !rings.is_power_of_two()
        || !(128..=1 << 24).contains(&rings)
        || w.low.len() != 64
        || w.tau_lo.len() != 64
        || !(data..=rings).contains(&w.high.len())
        || pads > 64
        || data + pads > rings
    {
        return Err(ProveError::Unsupported);
    }
    Ok(data + pads)
}

fn zero_code(narrow: bool) -> u32 {
    if narrow {
        0xc000
    } else {
        0x8000
    }
}

pub(crate) fn radix4_tail(
    d: &Job<'_>,
    input: &Radix4Tail<'_>,
    bind: &mut Radix4Bind<'_>,
) -> Proof<E4> {
    let weights = Radix4Weights {
        linear: input.linear,
        high: input.high,
        low: input.low,
        tau_hi: input.tau_hi,
        tau_lo: input.tau_lo,
    };
    let supplied = input.digits.len() / 512;
    let count = supplied.max(physical_rings(&weights)?);
    if !input.digits.len().is_multiple_of(512) || count > input.tau_hi.len() || count == 0 {
        return Err(ProveError::Unsupported);
    }
    let codes = d.try_buffer(count * 32).ok_or(ProveError::Unsupported)?;
    let flags = d.try_buffer(count).ok_or(ProveError::Unsupported)?;
    {
        let pool = Pool::new();
        // SAFETY: the input contains complete rings of signed bytes. The
        // read-only mapping and its commands are released before binding.
        let src = unsafe { d.input(input.digits) }.ok_or(ProveError::Unsupported)?;
        let info = d.upload(&[supplied as u32, zero_code(input.linear.shape.narrow)]);
        let mut cmd = d.commands(&pool);
        // SAFETY: one SIMD group writes 64 codes and one flag per ring.
        unsafe {
            cmd.dispatch(
                Kernel::range_pack,
                &[&src, &codes, &flags, &info],
                [count, 1, 1],
            );
        }
        cmd.commit().wait();
    }
    // SAFETY: the packing command has finished writing the flags.
    let flags = unsafe { flags.read(count) };
    if flags.contains(&2) {
        return Err(ProveError::InvalidRow);
    }
    let range = build(d, &codes, flags.iter().map(|&v| v != 0), weights, false)?;
    range.tail(&input.table, &input.factors, bind)
}

pub(super) fn prepare<'a>(
    digits: &'a Digits<'_>,
    weights: Radix4Weights<'_>,
) -> Proof<Box<dyn DigitRange + 'a>> {
    if physical_rings(&weights)? != digits.live.len()
        || weights.linear.shape.narrow != digits.narrow
    {
        return Err(ProveError::Unsupported);
    }
    build(
        &digits.job,
        &digits.codes,
        digits.live.iter().copied(),
        weights,
        true,
    )
}

fn build<'a>(
    d: &'a Job<'_>,
    codes: &'a Buffer,
    live: impl ExactSizeIterator<Item = bool>,
    weights: Radix4Weights<'_>,
    prefix: bool,
) -> Proof<Box<dyn DigitRange + 'a>> {
    let Radix4Weights {
        linear,
        high,
        low,
        tau_hi,
        tau_lo,
    } = weights;
    let rings = tau_hi.len();
    let physical = live.len();
    let data = linear.shape.data;
    let pads = linear.pads.len();
    let pool = Pool::new();
    let alloc = |n| d.try_buffer(n).ok_or(ProveError::Unsupported);
    let mut slots = alloc(rings)?;
    let mut indices = alloc(physical + 2)?;
    let ids = indices.cleared(physical + 2);
    ids[..2].copy_from_slice(&[rings as u32, rings as u32 + 1]);
    let mut active = 2;
    let loc = slots.cleared(rings);
    loc[physical..].fill(1);
    for (r, live) in live.enumerate() {
        if live || r >= data {
            ids[active] = r as u32;
            loc[r] = active as u32;
            active += 1;
        }
    }
    let shape = d.upload(&[
        data as u32,
        (data + pads) as u32,
        rings as u32,
        active as u32,
        zero_code(linear.shape.narrow),
        pads as u32,
    ]);
    // The input weights are borrowed only for prepare. Retain the two
    // high factors separately, avoiding a 64-fold expansion on the host.
    let mut hi = alloc(16 * rings)?;
    hi.write(words(&high[..data]));
    hi.write_at(8 * rings, words(tau_hi));
    let mut coeff = alloc((2 + pads) * 64 * 8)?;
    coeff.write(words(low));
    coeff.write_at(64 * 8, words(tau_lo));
    coeff.write_at(128 * 8, words(linear.pads.as_flattened()));
    let scale = d.upload(words(&[linear.scale]));
    let mut hist = alloc(HIST_WORDS)?;
    hist.cleared(HIST_WORDS);
    let extra = alloc(4 * 8)?;
    let bins = alloc(CODES * 16)?;
    let quads = prefix.then(|| alloc(512 * 16)).transpose()?;
    let tile = alloc(GROUPS * 6 * 8)?;
    let count = (rings / 32).min(GROUPS);
    let groups = d.upload(&[count as u32]);
    let windows: Vec<_> = (0..(active * 32).max(rings / 2))
        .step_by(WINDOW)
        .map(|i| d.upload(&[i as u32, (i + WINDOW) as u32]))
        .collect();
    let mut ms = 0.;
    let mut cmd = d.commands(&pool);
    // SAFETY: every dispatch is ordered. High weights are accessed only
    // below data, pads are live even when all their coefficients are zero.
    unsafe {
        cmd.dispatch(
            Kernel::range_scale,
            &[&shape, &hi, &scale],
            [rings / 128, 1, 1],
        );
        cmd.dispatch(
            Kernel::range_missing,
            &[&shape, &hi, &slots, &tile],
            [count, 4, 1],
        );
        cmd.dispatch(Kernel::range_reduce, &[&tile, &extra, &groups], [1, 4, 1]);
        for (j, start) in (0..active * 64).step_by(4 * WINDOW).enumerate() {
            if j != 0 {
                ms += cmd.commit().wait();
                cmd = d.commands(&pool);
            }
            let n = (active * 64 - start).min(4 * WINDOW);
            cmd.dispatch(
                Kernel::range_hist,
                &[
                    &shape,
                    codes,
                    &indices,
                    &hi,
                    &coeff,
                    &extra,
                    &hist,
                    &windows[j],
                ],
                [n.div_ceil(128), 1, 1],
            );
        }
        cmd.dispatch(Kernel::range_bins, &[&hist, &bins], [CODES * 8 / 128, 1, 1]);
        if let Some(quads) = &quads {
            cmd.dispatch(Kernel::range_quads, &[&bins, quads], [1024, 1, 1]);
        }
    }
    ms += cmd.commit().wait();
    if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
        eprintln!("metal range_prefix rings={rings} active={active} gpu_ms={ms:.3}");
    }

    // Reserve all later passes before exposing quads to the transcript.
    let mut rounds = Vec::new();
    let mut stride = 0;
    while stride < rings * 64 {
        let pairs = match stride {
            0 => CODES,
            1..=32 => active * (32 / stride),
            _ => rings * 32 / stride,
        };
        let count = pairs.div_ceil(32).min(GROUPS);
        rounds.push(Round {
            shape: d.upload(&[stride as u32, pairs as u32]),
            groups: d.upload(&[count as u32]),
            count,
            pairs,
            stride,
        });
        stride = (stride * 2).max(1);
    }
    Ok(Box::new(Range {
        job: d,
        codes,
        shape,
        hi,
        low: coeff,
        indices,
        slots,
        extra,
        bins,
        quads,
        tile,
        params: alloc((256 + 18) * 8)?,
        fixed: alloc(5 * 8)?,
        grid: alloc(6 * 8)?,
        lut: alloc(CODES * 8)?,
        w: alloc(active * 32 * 8)?,
        rows: alloc(rings * 3 * 8)?,
        rounds,
        windows,
        rings,
    }))
}

impl DigitRange for Range<'_> {
    fn quads(&self) -> &[[E4; 2]] {
        // SAFETY: prepare completed the sole writer.
        self.quads
            .as_ref()
            .map_or(&[], |buf| unsafe { fields(buf, 1024).as_chunks::<2>().0 })
    }

    fn tail(
        mut self: Box<Self>,
        table: &[E4; 256],
        factors: &[[E4; 3]; 6],
        bind: &mut Radix4Bind<'_>,
    ) -> Proof<E4> {
        let d = self.job;
        self.params.write(words(table));
        self.params.write_at(256 * 8, words(factors.as_flattened()));
        let mut fixed = [E4::ZERO; 5];
        let mut ms = 0.;
        // Bind the previous challenge and produce the next grid in one
        // command. A final bind yields W at the transcript point.
        for i in 0..=self.rounds.len() {
            let pool = Pool::new();
            let mut cmd = d.commands(&pool);
            // SAFETY: stride doubles, so bound pairs are disjoint. Each
            // writer is ordered before the next reader of its buffer.
            unsafe {
                if i != 0 {
                    let prev = &self.rounds[i - 1];
                    if prev.stride != 0 {
                        // Binding costs much less per pair than a grid,
                        // but a dense first round can still have 2^29 pairs.
                        for start in (0..prev.pairs).step_by(8 * WINDOW) {
                            if start != 0 {
                                ms += cmd.commit().wait();
                                cmd = d.commands(&pool);
                            }
                            let n = (prev.pairs - start).min(8 * WINDOW);
                            cmd.dispatch(
                                Kernel::range_bind,
                                &[
                                    &self.shape,
                                    self.codes,
                                    &self.indices,
                                    &self.lut,
                                    &self.w,
                                    &self.rows,
                                    &self.fixed,
                                    &prev.shape,
                                    &self.windows[start / WINDOW],
                                ],
                                [n.div_ceil(128), 1, 1],
                            );
                        }
                    }
                    if prev.stride < 64 {
                        let n = if prev.stride == 0 {
                            CODES
                        } else {
                            self.low.len() / 8 / (2 * prev.stride)
                        };
                        cmd.dispatch(
                            Kernel::range_low,
                            &[
                                &self.shape,
                                &self.params,
                                &self.fixed,
                                &self.low,
                                &self.lut,
                                &prev.shape,
                            ],
                            [n.div_ceil(128), 1, 1],
                        );
                    }
                    if prev.stride == 32 {
                        cmd.dispatch(
                            Kernel::range_restore,
                            &[
                                &self.shape,
                                &self.slots,
                                &self.hi,
                                &self.low,
                                &self.w,
                                &self.rows,
                            ],
                            [self.rings / 128, 1, 1],
                        );
                    }
                }
                let Some(next) = self.rounds.get(i) else {
                    ms += cmd.commit().wait();
                    if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
                        eprintln!("metal range_tail rounds={i} gpu_ms={ms:.3}");
                    }
                    return Ok(fields(&self.rows, 3)[1]);
                };
                if i == 0 {
                    cmd.dispatch(
                        Kernel::range_third,
                        &[&self.bins, &self.params, &self.tile],
                        [next.count, 6, 1],
                    );
                } else {
                    for j in 0..next.pairs.div_ceil(WINDOW) {
                        if j != 0 {
                            ms += cmd.commit().wait();
                            cmd = d.commands(&pool);
                        }
                        cmd.dispatch(
                            Kernel::range_grid,
                            &[
                                &self.shape,
                                self.codes,
                                &self.indices,
                                &self.hi,
                                &self.low,
                                &self.extra,
                                &self.lut,
                                &self.w,
                                &self.rows,
                                &self.fixed,
                                &next.shape,
                                &self.tile,
                                &self.windows[j],
                            ],
                            [next.count, 1, 1],
                        );
                    }
                }
                cmd.dispatch(
                    Kernel::range_reduce,
                    &[&self.tile, &self.grid, &next.groups],
                    [1, 6, 1],
                );
            }
            ms += cmd.commit().wait();
            // SAFETY: reduction completed before the transcript callback.
            let values = unsafe { fields(&self.grid, 6) }.try_into().unwrap();
            let next = bind(values).ok_or(ProveError::Sumcheck)?;
            if i == 0 {
                fixed[..4].copy_from_slice(&next);
            } else {
                fixed[4] = next[0];
            }
            self.fixed.write(words(&fixed));
        }
        unreachable!()
    }
}
