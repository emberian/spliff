//! The prover consumes the two marginals for its degree-nine and degree-five
//! prefix. From the third plane onward each callback sees just six E4s.
use super::*;
use spliff_prover::stage1::{Radix4Bind, Radix4Tail};

const CODES: usize = 65536;
const GROUPS: usize = 8192;
// Bound the duration of individual dispatches on the display GPU.
const WINDOW: usize = 1 << 20;
// A grid's windows update the same partials in order. Keep dispatches
// short on the display GPU, but don't round-trip to the CPU per window.
const WINDOWS_PER_COMMAND: usize = 4;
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
    ring_w: Buffer,
    rounds: Vec<Round>,
    windows: Vec<Buffer>,
    rings: usize,
    first_store: usize,
}

// The low-index halves replace the dense high and tau_hi slices when
// these outer factors are supplied. The points may have different lengths.
type Outer<'a> = Option<(&'a [E4], &'a [E4])>;

fn coefficient_pitch(tau_rows: usize, factored: bool) -> usize {
    spliff_prover::stage1::range_pitch(if factored || tau_rows > 1 << 24 { 16 } else { 32 })
}

fn physical_rings(w: &Radix4Weights<'_>, outer: Outer<'_>) -> Proof<usize> {
    let rings = w.tau_hi.len() * outer.map_or(1, |(_, t)| t.len());
    let high = w.high.len() * outer.map_or(1, |(h, _)| h.len());
    let data = w.linear.shape.data;
    let pads = w.linear.pads.len();
    if !rings.is_power_of_two()
        || !(128..=MAX_LOGICAL_RINGS).contains(&rings)
        || w.low.len() != 64
        || w.tau_lo.len() != 64
        || !(data..=rings).contains(&high)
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
    let count = supplied.max(physical_rings(&weights, None)?);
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
    let range = build(
        d,
        &codes,
        flags.iter().map(|&v| v != 0),
        weights,
        None,
        false,
        coefficient_pitch(input.tau_hi.len(), false),
    )?;
    range.tail(&input.table, &input.factors, bind)
}

pub(super) fn from_points<'a>(
    digits: &'a Digits<'_>,
    linear: &spliff_verify::pcs::layers::Linear<'_>,
    low: &[E4],
    tau_lo: &[E4],
    tau_point: &[E4],
) -> Proof<Box<dyn DigitRange + 'a>> {
    use spliff_verify::tensor_bin1::eq_e4;
    let point = linear.point.get(6..).ok_or(ProveError::Layout)?;
    if point.len() > tau_point.len() || tau_point.len() > MAX_LOGICAL_RINGS.ilog2() as usize {
        return Err(ProveError::Unsupported);
    }
    let (a, b) = point.split_at(point.len() / 2);
    let (c, d) = tau_point.split_at(tau_point.len() / 2);
    prepare(
        digits,
        Radix4Weights {
            linear,
            low,
            tau_lo,
            high: &eq_e4(a),
            tau_hi: &eq_e4(c),
        },
        Some((&eq_e4(b), &eq_e4(d))),
    )
}

pub(super) fn prepare<'a>(
    digits: &'a Digits<'_>,
    weights: Radix4Weights<'_>,
    outer: Outer<'_>,
) -> Proof<Box<dyn DigitRange + 'a>> {
    if physical_rings(&weights, outer)? != digits.live.len()
        || weights.linear.shape.narrow != digits.narrow
    {
        return Err(ProveError::Unsupported);
    }
    let pitch = coefficient_pitch(weights.tau_hi.len(), outer.is_some());
    build(
        &digits.job,
        &digits.codes,
        digits.live.iter().copied(),
        weights,
        outer,
        true,
        pitch,
    )
}

fn build<'a>(
    d: &'a Job<'_>,
    codes: &'a Buffer,
    live: impl ExactSizeIterator<Item = bool>,
    weights: Radix4Weights<'_>,
    outer: Outer<'_>,
    prefix: bool,
    pitch: usize,
) -> Proof<Box<dyn DigitRange + 'a>> {
    assert!(matches!(pitch, 8 | 16 | 32));
    let Radix4Weights {
        linear,
        high,
        low,
        tau_hi,
        tau_lo,
    } = weights;
    let rings = tau_hi.len() * outer.map_or(1, |(_, t)| t.len());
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
        pitch as u32,
        outer.map_or(0, |_| high.len() as u32),
        outer.map_or(0, |(h, _)| (high.len() + h.len()) as u32),
        outer.map_or(0, |_| tau_hi.len() as u32),
    ]);
    let mut hi = alloc(16 * rings)?;
    // The shader writes the two tensor products directly into their final
    // buffer. Only the dense ABI receives already expanded E4 vectors.
    let scale = if let Some((h, t)) = outer {
        let mut factors = alloc((1 + high.len() + h.len() + tau_hi.len() + t.len()) * 8)?;
        let mut offset = 0;
        for values in [std::slice::from_ref(&linear.scale), high, h, tau_hi, t] {
            factors.write_at(offset, words(values));
            offset += values.len() * 8;
        }
        factors
    } else {
        hi.write(words(&high[..data]));
        hi.write_at(8 * rings, words(tau_hi));
        d.upload(words(&[linear.scale]))
    };
    let mut coeff = alloc((2 + pads) * 64 * 8)?;
    coeff.write(words(low));
    coeff.write_at(64 * 8, words(tau_lo));
    coeff.write_at(128 * 8, words(linear.pads.as_flattened()));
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
            if j != 0 && j.is_multiple_of(WINDOWS_PER_COMMAND) {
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
        eprintln!("metal range_prefix rings={rings} active={active} pitch={pitch} gpu_ms={ms:.3}");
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
        fixed: alloc(7 * 8)?,
        grid: alloc(6 * 8)?,
        lut: alloc(CODES * 8)?,
        w: alloc(active * pitch * 8)?,
        // Restore converts hi in place to the L and equality planes.
        // W needs a separate destination because slots can be shared.
        ring_w: alloc(rings * 8)?,
        rounds,
        windows,
        rings,
        // Each coefficient bind leaves 32 / stride values per slot.
        first_store: 32 / pitch,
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
        let mut fixed = [E4::ZERO; 7];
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
                    if prev.stride >= self.first_store {
                        // Binding costs much less per pair than a grid,
                        // but a dense first round can still have over 2^30 pairs.
                        for start in (0..prev.pairs).step_by(8 * WINDOW) {
                            if start != 0 && start.is_multiple_of(8 * WINDOW * WINDOWS_PER_COMMAND)
                            {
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
                                    &self.hi,
                                    &self.ring_w,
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
                                &self.ring_w,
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
                    return Ok(fields(&self.ring_w, 1)[0]);
                };
                if i == 0 {
                    cmd.dispatch(
                        Kernel::range_third,
                        &[&self.bins, &self.params, &self.tile],
                        [next.count, 6, 1],
                    );
                } else {
                    for j in 0..next.pairs.div_ceil(WINDOW) {
                        if j != 0 && j.is_multiple_of(WINDOWS_PER_COMMAND) {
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
                                &self.ring_w,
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
                // Preserve the first two coefficient challenges so digit()
                // can regenerate either skipped bind after fixed[4] changes.
                if i <= 2 {
                    fixed[4 + i] = next[0];
                }
            }
            self.fixed.write(words(&fixed));
        }
        unreachable!()
    }
}

#[test]
fn range_pitches_match_with_zero_rows_and_pads() {
    use spliff_core::{PrivacyMode, Transcript};
    use spliff_verify::pcs::layers::{Linear, Shape};

    let engine = crate::MetalAmxEngine::try_new().unwrap();
    let job = engine.device.job(PrivacyMode::ZkStructuralZeroSkip);
    let shape = Shape::new(128, true).unwrap();
    let source = DigitSource {
        rings: shape.size / 8,
        narrow: shape.narrow,
        // Logical zeros can share slot 0. All-zero pads still need their
        // own linear weights, and the literal zero extension uses slot 1.
        read: &|i| {
            if i >= shape.data || i % 3 == 0 {
                [0; 64]
            } else {
                std::array::from_fn(|k| ((i * 313 + k * 7321) % 32768) as i32 - 16384)
            }
        },
    };
    let mut codes = allocate(&job, source, 2048).unwrap();
    let mut live = vec![false; source.rings];
    fill_host(source, &mut codes, &mut live, 0).unwrap();
    let mut tr = Transcript::cascade();
    let mut draw = || tr.draw_e4(b"range-pitch");
    let linear = Linear {
        shape,
        point: &[],
        scale: draw(),
        target: E4::ZERO,
        pads: (shape.data..source.rings)
            .map(|_| std::array::from_fn(|_| draw()))
            .collect(),
    };
    let low = std::array::from_fn::<_, 64, _>(|_| draw());
    let tau_lo = std::array::from_fn::<_, 64, _>(|_| draw());
    let high: Vec<_> = (0..shape.data).map(|_| draw()).collect();
    let tau_hi: Vec<_> = (0..source.rings.next_power_of_two()).map(|_| draw()).collect();
    let table = std::array::from_fn(|_| draw());
    let factors = std::array::from_fn(|_| std::array::from_fn(|_| draw()));
    let run = |pitch| {
        let weights = Radix4Weights {
            linear: &linear,
            high: &high,
            low: &low,
            tau_hi: &tau_hi,
            tau_lo: &tau_lo,
        };
        let range = build(&job, &codes, live.iter().copied(), weights, None, true, pitch).unwrap();
        let quads = range.quads().to_vec();
        let mut grids = Vec::new();
        let mut coins = Transcript::cascade();
        let end = range
            .tail(&table, &factors, &mut |grid| {
                grids.push(grid);
                Some(std::array::from_fn(|_| coins.draw_e4(b"coin")))
            })
            .unwrap();
        (quads, grids, end)
    };
    let dense = run(32);
    assert_eq!(run(16), dense);
    assert_eq!(run(8), dense);
}
