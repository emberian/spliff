//! Structural-mode range reduction. Only two small histograms and the
//! sumcheck grids leave the GPU. The host retains all Fiat-Shamir draws.
use super::*;

const CODES: usize = 65536;
const HIST: usize = (CODES + 128 * 256) * 16 * 8;

#[repr(C)]
struct Compact {
    input: Input,
    index: DevicePtr,
    slot: DevicePtr,
    extra: DevicePtr,
    zero: u32,
    rings: u32,
}
const _: () = assert!(size_of::<Compact>() == 80);

struct Range<'a> {
    meta: Allocation<'a>,
    values: Allocation<'a>,
    compact: Compact,
    active: u32,
    bins: DevicePtr,
    quads: Vec<[E4; 2]>,
}

// Send two short factors per equality table. Their outer product is
// formed directly in device memory, in little-endian variable order.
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
    outer: Option<(&[E4], &[E4])>,
) -> Proof<Box<dyn DigitRange + 'a>> {
    let Radix4Weights {
        linear,
        high,
        low,
        tau_hi,
        tau_lo,
    } = weights;
    let (h_outer, t_outer) = outer.unwrap_or_default();
    let rings = tau_hi.len() * t_outer.len().max(1);
    let high_len = high.len() * h_outer.len().max(1);
    let pads = linear.pads.len();
    let physical = digits.rings / 8;
    if !rings.is_power_of_two()
        || !(128..=MAX_LOGICAL_RINGS).contains(&rings)
        || low.len() != 64
        || tau_lo.len() != 64
        || high_len < linear.shape.data
        || high_len > rings
        || pads > 64
        || physical > rings
        || physical != linear.shape.data + pads
    {
        return Err(ProveError::Unsupported);
    }
    let engine = digits.storage.engine;
    let header = 256 + 18;
    let factors = header + 128 + 1 + 64 * pads;
    let params = factors + outer.map_or(0, |(h, t)| high.len() + h.len() + tau_hi.len() + t.len());
    let meta = Allocation::new(
        engine,
        (params + high_len + rings + 3 + 2 * CODES) * BYTES + (2 * rings + 2) * 4,
    )?;
    let base = meta.ptr;
    let high_ptr = base + (params * BYTES) as u64;
    let tau = high_ptr + (high_len * BYTES) as u64;
    let extra = tau + (rings * BYTES) as u64;
    let bins = extra + (3 * BYTES) as u64;
    let index = bins + (2 * CODES * BYTES) as u64;
    let slot = index + ((rings + 2) * 4) as u64;
    // Factored or wide inputs normally regenerate one fold. The opt-in
    // schedule regenerates two and first writes W at eight values per slot.
    let default = if outer.is_some() || rings > 1 << 24 {
        16
    } else {
        32
    };
    let mut compact = Compact {
        input: Input {
            params: base,
            digits: digits.storage.ptr,
            high: high_ptr,
            tau,
            data: linear.shape.data as u32,
            padded: (physical * 64) as u32,
            pads: pads as u32,
            pitch: spliff_prover::stage1::range_pitch(default) as u32,
        },
        index,
        slot,
        extra,
        zero: if linear.shape.narrow { 0xc000 } else { 0x8000 },
        rings: rings as u32,
    };
    let (active, quads) = meta.phase("prefix", |gpu| {
        let mark = gpu.d.function(c"digit_mark")?;
        let scale = gpu.d.function(c"digit_scale")?;
        let missing = gpu.d.function(c"digit_missing")?;
        let reduce = gpu.d.function(c"range_reduce")?;
        let hist = gpu.d.function(c"digit_hist")?;
        let finish = gpu.d.function(c"digit_bins")?;
        let marginal = gpu.d.function(c"digit_quads")?;
        gpu.begin()?;
        gpu.stage_u64s(
            base + (header * BYTES) as u64,
            [
                limbs(low),
                limbs(tau_lo),
                &linear.scale.0,
                limbs(linear.pads.as_flattened()),
                limbs(high),
                limbs(h_outer),
                limbs(tau_hi),
                limbs(t_outer),
            ],
        )?;
        gpu.d.clear(gpu.compute, gpu.invalid, 4)?;
        gpu.start_interval("digit_mark")?;
        launch!(gpu,@mark,[compact.rings/4,1,1],128,compact,gpu.invalid);
        if outer.is_some() {
            let expand = gpu.d.function(c"digit_weights")?;
            let ptr = base + (factors * BYTES) as u64;
            launch!(gpu,@expand,[compact.rings/128,1,1],128,compact,ptr,
                high.len() as u32,h_outer.len() as u32,tau_hi.len() as u32);
        } else {
            launch!(gpu,@scale,[compact.rings/128,1,1],128,compact);
        }
        let blocks = (compact.rings / 128).min(4096);
        launch!(gpu,@missing,[blocks,3,1],128,compact,gpu.tile);
        launch!(gpu,@reduce,[1,3,1],128,gpu.tile,blocks,extra);
        gpu.end_interval()?;
        let active = gpu.read(gpu.invalid, 1)?[0] + 2;
        if active > compact.rings + 2 {
            return Err("invalid digit count".into());
        }
        const _: () = assert!(HIST <= RING_BYTES);
        gpu.d.clear(gpu.compute, gpu.ring, HIST)?;
        gpu.start_interval("digit_hist")?;
        launch!(gpu,@hist,[active.div_ceil(2),1,1],128,compact,active,gpu.ring);
        launch!(gpu,@finish,[4096,1,1],128,gpu.ring,bins);
        launch!(gpu,@marginal,[8,1,1],128,bins,gpu.tile);
        gpu.end_interval()?;
        let quads = gpu
            .read(gpu.tile, 512 * 16)?
            .chunks_exact(16)
            .map(|w| [element(w), element(&w[8..])])
            .collect();
        gpu.complete();
        Ok((active, quads))
    })?;
    let bytes = |pitch: u32| (active as usize * pitch as usize + 3 * rings) * BYTES;
    let values = match Allocation::new(engine, bytes(compact.input.pitch)) {
        // Retry the smaller default before host replay on a crowded device.
        Err(ProveError::Unsupported) if compact.input.pitch == 32 => {
            compact.input.pitch = 16;
            Allocation::new(engine, bytes(16))?
        }
        result => result?,
    };
    if std::env::var_os("SPLIFF_CUDA_TIMINGS").is_some() {
        eprintln!(
            "cuda digit_range active={active} rings={rings} pitch={} values_bytes={}",
            compact.input.pitch,
            bytes(compact.input.pitch)
        );
    }
    Ok(Box::new(Range {
        meta,
        values,
        compact,
        active,
        bins,
        quads,
    }))
}

impl DigitRange for Range<'_> {
    fn quads(&self) -> &[[E4; 2]] {
        &self.quads
    }

    fn tail(
        self: Box<Self>,
        table: &[E4; 256],
        factors: &[[E4; 3]; 6],
        bind: &mut Radix4Bind<'_>,
    ) -> Proof<E4> {
        let c = &self.compact;
        let w = self.values.ptr;
        let pitch = c.input.pitch;
        let rows = w + u64::from(self.active) * u64::from(pitch) * BYTES as u64;
        self.meta.phase("range", |gpu| {
            let third = gpu.d.function(c"digit_third")?;
            let low = gpu.d.function(c"digit_low")?;
            let (grid, fold) = if pitch == 8 {
                (c"digit_grid8", c"digit_bind8")
            } else {
                (c"digit_grid", c"digit_bind")
            };
            let grid = gpu.d.function(grid)?;
            let fold = gpu.d.function(fold)?;
            let restore = gpu.d.function(c"digit_restore")?;
            let upper = gpu.d.function(c"range_grid")?;
            let upper_fold = gpu.d.function(c"range_bind")?;
            let reduce = gpu.d.function(c"range_reduce")?;
            gpu.begin()?;
            gpu.stage_u64s(self.meta.ptr, [limbs(table), limbs(factors.as_flattened())])?;
            // fixed[4] changes before digit_bind. Retain each skipped
            // coefficient challenge separately for both grid and bind.
            let mut fixed = [E4::ZERO; 7];
            let fixed_len = match pitch {
                8 => 7,
                16 => 6,
                _ => 5,
            };
            let mut challenge = |gpu: &mut Session, blocks: u32, width: u32| -> Result<()> {
                gpu.start_interval("range_reduce")?;
                launch!(gpu,@reduce,[1,6,1],128,gpu.tile,blocks,gpu.ring);
                gpu.end_interval()?;
                let words = gpu.read(gpu.ring, 48)?;
                let values = std::array::from_fn(|i| element(&words[8 * i..]));
                let Some(next) = bind(values) else {
                    gpu.complete();
                    return Err("range sumcheck rejected".into());
                };
                if width == 0 {
                    fixed[..4].copy_from_slice(&next)
                } else {
                    fixed[4] = next[0];
                    if width == 64 {
                        fixed[5] = next[0];
                    } else if width == 32 {
                        fixed[6] = next[0];
                    }
                }
                gpu.stage_u64s(gpu.program, [limbs(&fixed[..fixed_len])])
            };
            gpu.start_interval("digit_third")?;
            launch!(gpu,@third,[512,6,1],128,c.input,self.bins,gpu.tile);
            gpu.end_interval()?;
            challenge(gpu, 512, 0)?;
            let lut = gpu.projection;
            let pads = c.input.pads;
            launch!(gpu,@low,[512,1,1],128,c.input.params,gpu.program,pads,0u32,lut);
            for width in [64u32, 32, 16, 8, 4, 2] {
                let pairs = self.active * (width / 2);
                let blocks = pairs.div_ceil(128).min(4096);
                gpu.start_interval("digit_grid")?;
                launch!(gpu,@grid,[blocks,1,1],128,*c,lut,w,gpu.program,width,pairs,gpu.tile);
                gpu.end_interval()?;
                challenge(gpu, blocks, width)?;
                gpu.start_interval("digit_bind")?;
                if width / 2 <= pitch {
                    launch!(gpu,@fold,[pairs.div_ceil(128),1,1],128,*c,lut,w,gpu.program,width,pairs);
                }
                launch!(gpu,@low,[((pads+2)*width/2).div_ceil(128),1,1],128,c.input.params,gpu.program,pads,width,lut);
                gpu.end_interval()?;
            }
            launch!(gpu,@restore,[c.rings/128,1,1],128,*c,w,rows);
            let mut stride = 1u32;
            while stride < c.rings {
                let pairs = c.rings / (2 * stride);
                let blocks = pairs.div_ceil(128).min(4096);
                gpu.start_interval("range_grid")?;
                launch!(gpu,@upper,[blocks,6,1],128,c.input,gpu.program,rows,stride,pairs,gpu.tile);
                gpu.end_interval()?;
                challenge(gpu, blocks, 1)?;
                gpu.start_interval("range_bind")?;
                launch!(gpu,@upper_fold,[pairs.div_ceil(128),1,1],128,c.input,gpu.program,rows,stride,pairs);
                gpu.end_interval()?;
                stride *= 2;
            }
            let value = element(gpu.read(rows + BYTES as u64, 8)?);
            gpu.complete();
            Ok(value)
        })
    }
}
