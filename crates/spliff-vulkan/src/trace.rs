//! Trace selection and compilation. Public schedule() stays in the shared
//! ten-word format. Only this backend's window bytecode uses local indices.
use crate::device;
use rayon::prelude::*;
use spliff_core::{SrelBundle, TableSpec};
use spliff_prover::{ProveError, TableInputStream};

pub(crate) struct Inputs<'a> {
    pub spec: &'a TableSpec,
    pub stream: &'a dyn TableInputStream,
    pub start: u64,
    pub rows: usize,
    /// Public statement and the bit offset of row zero of this table.
    pub statement: Option<(&'a [u8], usize)>,
}

impl Inputs<'_> {
    /// Fill zeroed staging panels. The stream supplies compact hint planes
    /// and row-major public words, even when only the last panel is short.
    pub fn fill(
        &self,
        dst: &mut [u32],
        height: usize,
        compiled: bool,
        parallel: bool,
    ) -> Result<(), ProveError> {
        let ties = self.spec.public_ties as usize;
        let hints = self.spec.num_hints as usize;
        let pitch = ties.div_ceil(32);
        let stride = height / 32;
        let words = (ties + hints) * stride;
        if words == 0 {
            for offset in (0..self.rows).step_by(height) {
                self.stream.fill_batch(
                    self.start + offset as u64,
                    height.min(self.rows - offset),
                    &mut [],
                    &mut [],
                );
            }
            return Ok(());
        }
        let fill = |scratch: &mut Vec<u32>, (i, panel): (usize, &mut [u32])| {
            let start = self.start + (i * height) as u64;
            let n = height.min(self.rows - i * height);
            let live = n.div_ceil(32);
            let (planes, advice) = panel.split_at_mut(ties * stride);
            let public = if compiled {
                // The pinned descriptors have whole 32-bit public words.
                &mut planes[..pitch * n]
            } else {
                scratch.clear();
                scratch.resize(pitch * n, 0);
                scratch.as_mut_slice()
            };
            self.stream
                .fill_batch(start, n, public, &mut advice[..hints * live]);
            if let Some((statement, base)) = self.statement {
                check_public(public, ties, statement, base + start as usize * ties)?;
            }
            let pad = |data: &mut [u32], count: usize| {
                if live != stride {
                    // Expand in reverse so no compact source is overwritten early.
                    for j in (0..count).rev() {
                        data.copy_within(j * live..(j + 1) * live, j * stride);
                        data[j * stride + live..(j + 1) * stride].fill(0);
                    }
                }
            };
            if !compiled && ties != 0 {
                spliff_cpu::panel::pack_public_planes(scratch, n, ties, &mut planes[..ties * live]);
                pad(planes, ties);
            }
            pad(advice, hints);
            Ok(())
        };
        if parallel && dst.len() > words {
            dst.par_chunks_exact_mut(words)
                .enumerate()
                .try_for_each_init(Vec::new, fill)
        } else {
            let mut scratch = Vec::new();
            dst.chunks_exact_mut(words)
                .enumerate()
                .try_for_each(|part| fill(&mut scratch, part))
        }
    }
}

fn check_public(
    public: &[u32],
    ties: usize,
    statement: &[u8],
    mut bit: usize,
) -> Result<(), ProveError> {
    if ties == 0 {
        return Ok(());
    }
    let mut diff = 0;
    for row in public.chunks_exact(ties.div_ceil(32)) {
        for (j, &word) in row.iter().enumerate() {
            let width = (ties - 32 * j).min(32);
            let shift = bit % 8;
            let bytes = (shift + width).div_ceil(8);
            let mut raw = [0; 8];
            raw[..bytes].copy_from_slice(&statement[bit / 8..][..bytes]);
            let expected = (u64::from_le_bytes(raw) >> shift) as u32;
            diff |= (word ^ expected) & (u32::MAX >> (32 - width));
            bit += width;
        }
    }
    if diff != 0 {
        return Err(ProveError::InvalidRow);
    }
    Ok(())
}

pub(crate) struct Program<'a> {
    pub spec: &'a TableSpec,
    pub kernel: usize,
    pub code: Vec<u32>,
}

impl<'a> Program<'a> {
    pub fn new(spec: &'a TableSpec) -> Result<Self, String> {
        if spec
            .constraints
            .iter()
            .any(|row| !row.wires_in_range(spec.num_wires))
        {
            return Err("constraint wire out of range".into());
        }
        if let Some(kernel) = compiled(spec) {
            return Ok(Self {
                spec,
                kernel,
                code: Vec::new(),
            });
        }
        let code = windows(spec.num_wires, &crate::schedule(spec)?);
        Ok(Self {
            spec,
            kernel: device::TRACE_WINDOW,
            code,
        })
    }

    // commit_binary receives already packed W. Don't synthesize a
    // full-width schedule of padding writes for an empty tile descriptor.
    pub fn packed(spec: &'a TableSpec) -> Self {
        Self {
            spec,
            kernel: device::TRACE_WINDOW,
            code: Vec::new(),
        }
    }
}

pub(crate) fn compiled(t: &TableSpec) -> Option<usize> {
    // Same complete single-table descriptor pins as the weighted Metal
    // writers. Width alone cannot distinguish a changed schedule or cone.
    let (name, digests, kernel): (_, &[&str], _) = match t.num_wires {
        20465 => (
            "sha256",
            &[
                "a8fe6369e37c6f4dbc50d8dbe867187cf3eadc4d2350dab0b6ad84468334271c",
                "18e2a9c0eff1b438e84eb2b3752f1f4e09c2989d888c03500342dbe55ea5e376",
            ],
            device::TRACE_SHA256,
        ),
        15962 => (
            "blake3",
            &[
                "03cf69dae44ed847c7eb5465074d4376cf8f65c991073925bbd7ba3edafdc397",
                "5f4d6060c4a0bc2493f71500ed59d55ed07f6dea73a41742c9b8e1ba61b9367d",
            ],
            device::TRACE_BLAKE3,
        ),
        102724 => (
            "keccak",
            &["4f136484a1cd6c33e6d380b3da8b10796c513493e7d13fd923b3bbf84c2597fc"],
            device::TRACE_KECCAK,
        ),
        _ => return None,
    };
    let bundle = SrelBundle {
        name: name.into(),
        tables: vec![t.clone()],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    // The pinned IV adds eight linear constraints. Both descriptors
    // use the same writer, which reads the supplied chaining words.
    let actual = blake3::hash(&bundle.try_encode()?);
    digests
        .iter()
        .any(|d| actual == blake3::Hash::from_hex(d).unwrap())
        .then_some(kernel)
}

const SLOTS: usize = 4096;
#[derive(Default)]
struct Level {
    normal: Vec<[u32; 2]>,
    add: Vec<[u32; 2]>,
    extra: Vec<[u32; 3]>,
}

impl Level {
    fn push(&mut self, mut op: [u32; 10]) {
        // A duplicated-input SkipAdd is a full adder. Preserve both
        // destinations even when the two slots aren't consecutive.
        if op[0] == 5 && op[2] == op[3] && op[4] == op[5] && op[6] == op[7] && op[8] == 0 {
            op[0] = 6;
            op[3] = op[4];
            op[4] = op[6];
        }
        let first = op[1] | op[0] << 12;
        if op[0] == 0 {
            self.normal.push([first, op[2]]);
            return;
        }
        let head = [first | op[2] << 16, op[3] | op[4] << 12];
        if op[0] == 5 || op[0] == 6 {
            self.add.push(head);
            self.extra
                .push([op[9], op[5] | op[6] << 12, op[7] | op[8] << 12]);
        } else {
            self.normal.push(head);
        }
    }

    fn emit(self, dst: &mut Vec<u32>) {
        dst.extend([
            (self.add.len() + self.normal.len()) as u32,
            self.add.len() as u32,
        ]);
        dst.extend(self.add.into_iter().chain(self.normal).flatten());
        dst.extend(self.extra.into_iter().flatten());
    }
}

// Reserve slots 0 and 1 for the constants in every window. A transfer
// packs a 19-bit global wire and a 12-bit local slot in a single word.
fn windows(width: u32, code: &[u32]) -> Vec<u32> {
    let mut data = vec![];
    use spliff_core::srel::{POPCOUNT_SCRATCH, POPCOUNT_WINDOW};
    let mut slots = vec![usize::MAX; width as usize + POPCOUNT_SCRATCH];
    slots[0] = 0;
    slots[1] = 1;
    let mut ops = code.chunks_exact(10).peekable();
    while ops.peek().is_some() {
        let mut wires = vec![0, 1];
        let mut loads = vec![];
        let mut levels: Vec<Level> = vec![];
        let mut written = vec![0; SLOTS];
        let mut read = vec![0; SLOTS];
        while let Some(&raw) = ops.peek() {
            let mut op: [u32; 10] = raw.try_into().unwrap();
            let inputs = [0, 2, 2, 1, 3, 7][op[0] as usize];
            let outputs = 1 + usize::from(op[0] == 5);
            if wires.len() + inputs + outputs > SLOTS
                || (op[1] == width && wires.len() + POPCOUNT_WINDOW > SLOTS)
            {
                break;
            }
            ops.next();
            for i in (1..2 + inputs).chain((outputs == 2).then_some(9)) {
                let slot = &mut slots[op[i] as usize];
                if *slot == usize::MAX {
                    *slot = wires.len();
                    wires.push(op[i]);
                }
                op[i] = *slot as u32;
            }
            // A level is a set of independent instructions. Track the
            // latest reader as well as the latest writer for reused wires.
            let outs = [op[1], op[9]];
            let dst = &outs[..outputs];
            let src = &op[2..2 + inputs];
            let mut depth = 0;
            for &i in dst.iter().chain(src) {
                depth = depth.max(written[i as usize]);
            }
            for &i in dst {
                depth = depth.max(read[i as usize]);
            }
            for &i in src {
                let k = i as usize;
                if k >= 2 && written[k] == 0 && read[k] == 0 {
                    loads.push((wires[k] << 12) | i);
                }
                read[k] = read[k].max(depth + 1);
            }
            for &i in dst {
                written[i as usize] = depth + 1;
            }
            if levels.len() == depth {
                levels.push(Level::default());
            }
            levels[depth].push(op);
        }
        let header = data.len();
        data.extend([loads.len() as u32, levels.len() as u32, 0]);
        data.extend(loads);
        for level in levels {
            level.emit(&mut data);
        }
        let begin = data.len();
        for (slot, wire) in wires.into_iter().enumerate().skip(2) {
            if wire < width && written[slot] != 0 {
                data.push((wire << 12) | slot as u32);
            }
            slots[wire as usize] = usize::MAX;
        }
        data[header + 2] = (data.len() - begin) as u32;
    }
    data
}
