//! Trace selection and compilation. Public schedule() stays in the shared
//! ten-word format. Only this backend's window bytecode uses local indices.
use crate::device;
use spliff_core::{SrelBundle, TableSpec};

pub(crate) struct Program<'a> {
    pub spec: &'a TableSpec,
    pub kernel: usize,
    pub code: Vec<u32>,
}

impl<'a> Program<'a> {
    // Validate before creating a CPU session, which assumes a valid schedule.
    pub fn new(spec: &'a TableSpec) -> Result<Self, String> {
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
    let (name, digest, pinned, kernel) = match t.num_wires {
        20562 => (
            "sha256",
            "4ee378dc2d40a9077ecf3333e7a200543421f54c0d08eb2ff717c71d04762d97",
            "b59020d2879b7ae50b633ead831006f71db03dfc458a38ae7bb39b220e3abba0",
            device::TRACE_SHA256,
        ),
        16090 => (
            "blake3",
            "5d0846f88c5a38cf04a30d2f886d3224edf122d3d01bfc9bce34de390e6dc960",
            "1dac91cf5d61b2310fdfc3d5f0a0dcb2acb7a4a84431961b0dde15d903731115",
            device::TRACE_BLAKE3,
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
    [digest, pinned]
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
