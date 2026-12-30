//! FIPS 204 SampleInBall. The rejection pattern, accepted bytes, signs
//! and shuffle positions are witness data. All rate bytes are visited,
//! including the unused suffix after the 39th acceptance.
use super::*;

const TAU: usize = 39;
const FIRST: usize = 256 - TAU;
const COUNT: u32 = TAU as u32 + 1;
const STATE: u32 = COUNT + 8 * TAU as u32;
const BEFORE: u32 = 2;
const AFTER: u32 = BEFORE + STATE;
const BYTE: u32 = AFTER + STATE;
const DELTA: u32 = BYTE + 8;

#[derive(Clone, Copy, zeroize::Zeroize)]
struct Prefix {
    n: usize,
    bytes: [u8; TAU],
}

impl Prefix {
    fn write(self, row: &mut Row) {
        row.select(self.n, COUNT as usize);
        row.bytes(&self.bytes);
    }
    fn step(mut self, byte: u8) -> (Self, usize) {
        let threshold = FIRST + self.n % TAU;
        let delta = 256 + threshold - byte as usize;
        if self.n < TAU && delta >= 256 {
            self.bytes[self.n] = byte;
            self.n += 1;
        }
        (self, delta)
    }
}
#[derive(zeroize::Zeroize)]
struct Draw {
    before: Prefix,
    byte: u8,
}

#[derive(zeroize::Zeroize)]
pub(super) struct Sample {
    draws: Vec<Draw>,
    choices: [u8; TAU],
    signs: u64,
}

impl Sample {
    pub(super) fn new(states: &mut Vec<State>, seed: &[u8]) -> Self {
        let mut state = shake(states, seed);
        let signs = state[0];
        let mut draws = Vec::with_capacity(128);
        let mut prefix = Prefix {
            n: 0,
            bytes: [0; TAU],
        };
        loop {
            for lane in &state[usize::from(draws.is_empty())..17] {
                for byte in lane.to_le_bytes() {
                    draws.push(Draw {
                        before: prefix,
                        byte,
                    });
                    prefix = prefix.step(byte).0;
                }
            }
            if prefix.n == TAU {
                break;
            }
            states.push(state);
            keccak::f1600(&mut state);
        }
        Self {
            draws,
            choices: prefix.bytes,
            signs,
        }
    }
    fn shuffle(&self, mut emit: impl FnMut(usize, usize, &Poly)) -> Poly {
        let mut c = [0; 256];
        for (k, &j) in self.choices.iter().enumerate() {
            let (i, j) = (FIRST + k, j as usize);
            c[i] = c[j];
            c[j] = 1 - 2 * ((self.signs >> k) & 1) as i64;
            emit(i, j, &c);
        }
        c.map(|x| x.rem_euclid(Q))
    }
    pub(super) fn polynomial(&self) -> Poly {
        self.shuffle(|_, _, _| {})
    }
}

fn draw_spec() -> TableSpec {
    let mut t = table("sample_rejection", DELTA + 9 - 2);
    // Threshold 217+k is at most 255. At k=39 compare against
    // 217 again and leave the absorbing state unchanged.
    let mut terms = vec![(DELTA, 9, 1), (BYTE, 8, 1)];
    for k in 0..TAU as u32 {
        terms.push((BEFORE + k, 1, -i64::from(k)));
    }
    equation(&mut t, &terms, -(256 + FIRST as i64));
    for base in [BEFORE, AFTER] {
        linear(&mut t, (0..COUNT).map(|j| (base + j, 1)).chain([(1, -1)]));
    }
    let mut prev = 0;
    for k in 0..COUNT {
        let take = if k == COUNT - 1 {
            0
        } else {
            and_wire(&mut t, BEFORE + k, DELTA + 8)
        };
        linear(
            &mut t,
            [(AFTER + k, 1), (BEFORE + k, -1), (prev, -1), (take, 1)],
        );
        if k < COUNT - 1 {
            for b in 0..8 {
                let off = COUNT + 8 * k + b;
                t.constraints.push(SparseRow::product(
                    vec![(AFTER + off, 1), (BEFORE + off, -1)],
                    take,
                    BYTE + b,
                ));
            }
        }
        prev = take;
    }
    t
}

const SIGNS: u32 = 2;
const INDICES: u32 = SIGNS + TAU as u32;
const POLY: u32 = INDICES + 8 * TAU as u32;
const START: u32 = POLY + 256 * 23;

fn shuffle_spec() -> TableSpec {
    // One selector, one occupancy bit and one negative bit per position.
    let width: u32 = (FIRST as u32..256).map(|i| 3 * (i + 1)).sum();
    let mut t = table("sample_in_ball", START + width - 2);
    let mut base = START;
    let mut old = [[0u32; 2]; 256];
    for k in 0..TAU {
        let i = FIRST + k;
        let sel = base;
        base += i as u32 + 1;
        linear(&mut t, (sel..base).map(|w| (w, 1)).chain([(1, -1)]));
        let mut terms = vec![(INDICES + 8 * k as u32, 8, -1)];
        for j in 0..=i {
            terms.push((sel + j as u32, 1, j as i64));
        }
        equation(&mut t, &terms, 0);
        let sign = SIGNS + k as u32;
        // Position i was empty. Replace the selected position below i
        // and recover c[i] by conserving both populations after insertion.
        // If selected == i the inserted sign appears at i directly.
        for (b, extra) in [1, sign].into_iter().enumerate() {
            let mut sum = vec![(extra, 1)];
            for j in 0..=i {
                let new = base + 2 * j as u32 + b as u32;
                let prev = old[j][b];
                if j < i {
                    let d = sel + j as u32;
                    let insert = if b == 0 { d } else { and_wire(&mut t, d, sign) };
                    t.constraints.push(SparseRow::product(
                        vec![(prev, 1), (insert, 1), (new, -1)],
                        prev,
                        d,
                    ));
                }
                sum.extend([(prev, 1), (new, -1)]);
                old[j][b] = new;
            }
            linear(&mut t, sum);
        }
        base += 2 * (i as u32 + 1);
    }
    for (i, [present, negative]) in old.into_iter().enumerate() {
        equation(
            &mut t,
            &[
                (POLY + 23 * i as u32, 23, 1),
                (present, 1, -1),
                (negative, 1, 2 - Q),
            ],
            0,
        );
    }
    t
}

fn write_shuffle(row: &mut Row, sample: &Sample, c: &Poly) {
    row.put(sample.signs & ((1 << TAU) - 1), TAU);
    row.bytes(&sample.choices);
    for &x in c {
        row.put(x as u64, 23);
    }
    sample.shuffle(|i, j, poly| {
        row.select(j, i + 1);
        for &v in &poly[..=i] {
            row.put((v != 0) as u64, 1);
            row.put((v < 0) as u64, 1);
        }
    });
}

pub(super) fn attach(
    w: &mut Witness,
    records: &Arc<Vec<Record>>,
    params: &[Parameters],
    ntt: u16,
    links: &mut Vec<WireLink>,
) {
    let uniform = params.iter().all(|rec| rec.blocks == params[0].blocks);
    let mut offsets = vec![0usize];
    for rec in params.iter() {
        offsets.push(offsets.last().unwrap() + rec.trials() as usize);
    }
    let r = records.clone();
    let trial = w.table(draw_spec(), *offsets.last().unwrap(), move |i, row| {
        let index = if uniform {
            i / offsets[1]
        } else {
            offsets.partition_point(|&start| start <= i) - 1
        };
        let draw = &r[index].sample.draws[i - offsets[index]];
        let (after, delta) = draw.before.step(draw.byte);
        draw.before.write(row);
        after.write(row);
        row.put(draw.byte.into(), 8);
        row.put(delta as u64, 9);
    });
    let r = records.clone();
    let shuffle = w.table(shuffle_spec(), params.len(), move |i, row| {
        write_shuffle(row, &r[i].sample, &r[i].polys[4])
    });
    let first_link = links.len();
    let mut start = 0u32;
    for (i, rec) in params.iter().enumerate() {
        let index = i as u32;
        let end = start + rec.trials();
        // Initial one-hot count 0 and an empty buffer.
        links.push(Pin(Port(trial, start, BEFORE), COUNT as u8, 1));
        pin(links, Port(trial, start, BEFORE + COUNT), &[0; TAU]);
        for j in start..end {
            let offset = j - start + 8;
            links.push(Copy(
                Port(KECCAK, rec.first + offset / 136, OUT + 8 * (offset % 136)),
                Port(trial, j, BYTE),
                8,
            ));
            if j + 1 < end {
                links.push(Copy(
                    Port(trial, j, AFTER),
                    Port(trial, j + 1, BEFORE),
                    STATE as u16,
                ));
            }
        }
        links.push(Pin(Port(trial, end - 1, AFTER + TAU as u32), 1, 1));
        links.push(Copy(
            Port(trial, end - 1, AFTER + COUNT),
            Port(shuffle, index, INDICES),
            8 * TAU as u16,
        ));
        links.push(Copy(
            Port(KECCAK, rec.first, OUT),
            Port(shuffle, index, SIGNS),
            TAU as u16,
        ));
        links.push(Copy(
            Port(shuffle, index, POLY),
            Port(ntt, 9 * index + 4, 2),
            256 * 23,
        ));
        if uniform {
            repeat_links(&mut links[first_link..], params.len(), w);
            break;
        }
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::rebuild;
    use super::*;

    #[test]
    fn inclusive_threshold_rejections_and_done() {
        let t = draw_spec();
        for n in 0..=TAU {
            let before = Prefix { n, bytes: [0; TAU] };
            for byte in [0, 217, 218, 254, 255] {
                let (after, delta) = before.step(byte);
                let accepted = n < TAU && byte as usize <= FIRST + n;
                assert_eq!(after.n, n + usize::from(accepted));
                let mut row = rebuild(&t, |row| {
                    before.write(row);
                    after.write(row);
                    row.put(byte.into(), 8);
                    row.put(delta as u64, 9);
                });
                row[(DELTA + 8) as usize] ^= true;
                assert!(!t.check_assignment(&row));
            }
        }
    }

    #[test]
    fn shuffle_repeated_positions_and_self_moves() {
        let t = shuffle_spec();
        let mut sample = Sample {
            draws: vec![],
            signs: 0x5555555555,
            choices: [0; TAU],
        };
        for self_moves in [false, true] {
            if self_moves {
                sample.choices = from_fn(|j| (FIRST + j) as u8);
            }
            let c = sample.polynomial();
            assert_eq!(c.iter().filter(|&&x| x != 0).count(), TAU);
            let mut row = rebuild(&t, |row| write_shuffle(row, &sample, &c));
            for j in [SIGNS, INDICES, POLY, START, START + 218, t.num_wires - 1] {
                row[j as usize] ^= true;
                assert!(!t.check_assignment(&row));
                row[j as usize] ^= true;
            }
        }
    }
}
