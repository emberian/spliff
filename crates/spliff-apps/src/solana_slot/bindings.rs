//! Compile fixed row runs before the relation is hashed. The order of
//! arithmetic, memory and ROM descriptors is left alone.
use super::stride_runs;
use spliff_core::srel::{
    HotwireLinkSpec,
    WireLink::{self, *},
};

fn step(a: WireLink, b: WireLink) -> Option<(u32, u32)> {
    let (da, db) = match (a, b) {
        (Copy(a, b, n), Copy(c, d, m)) if (a.0, a.2, b.0, b.2, n) == (c.0, c.2, d.0, d.2, m) => {
            (c.1.checked_sub(a.1)?, d.1.checked_sub(b.1)?)
        }
        (Pin(a, n, v), Pin(b, m, x)) if (a.0, a.2, n, v) == (b.0, b.2, m, x) => {
            (b.1.checked_sub(a.1)?, 1)
        }
        _ => return None,
    };
    (da > 0 && db > 0).then_some((da, db))
}

pub(super) fn compact(hw: &mut HotwireLinkSpec) {
    hw.coalesce_bindings();
    let links = &mut hw.bindings;
    // Group equal columns across interleaved operations. Include the
    // constant in the pin key and both physical rows in the tie-break.
    let mut fixed = 0;
    for i in 0..links.len() {
        if !matches!(links[i], Copy(..) | Pin(..)) {
            links.swap(fixed, i);
            fixed += 1;
        }
    }
    links[fixed..].sort_unstable_by_key(|&link| match link {
        Copy(a, b, n) => (0, a.0, a.2, b.0, b.2, n, 0, a.1, b.1),
        Pin(a, n, v) => (1, a.0, a.2, 0, 0, n.into(), v, a.1, 0),
        _ => unreachable!(),
    });
    let mut at = fixed;
    let mut out = fixed;
    while at < links.len() {
        let mut end = at + 1;
        if let Some((da, db)) = links.get(end).and_then(|&b| step(links[at], b)) {
            end += 1;
            while end < links.len() && step(links[end - 1], links[end]) == Some((da, db)) {
                end += 1;
            }
            for (start, count) in stride_runs(end - at) {
                links[out] = match links[at + start as usize] {
                    Copy(a, b, n) => CopyStride(a, b, n, count, da, db),
                    Pin(a, n, v) => PinStride(a, n, v, count, da),
                    _ => unreachable!(),
                };
                out += 1;
            }
        } else {
            links[out] = links[at];
            out += 1;
        }
        at = end;
    }
    links.truncate(out);
    links.shrink_to_fit();
}

#[test]
fn preserves_interleaved_runs_and_endpoints() {
    use spliff_core::srel::Port;
    let mut hw = HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: vec![],
    };
    for i in 0..65536 {
        hw.bindings
            .push(Copy(Port(0, 3 * i, 4), Port(2, 5 * i, 7), 31));
        hw.bindings.push(Pin(Port(1, i, 9), 8, u64::from(i % 2)));
    }
    let expected = hw.bindings.clone();
    compact(&mut hw);
    assert_eq!(hw.bindings.len(), 4);
    let mut actual: Vec<_> = hw
        .bindings
        .iter()
        .flat_map(|link| (0..link.repetitions()).map(move |i| link.instance(i).unwrap()))
        .collect();
    actual.sort_unstable_by_key(|&link| match link {
        Copy(a, ..) => 2 * (a.1 / 3),
        Pin(a, ..) => 2 * a.1 + 1,
        _ => unreachable!(),
    });
    assert_eq!(actual, expected);
}
