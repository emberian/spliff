//! Public commitments identify the decision inputs. The generated IDs
//! determine which score is broadcast and where inequalities are strict.
use super::*;
use spliff_core::srel::WireLink::Pin;

pub(super) const OLD_GREEDY: &str = "qwen4-35b-a3b/greedy";
pub(super) const OLD_ROUTERS: &str = "qwen4-35b-a3b/router-choices";

const VOCAB: usize = 248_320;
const LANES: usize = 16;
const GROUPS: usize = VOCAB / LANES;
const MIN: u32 = 0x0080_0001;
const MAX: u32 = 0xff7f_ffff;
const KEYS: u32 = 2;
const WIN: u32 = KEYS + 512;
const STRICT: u32 = WIN + 32;
const MARGINS: u32 = STRICT + LANES as u32;
const LOW: u32 = MARGINS + 512;
const HIGH: u32 = LOW + 512;

// A lossless ordered representation of finite binary32 values modulo
// the equality of +0 and -0. The digest uses these words in LE order.
fn ordered(raw: u32) -> Result<u32> {
    let magnitude = raw & 0x7fff_ffff;
    if magnitude >= 0x7f80_0000 {
        return Err("non-finite language-head score".into());
    }
    Ok(if raw >> 31 == 0 {
        0x8000_0000 + magnitude
    } else {
        0x8000_0000 - magnitude
    })
}

fn margin_table(archived: bool) -> TableSpec {
    let end = if archived {
        HIGH + 512
    } else {
        LOW + 8 * LANES as u32
    };
    let mut t = table("stable_argmax_16", end - 2);
    for j in 0..LANES as u32 {
        let key = KEYS + 32 * j;
        let mut cmp = Port::default();
        cmp.word(WIN, 32, 1);
        cmp.word(key, 32, -1);
        cmp.add(STRICT + j, -1);
        cmp.word(MARGINS + 32 * j, 32, -1);
        cmp.check(&mut t);
        // The top nine bits must contain between one and eight ones.
        // That leaves [2^23, MAX]. Exclude exactly 2^23 by requiring
        // at least one set bit outside bit 23. Both counts fit one byte.
        if !archived {
            let base = LOW + 8 * j;
            for (start, dst, width) in [(23, base, 3), (0, base + 3, 5)] {
                let mut count = Port::default();
                for b in start..32 {
                    if start == 23 || b != 23 {
                        count.add(key + b, 1);
                    }
                }
                count.add(1, -1);
                count.word(dst, width, -1);
                count.check(&mut t);
            }
            continue;
        }
        for (base, sign, bound) in [(LOW, -1, MIN), (HIGH, 1, MAX)] {
            let mut range = Port::default();
            range.word(key, 32, 1);
            range.word(base + 32 * j, 32, sign);
            range.add(1, -i64::from(bound));
            range.check(&mut t);
        }
    }
    t
}

fn strict(group: usize, winner: usize) -> u64 {
    (1 << winner.saturating_sub(group * LANES).min(LANES)) - 1
}

fn finite_byte(k: u32) -> u8 {
    let top = (k >> 23).count_ones() - 1;
    let rest = (k & !(1 << 23)).count_ones() - 1;
    (top | rest << 3) as u8
}

fn margins(w: &mut Witness, rows: Vec<(Vec<u32>, usize)>, archived: bool) {
    let n = rows.len() * GROUPS;
    let spec = margin_table(archived);
    if archived {
        w.table(spec, n, |_, _| unreachable!("archived verification key"));
        return;
    }
    w.packed(spec, n, move |out| {
        let group = |i: usize| {
            let (keys, winner) = &rows[i / GROUPS];
            (
                &keys[(i % GROUPS) * LANES..][..LANES],
                keys[*winner],
                strict(i % GROUPS, *winner),
            )
        };
        out.words(LANES, |i, j| group(i).0[j]);
        out.bits(32 + LANES, |i| {
            let (_, best, mask) = group(i);
            u64::from(best) | mask << 32
        });
        out.words(LANES, |i, j| {
            let (keys, best, mask) = group(i);
            best - keys[j] - ((mask >> j) & 1) as u32
        });
        out.words(LANES / 4, |i, j| {
            let keys = &group(i).0[4 * j..];
            u32::from_le_bytes(std::array::from_fn(|k| finite_byte(keys[k])))
        });
    });
}

#[cfg(test)]
fn archived_group(r: &mut Row, row: &[u32], winner: usize, group: usize) {
    let keys = &row[group * LANES..][..LANES];
    let best = row[winner];
    let mask = strict(group, winner);
    for &k in keys {
        r.put(k.into(), 32);
    }
    r.put(best.into(), 32);
    r.put(mask, LANES);
    for (j, &k) in keys.iter().enumerate() {
        r.put(u64::from(best - k) - ((mask >> j) & 1), 32);
    }
    for &k in keys {
        r.put((k - MIN).into(), 32);
    }
    for &k in keys {
        r.put((MAX - k).into(), 32);
    }
}

fn scores(raw: &[u8], winner: usize) -> Result<Vec<u32>> {
    if raw.len() != VOCAB * 4 || winner >= VOCAB {
        return Err("wrong vocabulary shape".into());
    }
    let keys = raw
        .chunks_exact(4)
        .map(|b| ordered(u32::from_le_bytes(b.try_into().unwrap())))
        .collect::<Result<Vec<_>>>()?;
    if keys
        .iter()
        .enumerate()
        .any(|(v, &k)| k > keys[winner] || (v < winner && k == keys[winner]))
    {
        return Err("greedy winner disagrees with request".into());
    }
    Ok(keys)
}

/// Full-vocabulary decisions for consecutive output indices in 0..16.
pub fn greedy(root: &Path, outputs: std::ops::Range<usize>) -> Result<Witness> {
    if outputs.is_empty() || outputs.end > 16 {
        return Err("expected output indices in 0..16".into());
    }
    let g = layout::geometry(&layout::layout());
    let mut f = capture(root, &g)?;
    let ids = packet()?.generated;
    let mut rows = Vec::with_capacity(outputs.len());
    for i in outputs.clone() {
        let winner = ids[i] as usize;
        let raw = read(&mut f, g.trace.scores + (4 * i * VOCAB) as u64, VOCAB * 4)?;
        rows.push((scores(&raw, winner)?, winner));
    }
    greedy_rows(outputs.start, rows, false, false)
}

fn greedy_rows(
    start: usize,
    rows: Vec<(Vec<u32>, usize)>,
    key_only: bool,
    archived: bool,
) -> Result<Witness> {
    let mut public = statement_data(start);
    public.push(rows.len() as u8);
    let mut w = Witness::new(
        if archived {
            OLD_GREEDY
        } else {
            "qwen4-35b-a3b/greedy/v2"
        },
        &public,
    );
    let mut trees = Trees::new(key_only);
    trees.archived = archived;
    let mut roots = Vec::with_capacity(32 * (rows.len() + 2));
    let mut spans = Vec::with_capacity(rows.len());
    let mut data = Zeroizing::new(if key_only {
        Vec::new()
    } else {
        vec![0u8; VOCAB * 4]
    });
    for (keys, _) in &rows {
        if key_only {
            roots.extend([0; 32]);
            spans.push(trees.hash_shape(VOCAB * 4));
        } else {
            for (dst, key) in data.as_chunks_mut::<4>().0.iter_mut().zip(keys) {
                *dst = key.to_le_bytes();
            }
            roots.extend(blake3::hash(&data).as_bytes());
            spans.push(trees.hash(&data));
        }
    }
    trees.install(&mut w)?;
    let id = w.srel.tables.len() as u16;
    for (position, (span, (_, winner))) in spans.iter().zip(&rows).enumerate() {
        let base = position * GROUPS;
        let best = P(
            id,
            (base + winner / LANES) as u32,
            KEYS + (winner % LANES) as u32 * 32,
        );
        if archived {
            for group in 0..GROUPS {
                let row = (base + group) as u32;
                span.bind(&mut trees.links, group * 64, P(id, row, KEYS), 64);
                trees.links.push(Copy(best, P(id, row, WIN), 32));
                trees
                    .links
                    .push(Pin(P(id, row, STRICT), LANES as u8, strict(group, *winner)));
            }
        } else {
            let first = base as u32;
            span.bind_rows(&mut trees.links, 0, P(id, first, KEYS), 64, GROUPS, 1, 1);
            trees.links.push(Copy(best, P(id, first, WIN), 32));
            copy_rows(
                &mut trees.links,
                P(id, first, WIN),
                P(id, first + 1, WIN),
                32,
                GROUPS - 1,
                1,
            );
            let pivot = winner / LANES;
            for (start, n) in [(0, pivot), (pivot, 1), (pivot + 1, GROUPS - pivot - 1)] {
                trees::pin_rows(
                    &mut trees.links,
                    P(id, first + start as u32, STRICT),
                    LANES as u8,
                    strict(start, *winner),
                    n,
                    1,
                );
            }
        }
        trees
            .links
            .push(Copy(span.root, P(id + 1, position as u32, 2), 256));
    }
    margins(&mut w, rows, archived);
    trees.finish(&mut w, roots);
    Ok(w)
}

/// All 2,560 stable top-eight decisions. The public prefix contains each
/// probability-row digest, then the ranked ID and selected leaf digests.
pub fn routers(root: &Path) -> Result<Witness> {
    let g = layout::geometry(&layout::layout());
    let mut f = capture(root, &g)?;
    let mut rows = Vec::with_capacity(LAYERS * 64);
    for d in &g.trace.routers {
        let raw = read(&mut f, d.probabilities, 64 * 1024)?;
        let ranks = read(&mut f, d.ranks, 64 * SLOTS)?;
        for (probs, ids) in raw.chunks_exact(1024).zip(ranks.chunks_exact(SLOTS)) {
            rows.push(router::Decision::parse(probs, ids)?);
        }
    }
    router_rows(rows, false, false)
}

fn router_rows(rows: Vec<router::Decision>, key_only: bool, archived: bool) -> Result<Witness> {
    let mut w = Witness::new(
        if archived {
            OLD_ROUTERS
        } else {
            "qwen4-35b-a3b/router-choices/v2"
        },
        &statement_data(0),
    );
    let mut trees = Trees::new(key_only);
    trees.archived = archived;
    let mut roots = Vec::with_capacity(32 * (rows.len() + 2));
    let ids: Vec<_> = rows.iter().flat_map(|r| r.ids).collect();
    let ranks = trees.hash(&ids);
    let leaves: Vec<u8> = ids
        .iter()
        .enumerate()
        .flat_map(|(i, &id)| router::leaf(i / (64 * SLOTS), id).iter().copied())
        .collect();
    let selected = trees.hash(&leaves);
    // Compression table, rank table, one lookup table per layer, roots.
    let public = 2 + rows.len().div_ceil(64) as u16;
    if archived {
        for (i, row) in rows.iter().enumerate() {
            let bytes = row.scores.map(u32::to_le_bytes);
            let probs = trees.hash(bytes.as_flattened());
            roots.extend(blake3::hash(bytes.as_flattened()).as_bytes());
            probs.bind(&mut trees.links, 0, P(1, i as u32, router::SCORES), 1024);
            ranks.bind(
                &mut trees.links,
                i * SLOTS,
                P(1, i as u32, router::IDS),
                SLOTS,
            );
            trees
                .links
                .push(Copy(probs.root, P(public, i as u32, 2), 256));
            let layer = 2 + (i / 64) as u16;
            let token = (i % 64) as u32;
            for slot in 0..SLOTS {
                let base = 2 + (slot * router::SLOT_BITS) as u32;
                trees.links.push(Copy(
                    P(1, i as u32, router::HOT + (slot * EXPERTS) as u32),
                    P(layer, token, base),
                    EXPERTS as u16,
                ));
                selected.bind(
                    &mut trees.links,
                    32 * (i * SLOTS + slot),
                    P(layer, token, base + EXPERTS as u32),
                    32,
                );
            }
        }
    } else {
        trees.probabilities(&rows, public, &mut roots);
        for i in 0..8.min(rows.len()) {
            ranks.bind_rows(
                &mut trees.links,
                i * SLOTS,
                P(1, i as u32, router::IDS),
                SLOTS,
                (rows.len() - i).div_ceil(8),
                1,
                8,
            );
        }
        for (layer, chunk) in rows.chunks(64).enumerate() {
            let first = 64 * layer;
            for slot in 0..SLOTS {
                let base = 2 + (slot * router::SLOT_BITS) as u32;
                let table = layer as u16 + 2;
                copy_rows(
                    &mut trees.links,
                    P(1, first as u32, router::HOT + (slot * EXPERTS) as u32),
                    P(table, 0, base),
                    EXPERTS as u16,
                    chunk.len(),
                    1,
                );
                selected.bind_rows(
                    &mut trees.links,
                    32 * (first * SLOTS + slot),
                    P(table, 0, base + EXPERTS as u32),
                    32,
                    chunk.len(),
                    4,
                    1,
                );
            }
        }
    }
    for (span, bytes) in [(ranks, &ids), (selected, &leaves)] {
        trees.links.push(Copy(
            span.root,
            P(public, (roots.len() / 32) as u32, 2),
            256,
        ));
        roots.extend(blake3::hash(bytes).as_bytes());
    }
    trees.install(&mut w)?;
    if archived {
        router::archived_decisions(&mut w, rows.len());
    } else if key_only {
        w.table(router::decision_spec(), rows.len(), |_, _| {
            unreachable!("verification key")
        });
    } else {
        router::decisions(&mut w, rows);
    }
    for (layer, chunk) in ids.chunks(64 * SLOTS).enumerate() {
        let privacy = RouterPrivacy::PrivateMlweOneHot;
        if key_only {
            w.table(
                router::layer_spec(layer, privacy),
                chunk.len() / SLOTS,
                |_, _| unreachable!("verification key"),
            );
        } else {
            router::layer_table(&mut w, layer, Arc::new(chunk.to_vec()), privacy);
        }
    }
    trees.finish(&mut w, roots);
    Ok(w)
}

/// Reconstruct the decision relation from request IDs and one expected
/// hash of ordered score words per generated position, without a trace.
pub fn greedy_verifier(
    model: &[u8],
    request: &[u8],
    outputs: std::ops::Range<usize>,
    digests: &[[u8; 32]],
) -> Result<(VerifierKey, Vec<u8>)> {
    greedy_key(model, request, outputs, digests, false)
}

pub(super) fn greedy_key(
    model: &[u8],
    request: &[u8],
    outputs: std::ops::Range<usize>,
    digests: &[[u8; 32]],
    archived: bool,
) -> Result<(VerifierKey, Vec<u8>)> {
    if model != router::KEY
        || request != REQUEST
        || outputs.is_empty()
        || outputs.end > 16
        || digests.len() != outputs.len()
    {
        return Err("unexpected greedy statement".into());
    }
    let ids = packet()?.generated;
    let rows = outputs
        .clone()
        .map(|i| (Vec::new(), ids[i] as usize))
        .collect();
    let mut w = greedy_rows(outputs.start, rows, true, archived)?;
    w.statement[..digests.len() * 32].copy_from_slice(digests.as_flattened());
    Ok((VerifierKey::from_srel(w.srel), w.statement))
}

/// Reconstruct all 40 x 64 router decisions from public inputs. Digests
/// are in layer-major order, followed by digests of the IDs and corresponding leaves.
pub fn routers_verifier(
    model: &[u8],
    request: &[u8],
    digests: &[[u8; 32]],
) -> Result<(VerifierKey, Vec<u8>)> {
    routers_key(model, request, digests, false)
}

pub(super) fn routers_key(
    model: &[u8],
    request: &[u8],
    digests: &[[u8; 32]],
    archived: bool,
) -> Result<(VerifierKey, Vec<u8>)> {
    if model != router::KEY || request != REQUEST || digests.len() != LAYERS * 64 + 2 {
        return Err("unexpected router statement".into());
    }
    let row = router::Decision {
        scores: [0; EXPERTS],
        ids: std::array::from_fn(|i| i as u8),
    };
    let mut w = router_rows(vec![row; LAYERS * 64], true, archived)?;
    w.statement[..digests.len() * 32].copy_from_slice(digests.as_flattened());
    Ok((VerifierKey::from_srel(w.srel), w.statement))
}

#[cfg(test)]
#[path = "compact_tests.rs"]
mod compact_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::check_row;

    #[test]
    fn finite_order_and_strict_ties() -> Result<()> {
        assert_eq!(ordered(f32::MIN.to_bits())?, MIN);
        assert_eq!(ordered(f32::MAX.to_bits())?, MAX);
        assert_eq!(ordered((-0f32).to_bits())?, ordered(0)?);
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(ordered(x.to_bits()).is_err());
        }
        let mut raw = vec![0u8; VOCAB * 4];
        let winner = 17;
        raw[4 * winner..][..4].copy_from_slice(&1f32.to_le_bytes());
        raw[4 * (VOCAB - 1)..].copy_from_slice(&1f32.to_le_bytes());
        let keys = scores(&raw, winner)?;
        assert!(scores(&raw, VOCAB - 1).is_err());
        let mut w = Witness::new("margins", &[]);
        margins(&mut w, vec![(keys, winner)], false);
        assert!(w.srel.tables[0].constraints.iter().all(|g| g.is_linear()));
        for i in [0, 1, GROUPS - 1] {
            let mut row = check_row(&w, 0, i as u64);
            for b in [KEYS, WIN, STRICT + 15, MARGINS, LOW, LOW + 3] {
                row[b as usize] ^= true;
                assert!(!w.srel.tables[0].check_assignment(&row));
                row[b as usize] ^= true;
            }
        }
        Ok(())
    }

    #[test]
    fn stable_top_eight() -> Result<()> {
        let mut raw = [0u8; 1024];
        raw[1020..].copy_from_slice(&1f32.to_le_bytes());
        let ids = [255, 0, 1, 2, 3, 4, 5, 6];
        let row = router::Decision::parse(&raw, &ids)?;
        assert!(router::Decision::parse(&raw, &[255, 0, 1, 2, 3, 4, 5, 7]).is_err());
        let mut w = Witness::new("rank", &[]);
        router::decisions(&mut w, vec![row]);
        let mut z = check_row(&w, 0, 0);
        for b in [
            router::IDS,
            router::HOT,
            router::SCORES,
            router::SCORES + 32 * 255 + 29,
        ] {
            z[b as usize] ^= true;
            assert!(!w.srel.tables[0].check_assignment(&z));
            z[b as usize] ^= true;
        }
        Ok(())
    }

    #[test]
    #[ignore = "standalone folded proof of 129 router decisions and their digests"]
    fn router_digest_links() -> Result<()> {
        use spliff_core::{SpliffProof, TerminalProfile};
        let rows = (0..129)
            .map(|i| {
                let mut scores = [0; EXPERTS];
                scores[i] = 1f32.to_bits();
                let mut ids: [u8; EXPERTS] = std::array::from_fn(|j| j as u8);
                ids[..=i].rotate_right(1);
                router::Decision {
                    scores,
                    ids: ids[..SLOTS].try_into().unwrap(),
                }
            })
            .collect();
        let w = router_rows(rows, false, false)?;
        let proof = spliff_prover::try_prove_relation_with_profile(
            &spliff_cpu::CpuEngine::new(),
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::default(),
            TerminalProfile::CompactZk,
        )
        .unwrap();
        assert!(!SpliffProof::from_bytes(&proof).unwrap().needs_replay());
        let mut stmt = w.statement;
        let vk = VerifierKey::from_srel(SrelBundle::decode(&w.srel.encode()).unwrap());
        assert!(vk.verify(&stmt, &proof));
        for i in [0, 128 * 32, 129 * 32, 130 * 32] {
            stmt[i] ^= 1;
            assert!(!vk.verify(&stmt, &proof));
            stmt[i] ^= 1;
        }
        Ok(())
    }
}
