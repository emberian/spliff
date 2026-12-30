//! Shared-key byte decomposition. All four images of every table are
//! checked before mixing. Replay authenticates the contracted column.
use super::{dot_pairs, Bridge, BridgeError};
use crate::FoldedTableState;
use rayon::prelude::*;
use spliff_core::{
    b4::{spectrum, BlockKey, IMAGE, PRIMES},
    field::B4_RANK as R,
    B4_N as N,
};

pub struct PlaneFold {
    pub digest: [u8; 32],
    pub z: Vec<i32>,
    pub bridge: Bridge,
    pub signs: Vec<[i8; 4]>,
}

fn digit(x: i32, plane: usize) -> i32 {
    let b = x.to_le_bytes()[plane];
    if plane == 3 {
        i32::from(b as i8)
    } else {
        i32::from(b)
    }
}

// Return coefficient order, matching BlockKey::lift_image.
fn image(key: &BlockKey, z: &[i32], plane: usize) -> Vec<u32> {
    let freq: Vec<_> = z
        .chunks(N)
        .enumerate()
        .filter(|(_, chunk)| chunk.iter().any(|&x| digit(x, plane) != 0))
        .map(|(i, chunk)| (i, spectrum(chunk.iter().map(|&x| digit(x, plane)))))
        .collect();
    // Zero planes still contribute their full canonical image to the hash.
    if freq.is_empty() {
        return vec![0; IMAGE];
    }
    let mut out = Vec::with_capacity(IMAGE);
    for rank in 0..R {
        let r = dot_pairs(freq.iter().map(|(i, w)| (&key.native[i * R + rank], w)));
        out.extend(r.p1);
        out.extend(r.p2);
    }
    out
}

fn signs(seed: &[u8; 32], n: usize) -> Vec<[i8; 4]> {
    // Each nibble supplies one sign for each byte plane of a table.
    let mut out = vec![[0i8; 4]; n];
    let mut xof = blake3::Hasher::new_keyed(seed).finalize_xof();
    let mut buf = vec![0u8; n.div_ceil(2)];
    xof.fill(&mut buf);
    for (i, row) in out.iter_mut().enumerate() {
        let nibble = (buf[i / 2] >> (4 * (i % 2))) & 0x0f;
        for p in 0..4 {
            row[p] = if (nibble >> p) & 1 == 0 { 1 } else { -1 };
        }
    }
    out
}

impl PlaneFold {
    /// Every state uses a prefix of the same key. Unequal heights are
    /// zero-extended, including a partial final polynomial. Each table
    /// adds four signed digits per coordinate. Check the actual mixed
    /// column's norm and retain the full signed i32 quotient.
    pub fn checked(
        key: &BlockKey,
        context: &[u8; 32],
        states: &[FoldedTableState],
    ) -> Result<Self, BridgeError> {
        if states.is_empty() || states.len() > u16::MAX as usize {
            return Err(BridgeError::Shape);
        }
        let mut h = blake3::Hasher::new_keyed(context);
        h.update(b"spliff/b4/byte-planes/v1")
            .update(&(states.len() as u64).to_le_bytes());
        let mut width = 0;
        let mut planes = Vec::with_capacity(states.len());
        for (i, t) in states.iter().enumerate() {
            let len = t.folded_z.len();
            if t.table_idx as usize != i || len == 0 || len > 65536 || len.div_ceil(N) > key.rings()
            {
                return Err(BridgeError::Shape);
            }
            width = width.max(len);
            let folded = BlockKey::lift_image(&t.folded_b4_cm).ok_or(BridgeError::NonCanonical)?;
            let images: Vec<_> = (0..4)
                .into_par_iter()
                .map(|p| image(key, &t.folded_z, p))
                .collect();
            for (index, &expected) in folded.iter().enumerate() {
                let modulus = u64::from(PRIMES[index / N % 2]);
                let v = images
                    .iter()
                    .rev()
                    .fold(0u64, |a, plane| (a << 8) + u64::from(plane[index]));
                if v % modulus != u64::from(expected) {
                    return Err(BridgeError::Residue { index });
                }
            }
            h.update(&t.table_idx.to_le_bytes())
                .update(&t.active_rows.to_le_bytes())
                .update(&t.num_panels.to_le_bytes())
                .update(&t.pack_rows.to_le_bytes())
                .update(&(len as u64).to_le_bytes())
                .update(&t.panel_commitments_digest);
            // Bind the full signed column independently of the host byte order.
            for x in &t.folded_z {
                h.update(&x.to_le_bytes());
            }
            for cm in core::iter::once(&folded).chain(&images) {
                for x in cm {
                    h.update(&x.to_le_bytes());
                }
            }
            planes.push(images);
        }
        let digest = *h.finalize().as_bytes();
        let signs = signs(&digest, states.len());
        let mut z = vec![0; width];
        let mut image = vec![0i64; IMAGE];
        for ((t, images), weights) in states.iter().zip(planes).zip(&signs) {
            let [a, b, c, d] = weights.map(i32::from);
            for (v, &coord) in z.iter_mut().zip(&t.folded_z) {
                *v += a * digit(coord, 0)
                    + b * digit(coord, 1)
                    + c * digit(coord, 2)
                    + d * digit(coord, 3);
            }
            for (plane, &weight) in weights.iter().enumerate() {
                for (v, &x) in image.iter_mut().zip(&images[plane]) {
                    *v += i64::from(weight) * i64::from(x);
                }
            }
        }
        let image = image
            .into_iter()
            .enumerate()
            .map(|(i, v)| v.rem_euclid(i64::from(PRIMES[i / N % 2])) as u32)
            .collect();
        let bridge = Bridge::from_image(key, &z, image)?;
        Ok(Self {
            digest,
            z,
            bridge,
            signs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::dot;
    use super::*;
    use spliff_core::b4::transform;
    fn state(key: &BlockKey, z: Vec<i32>, i: u16) -> FoldedTableState {
        let freq: Vec<_> = z.chunks(N).map(|c| spectrum(c.iter().copied())).collect();
        let cm = (0..R)
            .map(|r| {
                let mut cm = dot(&key.native, &freq, r);
                transform(&mut cm, false);
                cm
            })
            .collect();
        FoldedTableState {
            table_idx: i,
            active_rows: 12800000,
            num_panels: 100000,
            pack_rows: 1,
            folded_z: z,
            folded_b4_cm: cm,
            panel_commitments_digest: [i as u8; 32],
            link_eval_claims: vec![],
            telemetry: Default::default(),
        }
    }

    #[test]
    fn signed_mixed_width_shared_key() {
        let key = BlockKey::new(2);
        let mut states: Vec<_> = (0..19)
            .map(|i| {
                let mut z = vec![i32::MAX; 257 + i as usize];
                z[..7].copy_from_slice(&[i32::MIN, -256, -1, 0, 255, 256, 65535]);
                state(&key, z, i)
            })
            .collect();
        let f = PlaneFold::checked(&key, &[7; 32], &states).unwrap();
        assert_eq!(f.signs.iter().flatten().filter(|&&k| k != 0).count(), 76);
        assert!(f.z.iter().all(|x| x.abs() <= 76 * 255));
        let expected = Bridge::checked_split(&key, &state(&key, f.z, 0)).unwrap();
        assert_eq!(f.bridge.image, expected.image);
        assert_eq!(f.bridge.quotient, expected.quotient);
        states[17].folded_b4_cm[3].p2[0] ^= 1;
        assert!(matches!(
            PlaneFold::checked(&key, &[7; 32], &states),
            Err(BridgeError::Residue { .. })
        ));
    }

    #[test]
    fn full_width_short_input_still_needs_wide_quotient() {
        let key = BlockKey::new(256);
        let t = state(&key, vec![255; 65536], 0);
        let f = PlaneFold::checked(&key, &[9; 32], &[t]).unwrap();
        // A single all-255 plane alone approaches the signed 24-bit cap.
        assert_eq!(f.z.len(), 65536);
        assert!(f.bridge.quotient.iter().all(|x| x.unsigned_abs() < 1 << 27));
        let wide = state(&key, vec![2040; 65536], 0);
        assert!(matches!(
            Bridge::checked(&key, &wide),
            Err(BridgeError::Quotient { .. })
        ));
        assert!(Bridge::checked_split(&key, &wide).is_ok());
    }
}
