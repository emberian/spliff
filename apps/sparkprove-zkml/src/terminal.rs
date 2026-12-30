//! The 61-bit roots remain part of the same linear equation. Bind each
//! image before its challenge, but defer opening its coordinates until
//! the last fold. Only the public model root is already known verbatim.
use crate::{field::*, ntt::C, outer::Carry, transcript::*};

const Q: u64 = (1 << 36) - 303;
const IMAGE: usize = 6 * 64;
const FINAL_IMAGE: usize = 7 * 64;
const BLIND: usize = 23 * 64;
const MAX_CAP: usize = 256 * 1024;
#[cfg(not(target_arch = "wasm32"))]
extern "C" {
    fn spark_plane_lift() -> bool;
    fn spark_bind(
        index: usize,
        digits: *const i8,
        len: usize,
        rank: usize,
        image: *mut u64,
        constant_time_zk: bool,
        amx: bool,
    ) -> bool;
    fn spark_open(
        prove: bool,
        constant_time_zk: bool,
        seed: *const u8,
        data: *const i8,
        images: *const u64,
        weights: *const F,
        target: *const F,
        count: usize,
        len: usize,
        folded: usize,
        bytes: *mut u8,
        size: usize,
    ) -> usize;
}

#[derive(Default)]
pub struct Deferred {
    digits: Vec<i8>,
    images: Vec<u64>,
    weights: Vec<F>,
    known: F,
}
fn put<const N: usize>(out: &mut Vec<i8>, mut x: i64) {
    for _ in 0..N {
        let v = (x + 42).rem_euclid(85) - 42;
        out.push(v as i8);
        x = (x - v) / 85;
    }
    assert_eq!(x, 0);
}
pub(crate) fn plane_lift() -> bool {
    #[cfg(target_arch = "wasm32")]
    return true;
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        spark_plane_lift()
    }
}

// Each group of 64 consecutive weights contributes one ring per
// digit plane. The shared native backend also supports the older order.
fn planes<const N: usize>(out: &mut Vec<i8>, values: impl Iterator<Item = i64>) {
    #[cfg(not(target_arch = "wasm32"))]
    let start = out.len();
    for v in values {
        put::<N>(out, v);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if plane_lift() {
        assert_eq!((out.len() - start) % (64 * N), 0);
        for group in out[start..].chunks_exact_mut(64 * N) {
            let mut rings = [[0; 64]; N];
            for (i, digits) in group.chunks_exact(N).enumerate() {
                for k in 0..N {
                    rings[k][i] = digits[k];
                }
            }
            group.copy_from_slice(rings.as_flattened());
        }
    }
}
fn bind_ranked(tr: &mut Tape, rank: usize, _append: impl FnOnce(&mut Vec<i8>)) -> Check<()> {
    let mut image = vec![0u64; rank * 64];
    assert_eq!(tr.deferred.images.len() % IMAGE, 0);
    #[cfg(not(target_arch = "wasm32"))]
    if tr.is_proving() {
        let index = tr.deferred.images.len() / IMAGE;
        let data = &mut tr.deferred.digits;
        let start = data.len();
        _append(data);
        let mut rng = Coins::secret();
        for _ in 0..BLIND {
            let mut x = rng.word();
            // Exactly one excess value in the 64-bit sampling range.
            const { assert!(u64::MAX.is_multiple_of(85)) };
            while x == u64::MAX {
                x = rng.word();
            }
            data.push((x % 85) as i8 - 42);
        }
        let raw = &data[start..];
        assert!(raw.len().is_multiple_of(64));
        let amx = std::env::var_os("SPARK_R36_AMX").is_none_or(|v| v != "0");
        if !unsafe {
            spark_bind(
                index,
                raw.as_ptr(),
                raw.len(),
                rank,
                image.as_mut_ptr(),
                tr.options.constant_time_zk,
                amx,
            )
        } {
            return Err("commitment failed");
        }
    }
    tr.fixed(&mut image, 36)?;
    if image.iter().any(|&x| x >= Q) {
        return Err("noncanonical commitment");
    }
    tr.deferred.images.extend(image);
    Ok(())
}
pub fn root(tr: &mut Tape, image: &[u64]) -> Check<()> {
    assert_eq!(image.len(), C);
    bind_ranked(tr, IMAGE / 64, |out| {
        out.reserve(C * 10 + BLIND);
        planes::<10>(out, image.iter().map(|&x| x as i64));
    })
}
impl Deferred {
    // If V_prover = V_verifier + <w,I>, the next bridge multiplies
    // that difference by a and adds the fresh root projections.
    pub fn extend(&mut self, a: F, fresh: &[(Vec<F>, F)]) {
        for x in &mut self.weights {
            *x = *x * a;
        }
        self.known = self.known * a;
        for (w, v) in fresh {
            self.weights.extend_from_slice(w);
            self.known += *v;
        }
    }
}
pub fn open(tr: &mut Tape, carry: Carry) -> Check<()> {
    let n = carry.len;
    let folded = carry.folded_len();
    let prefix = n - 2 * folded;
    let digits = 3 * prefix + 5 * folded;
    bind_ranked(tr, FINAL_IMAGE / 64, |out| {
        out.reserve(digits + BLIND);
        let (roots, z) = carry.raw.split_at(prefix);
        planes::<3>(out, roots.iter().copied());
        planes::<5>(out, z.chunks_exact(2).map(|x| x[0] + (x[1] << 16)));
    })?;
    let form = carry.equations(tr, n);
    #[cfg(test)]
    if tr.is_proving() && !tr.inject {
        form.check(&carry.raw);
    }
    tr.profile("bridge");
    let seed = tr.seed("R36 split fold and opening v4");
    let mut state = std::mem::take(&mut tr.deferred);
    assert_eq!((state.images.len() - FINAL_IMAGE) % IMAGE, 0);
    let count = (state.images.len() - FINAL_IMAGE) / IMAGE;
    #[cfg(not(target_arch = "wasm32"))]
    if std::env::var_os("CONE_PROFILE").is_some() {
        eprintln!("bridge_roots={count} final_digits={n} folded_coeffs={folded}");
    }
    assert_eq!(state.weights.len(), count * C);
    assert_eq!(
        form.t.len(),
        if cfg!(target_arch = "wasm32") {
            n - folded
        } else {
            n
        }
    );
    if tr.is_proving() {
        assert_eq!(
            state.digits.len(),
            count * (10 * C + BLIND) + digits + BLIND
        );
    }
    for x in &mut state.weights {
        *x = -*x;
    }
    // The two weights for z are (w, 65536*w). Its five base-85
    // digits use the first weight and reconstruct exactly the same term.
    #[cfg(target_arch = "wasm32")]
    state.weights.extend_from_slice(&form.t);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (roots, z) = form.t.split_at(prefix);
        state.weights.extend_from_slice(roots);
        state.weights.extend(z.chunks_exact(2).map(|x| {
            debug_assert_eq!(x[1], x[0].scale(crate::outer::RADIX));
            x[0]
        }));
    }
    let target = form.v - state.known;
    let start = tr.offset();
    if tr.is_proving() {
        tr.bytes.resize(start + MAX_CAP, 0);
    }
    let tail = &mut tr.bytes[start..];
    #[cfg(target_arch = "wasm32")]
    let used = crate::cap::verify(
        &seed,
        &state.images,
        &state.weights,
        target,
        count,
        n,
        folded,
        tail,
    )?;
    #[cfg(not(target_arch = "wasm32"))]
    let used = unsafe {
        spark_open(
            tr.proving,
            tr.options.constant_time_zk,
            seed.as_ptr(),
            state.digits.as_ptr(),
            state.images.as_ptr(),
            state.weights.as_ptr(),
            &target,
            count,
            n,
            folded,
            tail.as_mut_ptr(),
            tail.len(),
        )
    };
    if used == 0 || used > tail.len() {
        return Err("R36 opening");
    }
    tr.finish_at(start + used)
}

#[test]
fn balanced_planes() {
    for v in [-32768, -1, 0, 1, 32767] {
        let mut x = vec![];
        put::<3>(&mut x, v);
        assert!(x.iter().all(|i| i.abs() <= 42));
        assert_eq!(x.iter().rev().fold(0, |a, &d| a * 85 + d as i64), v);
    }
}

#[test]
fn compact_folded_planes() {
    for lo in [-32768i64, -1, 0, 32767] {
        for hi in [-32768i64, -1, 0, 32767] {
            let v = lo + (hi << 16);
            let mut x = vec![];
            put::<5>(&mut x, v);
            assert!(x.iter().all(|i| i.abs() <= 42));
            assert_eq!(x.iter().rev().fold(0, |a, &d| a * 85 + d as i64), v);
        }
    }
}

#[test]
fn r36_integer_and_accelerate_agree() {
    let mut rng = Coins::new(&[87; 32]);
    let mut data: Vec<_> = (0..64 * 73).map(|_| (rng.word() % 85) as i8 - 42).collect();
    data[..64].fill(42);
    data[64..128].fill(-42);
    data[128..256].fill(0);
    let bind = |data: &[i8], ct, amx| {
        let mut image = [0; IMAGE];
        unsafe {
            spark_bind(
                5,
                data.as_ptr(),
                data.len(),
                IMAGE / 64,
                image.as_mut_ptr(),
                ct,
                amx,
            )
        }
        .then_some(image)
    };
    let reference = bind(&data, true, false).unwrap();
    for ct in [true, false] {
        assert_eq!(reference, bind(&data, ct, true).unwrap());
        assert_eq!(reference, bind(&data, ct, false).unwrap());
    }
    data[128] = 43;
    assert!(bind(&data, false, true).is_none());
}

// Two different digit vectors must not share a root. A key that repeats
// every 2,048 rings would map these two to the same image.
#[test]
fn long_roots_bind_ring_order() {
    let mut rng = Coins::new(&[88; 32]);
    let rings = 2048 * 3 + 100;
    let a: Vec<_> = (0..64 * rings)
        .map(|_| (rng.word() % 85) as i8 - 42)
        .collect();
    let mut b = a.clone();
    b.swap(64 * 5 + 7, 64 * (5 + 2048) + 7);
    assert_ne!(a, b);
    for amx in [false, true] {
        let bind = |data: &[i8]| {
            let mut image = [0; FINAL_IMAGE];
            assert!(unsafe {
                spark_bind(
                    9,
                    data.as_ptr(),
                    data.len(),
                    FINAL_IMAGE / 64,
                    image.as_mut_ptr(),
                    true,
                    amx,
                )
            });
            image
        };
        assert!(bind(&a) != bind(&b));
    }
}
