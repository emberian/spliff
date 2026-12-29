//! Split-and-fold opening. A root binds the balanced digits of an ordered
//! array of column commitments. After reducing a public linear form by
//! sumcheck, a second root binds the column MLEs (one extension value per
//! ring coordinate). A sparse ring challenge then folds both equations.
//! The next hop proves all three maps, including the two root preimages.
use crate::{
    field::*,
    ntt::*,
    sumcheck::{self as sc, Pair},
    transcript::*,
};
use rayon::prelude::*;

pub const RADIX: u64 = 65536;
pub fn digits(v: &mut Vec<i64>, mut x: i64, n: usize) {
    for _ in 0..n {
        let d = x as i16 as i64;
        v.push(d);
        x = (x - d) >> 16;
    }
    assert_eq!(x, 0);
}
pub fn encode_f(v: &mut Vec<i64>, x: F) {
    for a in x.0 {
        digits(v, a as i64, 4)
    }
}
fn weight(a: &mut [F], mut w: F) {
    for x in a {
        *x += w;
        w = w.scale(RADIX);
    }
}
pub fn add_f(a: &mut [F], i: usize, w: F) {
    let mut k = w;
    for j in 0..3 {
        weight(&mut a[i + 4 * j..i + 4 * j + 4], k);
        k = F([mul(k.0[2], 5), k.0[0], k.0[1]]);
    }
}
pub fn encode_mask(v: &mut Vec<i64>, m: &[Pair]) {
    for &p in m {
        for x in p {
            encode_f(v, x)
        }
    }
}
pub fn add_mask(t: &mut [F], r: &[F], w: F) {
    for (i, &x) in r.iter().enumerate() {
        for (j, c) in sc::basis(x).into_iter().enumerate() {
            add_f(t, 24 * i + 12 * j, w * c);
        }
    }
}
#[derive(Clone)]
pub struct Root {
    pub image: Image,
    pub data: std::sync::Arc<Vec<i64>>,
    n: usize,
    label: &'static str,
}
impl Root {
    pub fn seal(label: &'static str, mut data: Vec<i64>, sparse: bool) -> Self {
        data.resize(data.len().next_multiple_of(4 * D), 0);
        hide(&mut data);
        let n = data.len();
        let image = RootKey::new(label, n).commit(&data, sparse);
        Self {
            image,
            data: std::sync::Arc::new(data),
            n,
            label,
        }
    }
    pub fn public(label: &'static str, len: usize, image: Image) -> Self {
        Self {
            image,
            data: Default::default(),
            n: len.next_multiple_of(4 * D) + BLIND,
            label,
        }
    }
    pub fn send(tr: &mut Tape, label: &'static str, len: usize, data: Vec<i64>) -> Check<Self> {
        let x = if tr.is_proving() {
            assert_eq!(data.len(), len);
            Self::seal(label, data, !tr.options.constant_time_zk)
        } else {
            Self::public(label, len, vec![0; C])
        };
        crate::terminal::root(tr, &x.image)?;
        Ok(x)
    }
}
fn commit_cols(key: &Key, cols: &[Vec<i64>], sparse: bool) -> Vec<i64> {
    if cols.is_empty() {
        return vec![];
    }
    let a: Vec<_> = cols
        .par_iter()
        .map(|c| key.commit_digits(c, sparse))
        .collect();
    cm_digits(&a)
}
pub fn cm_digits(a: &[Image]) -> Vec<i64> {
    let mut v = Vec::with_capacity(a.len() * 4 * C + 4 * D + BLIND);
    for x in a {
        for &u in x {
            digits(&mut v, u as i64, 4);
        }
    }
    v
}
pub struct GramBin1Extra {
    pub linear: F,
    pub ga: Vec<F>,
    pub gb: Vec<F>,
    pub lin: Vec<F>,
    pub jc: Vec<F>,
    pub jy: Vec<F>,
}
pub struct Form {
    pub t: Vec<F>,
    pub v: F,
    pub point: Option<crate::contract::Point>,
    pub sparse: Vec<(usize, F)>,
    pub gram_bin1: Option<GramBin1Extra>,
}
impl Form {
    pub fn empty(n: usize) -> Self {
        Self {
            t: vec![ZERO; n],
            v: ZERO,
            point: None,
            sparse: Vec::new(),
            gram_bin1: None,
        }
    }
    #[cfg(test)]
    pub fn check(&self, w: &[i64]) {
        assert_eq!(self.t.len(), w.len());
        assert_eq!(
            self.t
                .iter()
                .zip(w)
                .fold(ZERO, |s, (&f, &x)| s + f.times(x)),
            self.v
        );
    }
}
pub struct Carry {
    h: usize,
    cols: usize,
    key: Key,
    roots: Vec<Root>,
    offsets: Vec<usize>,
    cm: Vec<usize>,
    eval: usize,
    aux: usize,
    mask: usize,
    bridge: F,
    target: F,
    coeff: F,
    r: Vec<F>,
    extra: Form,
    challenges: Vec<Challenge>,
    pub raw: Vec<i64>,
    pub len: usize,
}
// Linear masks share the last root already sent before this sumcheck.
pub struct LinearMask {
    off: usize,
    masks: Vec<Pair>,
    delta: F,
}
impl LinearMask {
    pub fn append(tr: &Tape, n: usize, off: usize, data: &mut Vec<i64>) -> Self {
        if !tr.is_proving() {
            return Self {
                off,
                masks: vec![],
                delta: ZERO,
            };
        }
        assert_eq!(data.len(), off);
        let mut rng = Coins::secret();
        let masks = sc::rand_mask(&mut rng, log(n));
        let delta = rng.f();
        encode_mask(data, &masks);
        encode_f(data, delta);
        Self { off, masks, delta }
    }
    pub fn len(&self, n: usize) -> usize {
        self.off + 24 * log(n) + 12
    }
}
pub struct Batch {
    pub packed: Option<crate::contract::Packed>,
    pub mask: LinearMask,
    pub key: Key,
    pub cols: Vec<Vec<i64>>,
    pub roots: Vec<(usize, Root)>,

    pub extra: Form,
}
fn evaluate(w: &[i64], e: &[F], sparse: bool) -> Vec<F> {
    let mut a = vec![[0i128; 3]; D];
    let mut pending = 0usize;
    let flush = |a: &mut [[i128; 3]]| {
        for acc in a.iter_mut() {
            for c in acc.iter_mut() {
                *c = i128::from(signed((*c % i128::from(P)) as i64));
            }
        }
    };
    for (s, &f) in w.chunks_exact(D).zip(e) {
        if sparse && s.iter().all(|&x| x == 0) {
            continue;
        }
        let [f0, f1, f2] = f.0.map(i128::from);
        for j in 0..D {
            let x = i128::from(s[j]);
            a[j][0] += f0 * x;
            a[j][1] += f1 * x;
            a[j][2] += f2 * x;
        }
        pending += 1;
        if pending == 8192 {
            flush(&mut a);
            pending = 0;
        }
    }
    a.into_iter()
        .map(|v| F(v.map(|x| signed((x % i128::from(P)) as i64))))
        .collect()
}
impl Batch {
    pub fn reduce(mut self, tr: &mut Tape, form: Form) -> Check<Carry> {
        let h = self.key.n - BLIND;
        let k = self.roots.iter().map(|(k, _)| k).sum::<usize>();
        let n = k * h;
        assert!(h.is_power_of_two() && n == k * h);
        let mut roots = Vec::new();
        let mut offsets = Vec::new();
        let mut size = 0;
        let mut cm = Vec::new();
        for (count, root) in self.roots {
            offsets.push(size);
            cm.extend((0..count).map(|i| size + 4 * i * C));
            size += root.n;
            roots.push(root);
        }
        assert_eq!(cm.len(), k);
        let aux = *offsets.last().unwrap();
        let LinearMask { off, masks, delta } = self.mask;
        let mask = aux + off;
        let sparse = !tr.options.constant_time_zk;
        let correction = if tr.is_proving() {
            self.extra
                .t
                .par_iter()
                .zip(roots.last().unwrap().data.par_iter())
                .with_min_len(4096)
                .map(|(&u, &x)| {
                    if sparse {
                        u.times(x)
                    } else {
                        u.scale(signed(x))
                    }
                })
                .reduce(|| ZERO, |a, b| a + b)
        } else {
            ZERO
        };
        let total = form.v + self.extra.v;
        let claim = tr.send(total - correction + delta.scale(1 << log(n)))?;
        let bridge = total - claim;
        let (end, coeff) = if let Some(p) = form.point {
            let e = sc::read(tr, claim, n)?;
            if e.r != p.r {
                return Err("linear evaluation point");
            }
            (e, p.total)
        } else if let Some(p) = &mut self.packed {
            assert!(tr.is_proving());
            p.linear(tr, claim, h, &masks, delta)?
        } else {
            assert_eq!(form.t.len(), n);
            sc::linear(tr, claim, &self.cols, form.t, h, &masks, delta)?
        };
        let mut ev = vec![];
        if tr.is_proving() {
            ev.reserve_exact(k * D * 12 + BLIND);
            let er = eq(&end.r[8..log(h)]);
            let v: Vec<_> = if let Some(p) = &self.packed {
                p.bits
                    .par_chunks_exact(h / 32)
                    .enumerate()
                    .map(|(i, col)| {
                        let mut v = vec![ZERO; D];
                        for (j, (ring, &w)) in col.chunks_exact(D / 32).zip(&er).enumerate() {
                            if let Some(live) = &p.live {
                                let mask = live[i * (h / D) + j];
                                if mask == 0 {
                                    continue;
                                }
                                for (k, (dst, &word)) in v.chunks_mut(32).zip(ring).enumerate() {
                                    if mask & (1 << k) != 0 {
                                        for (l, x) in dst.iter_mut().enumerate() {
                                            *x += w.bit(word, l);
                                        }
                                    }
                                }
                                continue;
                            }
                            if ring.iter().all(|&x| x == 0) {
                                continue;
                            }
                            for (dst, &word) in v.chunks_mut(32).zip(ring) {
                                let mut u = word;
                                while u != 0 {
                                    dst[u.trailing_zeros() as usize] += w;
                                    u &= u - 1;
                                }
                            }
                        }
                        v
                    })
                    .collect()
            } else {
                self.cols
                    .par_iter()
                    .map(|c| evaluate(&c[..h], &er, sparse))
                    .collect()
            };
            for u in v {
                for x in u {
                    encode_f(&mut ev, x)
                }
            }
        }
        let root = Root::send(tr, "column evaluations", k * D * 12, ev)?;
        let eval = size;
        offsets.push(size);
        size += root.n;
        roots.push(root);
        let mut rng = tr.coins("sparse ring fold");
        let challenges = Challenge::batch(&mut rng, k);
        let len = size + 2 * self.key.n;
        let mut raw = Vec::new();
        if tr.is_proving() {
            raw.reserve(len);
            for x in &mut roots {
                raw.extend_from_slice(&std::mem::take(&mut x.data));
            }
            let mut folded = fold(&self.cols, &challenges, sparse);
            if let Some(p) = self.packed {
                let mut head = crate::metal::fold_bits(&p.bits, h, &challenges, p.live.as_deref());
                head.append(&mut folded);
                folded = head;
            }
            for z in folded {
                digits(&mut raw, z, 2);
            }
            assert_eq!(raw.len(), len);
        }
        Ok(Carry {
            h,
            cols: k,
            key: self.key,
            roots,
            offsets,
            cm,
            eval,
            aux,
            mask,
            bridge,
            target: end.value,
            coeff,
            r: end.r,
            extra: self.extra,
            challenges,
            raw,
            len,
        })
    }
}
impl Carry {
    // Only call after committing raw, especially the folded coefficients z.
    pub fn equations(&self, tr: &mut Tape, n: usize) -> Form {
        let mut rng = tr.coins("committed fold equations");
        let mut f = Form::empty(n);
        let mut fresh = vec![];
        for (root, &off) in self.roots.iter().zip(&self.offsets) {
            let before = f.v;
            let w: Vec<_> = (0..C).map(|_| rng.f()).collect();
            for (u, &a) in w.iter().zip(&root.image) {
                f.v += u.scale(a);
            }
            if tr.is_proving() {
                RootKey::new(root.label, root.n).adjoint(&w, &mut f.t[off..off + root.n], true);
            } else {
                RootKey::verifier(root.label, root.n).adjoint(
                    &w,
                    &mut f.t[off..off + root.n],
                    true,
                );
            }
            if root.label != "weights" {
                fresh.push((w, f.v - before));
            }
        }
        let a = rng.f();
        tr.deferred.extend(a, &fresh);
        f.v += a * self.bridge;
        for (t, &u) in f.t[self.aux..].iter_mut().zip(&self.extra.t) {
            *t += a * u;
        }
        let b = rng.f();
        f.v += b * self.target;
        add_mask(&mut f.t[self.mask..], &self.r, b);
        add_f(
            &mut f.t,
            self.mask + 24 * self.r.len(),
            b - a.scale(1 << self.r.len()),
        );
        let w: Vec<_> = (0..C).map(|_| rng.f()).collect();
        let y: Vec<_> = (0..D).map(|_| rng.f()).collect();
        let eh = eq(&self.r[..8]);
        let er = eq(&self.r[8..log(self.h)]);
        let ec = eq(&self.r[log(self.h)..]);
        // Each root owns a contiguous run of images, followed by its
        // padding and blind. Keep those gaps out of the parallel slices.
        let mut cursor = 0;
        for (root, &off) in self.roots.iter().zip(&self.offsets) {
            let count = self.cm[cursor..].partition_point(|&at| at < off + root.n);
            let row = &self.challenges[cursor..cursor + count];
            f.t[off..off + count * 4 * C]
                .par_chunks_mut(4 * C)
                .zip(row)
                .for_each(|(dst, c)| {
                    #[cfg(target_arch = "wasm32")]
                    let freq = c.frequency();
                    #[cfg(not(target_arch = "wasm32"))]
                    let freq = &c.freq;
                    for (j, (&wj, dst)) in w.iter().zip(dst.chunks_exact_mut(4)).enumerate() {
                        weight(dst, -wj.scale(freq[j % D]));
                    }
                });
            cursor += count;
        }
        assert_eq!(cursor, self.cols);
        f.t[self.eval..self.eval + self.cols * 12 * D]
            .par_chunks_mut(12 * D)
            .zip(&self.challenges)
            .zip(&ec)
            .for_each(|((dst, c), &ec_i)| {
                let cy = c.apply_f(&y, true);
                let scale = b * self.coeff * ec_i;
                for j in 0..D {
                    add_f(dst, 12 * j, scale * eh[j] - cy[j]);
                }
            });
        let z = self.len - 2 * self.key.n;
        let adj = self.key.adjoint(&w);
        f.t[z..z + 2 * self.key.n]
            .par_chunks_mut(2 * D)
            .zip(adj.par_chunks(D))
            .enumerate()
            .for_each(|(j, (dst, src))| {
                for (i, (&v, t)) in src.iter().zip(dst.chunks_exact_mut(2)).enumerate() {
                    let x = if j < er.len() { v + er[j] * y[i] } else { v };
                    weight(t, x);
                }
            });
        f
    }
    // Evaluate the adjoint at the next linear sumcheck point. Groups
    // of four balanced digits occupy one coordinate. Each commitment
    // ring and each third of a cubic evaluation then has a common high
    // weight. Precontract all 256 possible negacyclic rotations once.
    fn contracted(&self, tr: &mut Tape, n: usize, h: usize) -> Check<Form> {
        let mut rng = tr.coins("committed fold equations");
        let mut p = crate::contract::Point::read(tr, n, h, D)?;
        let mut f = Form::empty(0);
        let r = &p.r;
        let mut fresh = vec![];
        for (root, &off) in self.roots.iter().zip(&self.offsets) {
            let before = f.v;
            let w: Vec<_> = (0..C).map(|_| rng.f()).collect();
            for (&u, &v) in w.iter().zip(&root.image) {
                f.v += u.scale(v);
            }
            p.total += RootKey::verifier(root.label, root.n).at(&w, r, off, root.n);
            if root.label != "weights" {
                fresh.push((w, f.v - before));
            }
        }
        let a = rng.f();
        tr.deferred.extend(a, &fresh);
        f.v += a * self.bridge;
        let mut start = self.aux;
        let mut tail = self.extra.t.as_slice();
        while !tail.is_empty() {
            let pos = start % h;
            let len = tail.len().min(h - pos);
            p.total += a * p.cols[start / h] * sc::dot(&tail[..len], &p.rows[pos..pos + len]);
            tail = &tail[len..];
            start += len;
        }
        for &(idx, val) in &self.extra.sparse {
            p.total += a * val * p.at(self.aux + idx);
        }
        if let Some(gb) = &self.extra.gram_bin1 {
            debug_assert_eq!(self.aux % 2, 0);
            let rad2 = ONE - r[0] + r[0].scale(RADIX);
            let jy_eq = eq(&r[1..9]);
            let jy_dot = sc::dot(&gb.jy, &jy_eq);
            let base_pair = self.aux / 2;
            let mut gram_sum = ZERO;
            for i in 0..64 {
                for l in 0..64 {
                    let mut v = -gb.linear * gb.ga[i] * gb.gb[l];
                    if i == l {
                        v -= gb.linear * gb.lin[i];
                    }
                    let idx = self.aux + 2 * (64 * i + l);
                    gram_sum += v * (p.at(idx) + p.at(idx + 1).scale(RADIX));
                }
            }
            let hi_r = eq(&r[9..]);
            let bin1_start = base_pair / 256 + 16;
            let jc_dot = sc::dot(&gb.jc, &hi_r[bin1_start..bin1_start + gb.jc.len()]);
            p.total += a * (gram_sum - gb.linear * rad2 * jy_dot * jc_dot);
        }
        let b = rng.f();
        f.v += b * self.target;
        let mut mask = vec![ZERO; 24 * self.r.len() + 12];
        add_mask(&mut mask, &self.r, b);
        add_f(&mut mask, 24 * self.r.len(), b - a.scale(1 << self.r.len()));
        for (i, v) in mask.into_iter().enumerate() {
            p.total += v * p.at(self.mask + i);
        }
        let w: Vec<_> = (0..C).map(|_| rng.f()).collect();
        let y: Vec<_> = (0..D).map(|_| rng.f()).collect();
        let eh = eq(&self.r[..8]);
        let er = eq(&self.r[8..log(self.h)]);
        let ec = eq(&self.r[log(self.h)..]);
        let mut digit = [ZERO; 4];
        weight(&mut digit, ONE);
        let radix = sc::dot(&digit, &eq(&r[..2]));
        let lo = eq(&r[2..10]);
        let hi = eq(&r[10..]);
        let mut cm: Vec<_> = w
            .iter()
            .enumerate()
            .map(|(j, &x)| x * lo[j % D] * radix)
            .collect();
        // <cm, NTT(c)> = <NTT^T(cm), c>. One transpose per rank
        // makes every column a signed sum over only 48 coordinates.
        for row in cm.chunks_exact_mut(D) {
            transpose(row);
        }
        let mut ev = [ZERO; 3];
        let mut rot = [[ZERO; D]; 3];
        for j in 0..3 * D {
            let q = j / D;
            let i = j / 3;
            let mut elem = ZERO;
            elem.0[j % 3] = 1;
            let u = elem * lo[j % D] * radix;
            ev[q] += u * eh[i];
            rot[q][i] += u;
        }
        correlations(&mut rot, &y);
        p.total += self
            .challenges
            .par_iter()
            .enumerate()
            .map(|(i, c)| {
                let mut sum = ZERO;
                for (j, row) in cm.chunks_exact(D).enumerate() {
                    let mut v = ZERO;
                    for &(k, sign) in &c.terms {
                        v += row[k].times(sign);
                    }
                    sum -= hi[self.cm[i] / (4 * D) + j] * v;
                }
                let scale = b * self.coeff * ec[i];
                for q in 0..3 {
                    let mut v = scale * ev[q];
                    for &(k, s) in &c.terms {
                        v -= rot[q][k].times(s);
                    }
                    sum += hi[self.eval / (4 * D) + 3 * i + q] * v;
                }
                sum
            })
            .reduce(|| ZERO, |a, b| a + b);
        let z = self.len - 2 * self.key.n;
        let mut l = eq(&r[1..9]);
        let hi = eq(&r[9..]);
        let radix = ONE - r[0] + r[0].scale(RADIX);
        let ey = sc::dot(&l, &y) * radix;
        p.total += ey * sc::dot(&hi[z / (2 * D)..][..er.len()], &er);
        forward(&mut l);
        let weighted = self.key.contract(&hi[z / (2 * D)..][..self.key.n / D]);
        for j in 0..C {
            p.total += w[j] * weighted[j] * l[j % D] * radix;
        }
        f.point = Some(p);
        Ok(f)
    }
    pub fn split(&mut self, tr: &mut Tape, h: usize) -> Check<Vec<Vec<i64>>> {
        if !tr.is_proving() {
            return Ok(vec![]);
        }
        let cols = std::mem::take(&mut self.raw)
            .chunks(h)
            .map(|s| {
                let mut v = Vec::with_capacity(h + BLIND);
                v.extend_from_slice(s);
                v.resize(h, 0);
                hide(&mut v);
                v
            })
            .collect();
        Ok(cols)
    }
}
pub(crate) fn hop_shape(len: usize, hop: usize) -> (&'static str, &'static str, usize, usize) {
    let (key_label, root_label) = match hop {
        2 => ("digit hop 2", "digit commitments 2"),
        3 => ("digit hop 3", "digit commitments 3"),
        4 => ("digit hop 4", "digit commitments 4"),
        _ => unreachable!(),
    };
    // Minimize 2*(h+BLIND) folded digits plus k*(4*C+12*D) image digits.
    let h = (12..=20)
        .map(|i| 1usize << i)
        .min_by_key(|&h| 2 * h + len.div_ceil(h) * (4 * C + 12 * D))
        .unwrap();
    (key_label, root_label, h, len.div_ceil(h))
}
pub fn digit_hop(tr: &mut Tape, mut carry: Carry, hop: usize) -> Check<Carry> {
    let (key_label, root_label, h, k) = hop_shape(carry.len, hop);
    let cols = carry.split(tr, h)?;
    let key = if tr.is_proving() {
        Key::new(key_label, h + BLIND)
    } else {
        Key::verifier(key_label, h + BLIND)
    };
    let mut data = commit_cols(&key, &cols, !tr.options.constant_time_zk);
    let mask = LinearMask::append(tr, k * h, k * 4 * C, &mut data);
    let root = Root::send(tr, root_label, mask.len(k * h), data)?;
    let form = if tr.is_proving() {
        carry.equations(tr, h * k)
    } else {
        carry.contracted(tr, h * k, h)?
    };
    #[cfg(test)]
    if tr.is_proving() && !tr.inject {
        form.check(
            &cols
                .iter()
                .flat_map(|x| x[..h].iter().copied())
                .collect::<Vec<_>>(),
        );
    }
    Batch {
        key,
        cols,
        roots: vec![(k, root)],
        mask,
        packed: None,
        extra: Form::empty(0),
    }
    .reduce(tr, form)
}
