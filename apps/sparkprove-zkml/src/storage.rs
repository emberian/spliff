//! Offline prover state. Store INT4 nibbles and the already committed
//! randomizers and root preimage. Nothing here is read by verify.
use crate::{gaussian, moe_transformer::*, ntt::*, protocol::*, save, Result};
use std::{
    fs,
    io::Write,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
};
fn decode(m: &mut Model, packed: &[u8]) -> Result<()> {
    let mut r = packed.iter();
    for mat in &mut m.mats {
        mat.w = Vec::with_capacity(mat.width * mat.rows);
        for _ in 0..mat.width * mat.rows / 2 {
            let &x = r.next().ok_or("short weight file")?;
            mat.w.extend([(x << 4) as i8 >> 4, x as i8 >> 4]);
        }
        mat.fp = mat.w.iter().map(|&x| x as f32).collect();
    }
    if r.next().is_some() {
        return Err("trailing weights".into());
    }
    Ok(())
}
fn encode(m: &Model) -> Vec<u8> {
    m.mats
        .iter()
        .flat_map(|a| {
            a.w.chunks_exact(2)
                .map(|p| (p[0] as u8 & 15) | ((p[1] as u8) << 4))
        })
        .collect()
}
fn private(m: &Model, off: &Offline) -> Vec<u8> {
    let mut v = encode(m);
    for &x in off.cols.iter().flatten().chain(off.root.data.iter()) {
        v.extend(i16::try_from(x).unwrap().to_le_bytes());
    }
    v
}
fn recover(digest: &[u8], blob: &[u8]) -> Result<(Model, Offline)> {
    let (mut m, mut root) = public_model(digest)?;
    let n = m.mats.iter().map(|w| w.rows * w.width / 2).sum::<usize>();
    if blob.len() != n + 2 * (m.k * BLIND + pad(m.k * 4 * C) + BLIND) {
        return Err("prover state length".into());
    }
    decode(&mut m, &blob[..n])?;
    let mut r = blob[n..]
        .chunks_exact(2)
        .map(|s| i16::from_le_bytes([s[0], s[1]]) as i64);
    let bits = crate::metal::weights(&m);
    let mut cols = vec![vec![]; m.k];
    for x in &mut cols {
        x.extend(r.by_ref().take(BLIND));
    }
    root.data = std::sync::Arc::new(r.collect());
    Ok((m, Offline { bits, cols, root }))
}
pub fn setup(shape: &str, weights: &str, dir: &Path, constant_time_zk: bool) -> Result<()> {
    let sh = Shape::parse(shape).ok_or("expected small, matched or seven valid dimensions")?;
    let mut m = Model::new(sh, (weights == "random").then(gaussian::entropy));
    if weights != "random" {
        decode(&mut m, &fs::read(weights)?)?;
    }
    let off = Offline::new(&m, constant_time_zk);
    fs::DirBuilder::new().mode(0o700).create(dir)?;
    let mut f = fs::OpenOptions::new()
        .mode(0o600)
        .create_new(true)
        .write(true)
        .open(dir.join("private"))?;
    f.write_all(&private(&m, &off))?;
    drop(f);
    let n = save(&dir.join("model"), &off.bytes(&m))?;
    println!("model_bytes={n}");
    Ok(())
}
pub fn online(
    dir: &Path,
    prompt: &str,
    steps: usize,
    dest: &Path,
    options: crate::transcript::ProverOptions,
) -> Result<()> {
    let (m, off) = recover(
        &fs::read(dir.join("model"))?,
        &fs::read(dir.join("private"))?,
    )?;
    let p = prompt
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if p.is_empty()
        || p.len() > 128
        || !(1..=16).contains(&steps)
        || p.len() + steps > 129
        || p.iter().any(|&i| i >= m.sh.vocab)
    {
        return Err("invalid prompt or decode length".into());
    }
    fs::create_dir(dest)?;
    let (o, proof) = prove(&m, &off, &p, steps, options)?;
    let size = save(&dest.join("proof.bin"), &proof)?;
    save(&dest.join("request"), &request(&p, &o))?;
    println!("output={o:?} disk_bytes={size}");
    Ok(())
}
#[test]
fn state() {
    let m = Model::new(Shape::SMALL, Some([32; 32]));
    let off = Offline::new(&m, false);
    let mut blob = private(&m, &off);
    let s = off.bytes(&m);
    let (m2, off2) = recover(&s, &blob).unwrap();
    assert_eq!(blob, private(&m2, &off2));
    assert_eq!(off.cols, off2.cols);
    blob.pop();
    assert!(recover(&s, &blob).is_err());
}
