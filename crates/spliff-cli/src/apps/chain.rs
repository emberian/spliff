//! Hash chain of product receipts. Each step proves one extension. A
//! saved history holds every extension, and replaying it verifies all.
use super::*;
use spliff_apps::recursion::split::{Chain, ChainKey, Extension, Head};
use std::io::{BufRead, BufReader, Read};

const MAGIC: &[u8; 8] = b"SPLFCHN\x02";

fn write_header(out: &mut impl Write, count: u32) -> Result<()> {
    out.write_all(MAGIC)?;
    out.write_all(&count.to_le_bytes())?;
    Ok(())
}

fn write_extension(out: &mut impl Write, tag: u8, e: &Extension) -> Result<()> {
    out.write_all(&[tag])?;
    out.write_all(&e.link)?;
    out.write_all(&e.state)?;
    for proof in [&e.step_proof, &e.matrix_proof] {
        out.write_all(&u32::try_from(proof.len())?.to_le_bytes())?;
        out.write_all(proof)?;
    }
    Ok(())
}

fn read_bytes<const N: usize>(input: &mut impl Read) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn read_history(
    mut input: impl BufRead,
    expected: Option<u32>,
    mut visit: impl FnMut(u8, &Extension) -> Result<()>,
) -> Result<u32> {
    if &read_bytes::<8>(&mut input)? != MAGIC {
        return Err("invalid chain history".into());
    }
    let count = u32::from_le_bytes(read_bytes(&mut input)?);
    if count == 0 || expected.is_some_and(|n| n != count) {
        return Err("invalid chain length".into());
    }
    let mut e = Extension {
        step_proof: Vec::new(),
        matrix_proof: Vec::new(),
        link: [0; 32],
        state: [0; 32],
    };
    for _ in 0..count {
        let [tag] = read_bytes(&mut input)?;
        e.link = read_bytes(&mut input)?;
        e.state = read_bytes(&mut input)?;
        for proof in [&mut e.step_proof, &mut e.matrix_proof] {
            let n = u32::from_le_bytes(read_bytes(&mut input)?);
            proof.clear();
            // Grow only as bytes arrive, even for a corrupt length prefix.
            if n == 0 || input.by_ref().take(u64::from(n)).read_to_end(proof)? != n as usize {
                return Err("invalid chain proof length".into());
            }
        }
        visit(tag, &e)?;
    }
    if !input.fill_buf()?.is_empty() {
        return Err("trailing bytes in chain history".into());
    }
    Ok(count)
}

fn hex(d: &[u8; 32]) -> String {
    blake3::Hash::from(*d).to_hex().to_string()
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let mut steps = None;
    let mut expected_head = None;
    let mut expected_tags = None;
    let mut profile = TerminalProfile::CompactZk;
    let mut privacy = PrivacyMode::default();
    let mut device = "cpu".to_owned();
    let (mut tip, mut replay) = (None, None);
    let mut seen = std::collections::HashSet::new();
    while let Some(k) = args.next() {
        if !seen.insert(k.clone()) {
            return Err(format!("repeated option {k}").into());
        }
        let mut value = || option_value(&mut args, &k);
        match k.as_str() {
            "--steps" => steps = Some(value()?.parse::<u32>()?),
            "--engine" => device = value()?,
            "--profile" => profile = parse_profile(&value()?)?,
            "--privacy" => privacy = parse_privacy(&value()?)?,
            "--tip" => tip = Some(PathBuf::from(value()?)),
            "--expect-head" => expected_head = Some(blake3::Hash::from_hex(value()?)?),
            "--expect-tags" => {
                expected_tags = Some(
                    value()?
                        .split(',')
                        .map(str::parse::<u8>)
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                )
            }
            "--replay" => replay = Some(PathBuf::from(value()?)),
            _ => return Err(format!("unexpected chain option {k}").into()),
        }
    }
    check_chain_profile(profile)?;
    if steps == Some(0) {
        return Err("expected a positive number of steps".into());
    }
    if let Some(path) = replay {
        if seen.contains("--engine") || tip.is_some() || seen.contains("--privacy") {
            return Err(
                "--replay takes --profile, --steps, --expect-tags and --expect-head".into(),
            );
        }
        let input = BufReader::new(File::open(path)?);
        let mut head = Head::GENESIS;
        let mut key: Option<ChainKey> = None;
        let start = Instant::now();
        let count = read_history(input, steps, |tag, e| {
            if expected_tags
                .as_ref()
                .is_some_and(|tags| tags.get(head.depth() as usize) != Some(&tag))
            {
                return Err("unexpected child tag".into());
            }
            let key: &ChainKey = match &key {
                Some(k) => k,
                None => key.insert(ChainKey::new(profile)?),
            };
            head = key
                .verify_extension(&head, tag, e)
                .ok_or("chain history rejected")?;
            Ok(())
        })?;
        if expected_tags
            .as_ref()
            .is_some_and(|tags| tags.len() != count as usize)
            || expected_head.is_some_and(|h| h.as_bytes() != &head.step())
        {
            return Err("history does not match the expected head or tags".into());
        }
        println!(
            "Verified all {count} extensions from the genesis head in {:.3} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
        println!("  step chain {}", hex(&head.step()));
        println!("  matrix chain {}", hex(&head.matrix()));
        println!("  state {}", hex(&head.state()));
        return Ok(());
    }
    if expected_head.is_some() || expected_tags.is_some() {
        return Err("expected history parameters require --replay".into());
    }
    let steps = steps.unwrap_or(3);
    let mut tip_file = tip.map(Output::open).transpose()?;
    if let Some(tip) = &mut tip_file {
        write_header(&mut tip.file, steps)?;
    }
    let fleet = Fleet::open(&device)?;
    let engine = fleet.backend();
    let mut chain = Chain::new(profile)?;
    let key = ChainKey::new(profile)?;
    println!(
        "Product receipt chain · {steps} extensions · {} · {} · experimental",
        engine.name(),
        profile_name(profile)
    );
    for i in 0..steps {
        let child = recursion::leaf_with_privacy(engine, (i % 128) as u8, profile, privacy)?;
        let previous = *chain.head();
        let start = Instant::now();
        let e = chain.advance_with_privacy(engine, &child, privacy)?;
        let proved = start.elapsed();
        let start = Instant::now();
        if key.verify_extension(&previous, child.statement[0], &e) != Some(*chain.head()) {
            return Err(format!("extension {} rejected", i + 1).into());
        }
        println!(
            "  extension {} · proved in {:.3} ms · {} + {} proof bytes · verified in {:.3} ms",
            i + 1,
            proved.as_secs_f64() * 1e3,
            e.step_proof.len(),
            e.matrix_proof.len(),
            start.elapsed().as_secs_f64() * 1e3
        );
        if let Some(tip) = &mut tip_file {
            write_extension(&mut tip.file, child.statement[0], &e)?;
        }
    }
    println!("  step chain {}", hex(&chain.head().step()));
    println!("  state {}", hex(&chain.head().state()));
    println!("  Each extension was checked against the head before it.");
    println!("  A verifier of the history checks all {steps} of them.");
    if let Some(tip) = tip_file {
        tip.publish()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_frame_round_trips_and_rejects_changes() {
        let extensions: Vec<_> = (0..3u8)
            .map(|i| Extension {
                step_proof: vec![i; 5 + i as usize],
                matrix_proof: vec![!i; 2 * i as usize + 1],
                link: [i; 32],
                state: [i + 7; 32],
            })
            .collect();
        let tags = [1, 3, 5];
        let mut frame = vec![];
        write_header(&mut frame, 3).unwrap();
        for (&tag, e) in tags.iter().zip(&extensions) {
            write_extension(&mut frame, tag, e).unwrap();
        }
        let mut pairs = tags.iter().zip(&extensions);
        read_history(frame.as_slice(), Some(3), |tag, a| {
            let (&expected, b) = pairs.next().unwrap();
            assert_eq!(tag, expected);
            assert_eq!(
                (&a.step_proof, &a.matrix_proof, a.link, a.state),
                (&b.step_proof, &b.matrix_proof, b.link, b.state)
            );
            Ok(())
        })
        .unwrap();
        assert!(pairs.next().is_none());
        let invalid = |b: &[u8]| read_history(b, None, |_, _| Ok(())).is_err();
        assert!(invalid(&frame[..frame.len() - 1]));
        assert!(invalid(&[frame.as_slice(), &[0]].concat()));
        assert!(invalid(&[MAGIC.as_slice(), &[0; 4]].concat()));
        assert!(read_history(frame.as_slice(), Some(2), |_, _| Ok(())).is_err());
        let mut bad = frame.clone();
        bad[8] = 4;
        assert!(invalid(&bad));
        bad = frame;
        bad[7] = 1;
        assert!(invalid(&bad));
    }
}
