//! Hash chain of product receipts. Each step proves one extension. A
//! saved history holds every extension, and replaying it verifies all.
use super::*;
use spliff_apps::recursion::split::{Chain, ChainKey, Extension};

const MAGIC: &[u8; 8] = b"SPLFCHN\x01";

fn encode(tags: &[u8], extensions: &[Extension]) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend((extensions.len() as u32).to_le_bytes());
    for (tag, e) in tags.iter().zip(extensions) {
        out.push(*tag);
        out.extend(e.link);
        out.extend(e.state);
        for proof in [&e.step_proof, &e.matrix_proof] {
            out.extend((proof.len() as u32).to_le_bytes());
            out.extend(proof);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<(Vec<u8>, Vec<Extension>)> {
    let rest = bytes.strip_prefix(MAGIC)?;
    let (count, mut rest) = rest.split_first_chunk::<4>()?;
    let mut take = |n: usize| {
        let (head, tail) = rest.split_at_checked(n)?;
        rest = tail;
        Some(head)
    };
    let mut tags = vec![];
    let mut extensions = vec![];
    for _ in 0..u32::from_le_bytes(*count) {
        tags.push(take(1)?[0]);
        let link = take(32)?.try_into().ok()?;
        let state = take(32)?.try_into().ok()?;
        let mut proof = || {
            let n = u32::from_le_bytes(take(4)?.try_into().ok()?);
            Some(take(n as usize)?.to_vec())
        };
        extensions.push(Extension {
            step_proof: proof()?,
            matrix_proof: proof()?,
            link,
            state,
        });
    }
    rest.is_empty().then_some((tags, extensions))
}

fn hex(d: &[u8; 32]) -> String {
    blake3::Hash::from(*d).to_hex().to_string()
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let mut steps = None;
    let mut profile = TerminalProfile::CompactZk;
    let mut device = "cpu".to_owned();
    let (mut tip, mut replay) = (None, None);
    while let Some(k) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value after {k}"))
        };
        match k.as_str() {
            "--steps" => steps = Some(value()?.parse::<usize>()?),
            "--engine" => device = value()?,
            "--profile" => profile = parse_profile(&value()?)?,
            "--tip" => tip = Some(PathBuf::from(value()?)),
            "--replay" => replay = Some(PathBuf::from(value()?)),
            _ => return Err(format!("unexpected chain option {k}").into()),
        }
    }
    if steps == Some(0) {
        return Err("expected a positive number of steps".into());
    }
    if let Some(path) = replay {
        if device != "cpu" || tip.is_some() {
            return Err("use --replay with just the profile and, to pin the length, --steps".into());
        }
        let (tags, extensions) = decode(&std::fs::read(path)?).ok_or("invalid chain history")?;
        if steps.is_some_and(|n| n != extensions.len()) {
            return Err("the history has another length".into());
        }
        let key = ChainKey::new(profile)?;
        let start = Instant::now();
        let head = key
            .verify_history(&tags, &extensions)
            .ok_or("chain history rejected")?;
        println!(
            "Verified all {} extensions from the genesis head in {:.3} ms",
            extensions.len(),
            start.elapsed().as_secs_f64() * 1e3
        );
        println!("  step chain {}", hex(&head.step));
        println!("  matrix chain {}", hex(&head.matrix));
        println!("  state {}", hex(&head.state));
        return Ok(());
    }
    let steps = steps.unwrap_or(3);
    let tip_file = open_output(tip)?;
    let fleet = Fleet::open(&device)?;
    let engine = fleet.backend();
    let mut chain = Chain::new(profile)?;
    let key = ChainKey::new(profile)?;
    let (mut tags, mut extensions) = (vec![], vec![]);
    println!(
        "Product receipt chain · {steps} extensions · {} · {} · experimental",
        engine.name(),
        profile_name(profile)
    );
    for i in 0..steps {
        let child = recursion::leaf(engine, (i % 128) as u8, profile)?;
        let mut input = [0; 32];
        input[..8].copy_from_slice(&(i as u64).to_le_bytes());
        let previous = *chain.head();
        let start = Instant::now();
        let e = chain.advance(engine, &child, input)?;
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
        tags.push(child.statement[0]);
        extensions.push(e);
    }
    println!("  state {}", hex(&chain.head().state));
    println!("  Each extension was checked against the head before it.");
    println!("  A verifier of the history checks all {steps} of them.");
    write_output(tip_file, &encode(&tags, &extensions))?;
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
                matrix_proof: vec![!i; 2 * i as usize],
                link: [i; 32],
                state: [i + 7; 32],
            })
            .collect();
        let tags = [1, 3, 5];
        let frame = encode(&tags, &extensions);
        let (t, e) = decode(&frame).unwrap();
        assert_eq!(t, tags);
        for (a, b) in e.iter().zip(&extensions) {
            assert_eq!(
                (&a.step_proof, &a.matrix_proof, a.link, a.state),
                (&b.step_proof, &b.matrix_proof, b.link, b.state)
            );
        }
        assert!(decode(&frame[..frame.len() - 1]).is_none());
        assert!(decode(&[frame.as_slice(), &[0]].concat()).is_none());
        let mut bad = frame.clone();
        bad[8] = 4;
        assert!(decode(&bad).is_none());
        bad = frame;
        bad[7] = 2;
        assert!(decode(&bad).is_none());
    }
}
