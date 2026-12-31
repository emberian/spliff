use super::*;
use crate::Row;
use std::{fs::File, path::PathBuf};

#[test]
fn router_ports_reject_ties_in_the_wrong_order_and_negative_differences() -> Result<()> {
    let table = circuit::router();
    assert_eq!(table.constraints.len(), EXPERTS - 1);
    assert!(table.constraints.iter().all(|g| g.is_linear()));
    let mut trace = LayerTrace {
        input: vec![0; HIDDEN],
        scores: vec![0; EXPERTS],
        winners: std::array::from_fn(|i| i as u8),
        experts: vec![],
        output: vec![],
    };
    let valid = |trace: &LayerTrace| {
        let mut words = vec![0; table.num_wires.div_ceil(64) as usize];
        circuit::router_row(
            &mut Row {
                data: &mut words,
                pos: HEADER as usize,
            },
            trace,
        );
        table.constraints.iter().all(|g| {
            g.coefficients()
                .map(|(i, k)| k * ((words[i as usize / 64] >> (i % 64)) & 1) as i64)
                .sum::<i64>()
                == 0
        })
    };
    assert!(valid(&trace));
    trace.winners.swap(0, 1);
    assert!(!valid(&trace));
    trace.winners.swap(0, 1);
    trace.winners[7] = 8;
    assert!(!valid(&trace));
    trace.winners[7] = 6;
    assert!(Buckets::from_winners(vec![trace.winners]).is_err());
    trace.winners[7] = 7;
    trace.scores.fill(-8388608);
    trace.scores[0] = 8388607;
    assert!(valid(&trace));
    trace.scores[255] = 8388607;
    assert!(!valid(&trace));
    trace.winners = Buckets::route(&trace.scores)?.winners()[0];
    assert!(valid(&trace));
    Ok(())
}

#[test]
fn incomplete_streams_and_noncanonical_logs_fail() {
    let mut s = Session::default();
    let t = Token {
        sequence: 1,
        position: 1,
        id: 9419,
    };
    assert!(s.commit(t).is_err());
    assert!(s.statement().is_err());
    assert!(s.rollback_to(1).is_err());
    assert!(!valid_token(Some(&(t, false)), t));
    assert!(!valid_token(None, Token { id: VOCAB, ..t }));
    assert!(Plan::parse(&[0; 40]).is_err());
    assert!(Plan::parse(&vec![0; 40 + RECORD - 1]).is_err());
}

#[test]
#[ignore = "requires QWEN_GGUF and a one-token QWEN_TRACE"]
fn authenticated_full_width_negative_witnesses() -> Result<()> {
    let bank = IntegerBank::open(&PathBuf::from(std::env::var_os("QWEN_GGUF").unwrap()))?;
    let mut session = Session::read(&bank, File::open(std::env::var_os("QWEN_TRACE").unwrap())?)?;
    assert_eq!(session.len(), 1);
    let profile = TerminalProfile::StatisticalLhlZk;
    let receipt = session.seal(&bank, profile)?;
    let proof = &receipt.receipt_bytes;
    let mut statement = receipt.statement;
    assert!(verify(&bank, &statement, proof, profile));
    let p = SpliffProof::from_bytes(proof).unwrap();
    assert_eq!(p.columns, 3);
    assert_eq!(p.tables[0].active_rows, 40);
    assert_eq!(p.tables[1].active_rows, 360);
    for offset in [8, 40, 48, 56, 60, 61, 61 + HIDDEN, statement.len() - 1] {
        statement[offset] ^= 1;
        assert!(!verify(&bank, &statement, proof, profile));
        statement[offset] ^= 1;
    }
    struct Wrong<'a>(&'a IntegerBank);
    impl Matrices for Wrong<'_> {
        fn load(&self, l: usize, e: usize) -> Result<Vec<i8>> {
            let mut w = self.0.load(l, e)?;
            if e == SHARED {
                *w.last_mut().unwrap() ^= 1;
            }
            Ok(w)
        }
    }
    assert!(!verify(&Wrong(&bank), &statement, proof, profile));

    // Bypass deposition. Swap the winners after capture and try to seal
    // against the resulting public order and freshly derived keys.
    let last = LAYERS - 1;
    session.layers[last].winners.swap(0, 1);
    assert!(session.seal(&bank, profile).is_err());
    session.layers[last].winners.swap(0, 1);
    session.layers[last].experts[TOP].hidden[INTER - 1] ^= 1;
    assert!(session.seal(&bank, profile).is_err());
    session.layers[last].experts[TOP].hidden[INTER - 1] ^= 1;

    // Alter two different expert responses without changing the mixture
    // or any local router or product equation. Only the projection remains.
    session.layers[last].experts[0].down[HIDDEN - 1] += 1;
    session.layers[last].experts[1].down[HIDDEN - 1] -= 1;
    session.layers[last].validate()?;
    assert_eq!(session.statement()?, statement);
    assert!(session.seal(&bank, profile).is_err());
    Ok(())
}
