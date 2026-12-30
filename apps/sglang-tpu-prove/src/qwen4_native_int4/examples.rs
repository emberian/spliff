//! Verify the public CLI examples without the checkpoint or setup index.
use crate::{model::Model, terminal::Verifier};
const REQ: &[u8] = include_bytes!("../../results/qwen4_35b_packet/qwen4_35b_64tok.req");
const MODEL: &[u8] = include_bytes!("../../native-int4-pm60/example/layer31.pub");
const SCHEDULE: &[u8] = include_bytes!("../../native-int4-pm60/example/schedule.bin");
const PUBLIC: &[u8] = include_bytes!("../../native-int4-pm60/example/public.spliff");
const MASKED: &[u8] = include_bytes!("../../native-int4-pm60/example/masked.spliff");

#[test]
fn public_examples_are_scoped_to_their_key_and_request() {
    let v = Verifier::new(Model::parse(MODEL).unwrap());
    assert_eq!(v.model.scheduled(SCHEDULE).unwrap().1, 119);
    assert!(v.check(REQ, Some(SCHEDULE), PUBLIC));
    assert!(v.check(REQ, None, MASKED));
    assert!(!v.check(REQ, None, PUBLIC));
    assert!(!v.check(REQ, Some(SCHEDULE), MASKED));
    let mut schedule = SCHEDULE.to_vec();
    schedule.swap(0, 1);
    assert!(!v.check(REQ, Some(&schedule), PUBLIC));
    let mut req = REQ.to_vec();
    req[208] ^= 1;
    assert!(!v.check(&req, None, MASKED));
    let mut altered = MODEL.to_vec();
    *altered.last_mut().unwrap() ^= 1;
    let other = Verifier::new(Model::parse(&altered).unwrap());
    assert!(!other.check(REQ, Some(SCHEDULE), PUBLIC));
    assert!(!other.check(REQ, None, MASKED));
}

#[test]
fn masked_full_trace_fold_is_scoped_to_its_model_and_request() {
    const KEY: &[u8] = include_bytes!("../../results/qwen4_35b_packet/pm60-fold/model.pub");
    const OPENING: &[u8] = include_bytes!("../../results/qwen4_35b_packet/pm60-fold/masked.spliff");
    let v = Verifier::new(Model::parse(KEY).unwrap());
    assert_eq!(v.model.scope.layers(), 40);
    assert_eq!(&OPENING[..8], b"Q4FOLD01");
    assert!(v.check(REQ, None, OPENING));
    assert!(!v.check(REQ, None, MASKED));
    assert!(!Verifier::new(Model::parse(MODEL).unwrap()).check(REQ, None, OPENING));
    let mut changed = OPENING.to_vec();
    for byte in crate::terminal::PROBES {
        changed[byte] ^= 1;
        assert!(!v.check(REQ, None, &changed));
        changed[byte] ^= 1;
    }
    assert!(!v.check(REQ, None, &OPENING[..OPENING.len() - 1]));
    let mut req = REQ.to_vec();
    req[12] ^= 1;
    assert!(!v.check(&req, None, OPENING));
    req[12] ^= 1;
    req[268] ^= 1;
    assert!(!v.check(&req, None, OPENING));
}
