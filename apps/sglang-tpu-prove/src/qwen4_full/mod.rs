//! Constraints on the full Q4ROWS01 stream. Offsets always refer to the
//! unmodified projection records. Local checks do not authenticate openings.
#[cfg(not(target_arch = "wasm32"))]
pub mod evaluations;
pub mod integer;
#[cfg(not(target_arch = "wasm32"))]
pub mod replay;
pub mod score;
pub mod score_adjoint;
mod tables;
pub mod wiring;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn full_public_transposes() {
    let model = include_bytes!("../../results/qwen4_35b_packet/qwen4_35b.model");
    let request = include_bytes!("../../results/qwen4_35b_packet/qwen4_35b_64tok.req");
    let ids = qwen4_wasm_verify::parse_request(request).unwrap();
    let g = qwen4_wasm_verify::prepare_verifier(model).unwrap().geometry;
    let router = crate::q4_choice_template::template();
    let digest = crate::q4_adjoint::component_digest(&g, &router, &ids);
    assert_eq!(
        blake3::Hash::from(digest).to_hex().as_str(),
        "937e859c398ec7372d151d7966850591eaa93c4c98c852fab818972a640a9521"
    );
    assert_eq!(
        blake3::Hash::from(wiring::component(&g, request))
            .to_hex()
            .as_str(),
        "3e73bb020676da13c99e9a98d9943e3d166b95cb56a35089993446c34959abca"
    );
}
