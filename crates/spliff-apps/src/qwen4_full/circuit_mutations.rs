//! Probe private ports by changing one relation at a time on the reader.
//! Keep the public statement, key, commitments and all proof bytes fixed.
use super::*;
thread_local! {
    static POINTS: RefCell<BTreeMap<&'static str,u32>>=const{RefCell::new(BTreeMap::new())};
}
pub(super) fn mark(name: &'static str, x: V) {
    POINTS.with_borrow_mut(|points| points.insert(name, x.id));
}

// A private coordinate cannot be edited in the receipt. Instead check
// the *same proof* against a port shifted by one unit. In the public
// transpose <c,x+e_i> = b this changes the target by exactly -c_i.
struct Shift<'a, 'b> {
    ports: &'a Ports<'b>,
    id: usize,
}

impl Projection for Shift<'_, '_> {
    fn columns(&self) -> usize {
        self.ports.columns()
    }
    fn wide_panels(&self) -> bool {
        self.ports.wide_panels()
    }
    fn draw(&self, tr: &mut Transcript) -> Option<(Vec<SignedColumn>, E4)> {
        let (cols, rhs) = self.ports.draw(tr)?;
        let k = cols[self.id / N].weights[self.id % N];
        assert_ne!(k, E4::ZERO, "probe does not reach a projection");
        Some((cols, rhs.sub(k)))
    }
}

impl Segment<'_> {
    pub(in crate::qwen4_full) fn check_offsets(
        &self,
        ctx: &[u8],
        proof: &[u8],
        profile: TerminalProfile,
        names: &[&str],
    ) {
        assert!(self.verify(ctx, proof, profile));
        for &name in names {
            let id = if name == "winning logit" {
                let output = &self.ports.jobs[&("output.weight".to_owned(), 0, VOCAB)].calls[0].1;
                let Output::Argmax { score, .. } = output else {
                    panic!("no argmax port")
                };
                score.id
            } else if name == "expert product" {
                // Input to the first routed down projection is the rounded
                // SiLU(gate) * up product, before the probability mixture.
                let (_, down) = self
                    .ports
                    .jobs
                    .iter()
                    .find(|((name, _, _), _)| name.ends_with(".ffn_down_exps.weight"))
                    .expect("missing routed expert");
                down.calls[0].0[0].id
            } else {
                POINTS.with_borrow(|points| points[name])
            };
            assert_ne!(id, CONST);
            let shifted = Shift {
                ports: &self.ports,
                id: id as usize,
            };
            assert!(
                spliff_verify::folded::verify_projected(
                    &self.ports.compiled.vk,
                    ctx,
                    proof,
                    profile,
                    vec![N],
                    &shifted,
                )
                .is_none(),
                "accepted changed {name}"
            );
            eprintln!("rejected +1 at {name}");
        }
    }
}

#[test]
fn exact_upper_endpoint() {
    for s in 0..=24 {
        for limit in [-75, -1, 0, 1, 75] {
            let x = ceiling(limit, s);
            assert_eq!(fixed::rescale(x, s), limit as i32);
            assert_eq!(fixed::rescale(x + 1, s), limit as i32 + 1);
        }
    }
}
