//! One descriptor per virtual row, followed by signed affine terms.
//! Physical wires use (i,i). For a valid product f=a*b the two Boolean
//! forms in links::fold::visit_v are a&b and a^b. Linear ports stay out.
use spliff_core::TableSpec;

pub const XOR: u32 = 1 << 30;
pub const AFFINE: u32 = 1 << 31;
#[derive(Default)]
pub struct Cone {
    pub rows: Vec<[u32; 2]>,
    /// High byte is signed, low 24 bits select a wire.
    pub terms: Vec<u32>,
}
impl Cone {
    pub fn new(spec: &TableSpec) -> Result<Self, &'static str> {
        let mut v = Self::default();
        if spec.num_wires > 1 << 24 {
            return Err("cone width");
        }
        v.rows.extend((0..spec.num_wires).map(|i| [i, i]));
        for row in &spec.constraints {
            if let Some((a, b)) = row.mul_pair {
                if a.max(b) >= spec.num_wires {
                    return Err("product wire");
                }
                v.rows.extend([[a, b], [XOR | a, b]]);
            } else if let Some(gate) = row.bilinear() {
                for form in gate.cone_forms() {
                    v.affine(spec.num_wires, form)?;
                }
            } else if row.is_affine_bit() {
                v.affine(spec.num_wires, row.coefficients())?;
            }
        }
        Ok(v)
    }

    fn affine(
        &mut self,
        width: u32,
        terms: impl Iterator<Item = (u32, i64)>,
    ) -> Result<(), &'static str> {
        let start = self.terms.len();
        let mut norm = 0i32;
        for (i, mut k) in terms {
            if i >= width {
                return Err("affine wire");
            }
            let magnitude = i32::try_from(k.unsigned_abs()).map_err(|_| "affine sum exceeds i32")?;
            norm = norm
                .checked_add(magnitude)
                .ok_or("affine sum exceeds i32")?;
            // -2 times a signed byte can be +256. Split it into exact
            // signed bytes for all backends sharing this descriptor.
            while k != 0 {
                let part = k.clamp(-128, 127);
                self.terms.push(i | ((part as u32) << 24));
                k -= part;
            }
        }
        if self.terms.len() >= AFFINE as usize {
            return Err("affine plan too large");
        }
        self.rows
            .push([AFFINE | start as u32, (self.terms.len() - start) as u32]);
        Ok(())
    }

    pub fn encode(&self) -> Vec<u32> {
        let mut data = self.rows.as_flattened().to_vec();
        data.extend_from_slice(&self.terms);
        data
    }
}
