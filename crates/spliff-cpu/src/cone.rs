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
            } else if row.is_affine_bit() {
                let start = v.terms.len();
                let mut norm = 0i32;
                for (i, k) in row.coefficients() {
                    if i >= spec.num_wires {
                        return Err("affine wire");
                    }
                    norm = norm
                        .checked_add(k.abs() as i32)
                        .ok_or("affine sum exceeds i32")?;
                    v.terms.push(i | ((k as u32) << 24));
                }
                if v.terms.len() >= AFFINE as usize {
                    return Err("affine plan too large");
                }
                v.rows
                    .push([AFFINE | start as u32, (v.terms.len() - start) as u32]);
            }
        }
        Ok(v)
    }
    pub fn encode(&self) -> Vec<u32> {
        let mut data = self.rows.as_flattened().to_vec();
        data.extend_from_slice(&self.terms);
        data
    }
}
