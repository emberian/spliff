use super::*;

pub(super) fn matrix(model: &[u8], offset: usize, rows: usize) -> &[u8] {
    &model[offset..offset + rows * D]
}

fn coeff(v: u8) -> i64 {
    i64::from(v as i8)
}

fn dot(weights: &[u8], x: &[Word]) -> i64 {
    assert_eq!(weights.len(), x.len());
    weights.iter().zip(x).map(|(&w, v)| coeff(w) * v.n).sum()
}

pub(super) fn dense(
    c: &mut Circuit,
    weights: &[u8],
    x: &[Word],
    adapter: Option<&[Word]>,
) -> Vec<Word> {
    assert_eq!(x.len(), D);
    weights
        .chunks_exact(D)
        .enumerate()
        .map(|(i, w)| {
            let n = dot(w, x) + adapter.map_or(0, |a| a[i].n);
            c.round(n, 4, 8, |p| {
                for (v, &k) in x.iter().zip(w) {
                    v.add(p, coeff(k));
                }
                if let Some(a) = adapter {
                    a[i].add(p, 1);
                }
            })
        })
        .collect()
}

pub(super) fn embed(c: &mut Circuit, model: &[u8], token: Word, position: Hot) -> Vec<Word> {
    let id = c.address(token);
    (0..D)
        .map(|i| {
            let word = |j| coeff(model[j * D + i]);
            let pos = |t| coeff(model[POS + t * D + i]);
            let x = c.signed(word(id.index) + pos(position.index), 8);
            c.eq(|p| {
                id.read(p, word);
                position.read(p, pos);
                x.add(p, -1);
            });
            x
        })
        .collect()
}

fn inv(mean: i64) -> i64 {
    (262144 / (mean + 5)).isqrt()
}

// The inverse table is monotone. Compress contiguous equal outputs into
// intervals and check both endpoints, including the -128 squared case.
pub(super) fn norm(c: &mut Circuit, x: &[Word]) -> Vec<Word> {
    assert_eq!(x.len(), D);
    let mut squares = vec![];
    for &v in x {
        let h = c.address(v);
        let y = c.uint(v.n * v.n, 15);
        c.lut("square", h, |i| (i as i64 - 128).pow(2), y);
        squares.push(y);
    }
    let s = c.sum(&squares, 21);
    let mean = c.uint(s.n >> 6, 15);
    let rem = c.uint(s.n & 63, 6);
    c.eq(|p| {
        s.add(p, 1);
        mean.add(p, -64);
        rem.add(p, -1);
    });
    static INTERVALS: std::sync::OnceLock<[(i64, i64); 256]> = std::sync::OnceLock::new();
    let spans = INTERVALS.get_or_init(|| {
        let mut v = [(16385, -1); 256];
        for m in 0..=16384 {
            let span = &mut v[inv(m) as usize];
            span.0 = span.0.min(m);
            span.1 = m;
        }
        v
    });
    let gain = c.uint(inv(mean.n), 8);
    let lookup = c.address(gain);
    if c.spec.is_some() {
        c.register(
            "inv_rms_interval",
            lookup,
            vec![
                spans.iter().map(|s| s.0).collect(),
                spans.iter().map(|s| s.1).collect(),
            ],
        );
    }
    let (lo, hi) = spans[lookup.index];
    let left = c.uint(mean.n - lo, 15);
    let right = c.uint(hi - mean.n, 15);
    c.eq(|p| {
        mean.add(p, 1);
        left.add(p, -1);
        lookup.read(p, |i| -spans[i].0);
    });
    c.eq(|p| {
        mean.add(p, 1);
        right.add(p, 1);
        lookup.read(p, |i| -spans[i].1);
    });
    ProductRom::signed()
        .read(c, gain, x)
        .iter()
        .map(|&z| c.round(z.n, 5, 8, |p| z.add(p, 1)))
        .collect()
}

// The 19-bit denominator is shared across the entire softmax row.
// Read each of its limbs against the vector of proposed quotients.
fn divide(c: &mut Circuit, exp: &[Word], s: Word) -> Vec<Word> {
    let prob: Vec<_> = exp.iter().map(|e| c.uint(255 * e.n / s.n, 8)).collect();
    let limbs: Vec<_> = (0..s.bits)
        .step_by(8)
        .map(|b| {
            let limb = Word::unsigned(s.base + b, (s.bits - b).min(8), (s.n >> b) & 255);
            ProductRom::signed().terms(c, limb, &prob)
        })
        .collect();
    for (j, e) in exp.iter().enumerate() {
        let r = c.uint(255 * e.n % s.n, s.bits);
        let slack = c.uint(s.n - 1 - r.n, s.bits);
        c.mark("remainder", r.base);
        c.mark(if j == 1 { "lag_one" } else { "probability" }, prob[j].base);
        c.eq(|p| {
            s.add(p, 1);
            r.add(p, -1);
            slack.add(p, -1);
            p.add(1, -1);
        });
        c.eq(|p| {
            for (i, z) in limbs.iter().enumerate() {
                z[j].add(p, 1 << (8 * i));
            }
            r.add(p, 1);
            e.add(p, -255);
        });
    }
    prob
}

// Scores are in chronological lag order (current token first). A masked
// address uses the sentinel 128. Address zero must occur at least once.
pub(super) fn softmax(c: &mut Circuit, scores: &[Word], time: Option<Hot>) -> Vec<Word> {
    let live = time.map_or(scores.len(), |t| t.index + 1);
    let m = c.signed(scores[..live].iter().map(|x| x.n).max().unwrap(), 7);
    let mut zeros = vec![];
    let mut exp = vec![];
    for (j, &s) in scores.iter().enumerate() {
        let on = c.uint((j < live) as i64, 1);
        c.eq(|p| {
            if let Some(t) = time {
                t.read(p, |i| (i >= j) as i64);
            } else {
                p.add(1, 1);
            }
            on.add(p, -1);
        });
        let gap = c.hot(if j < live { (m.n - s.n) as usize } else { 128 }, 256);
        c.eq(|p| {
            gap.read(p, |i| (i < 128) as i64);
            on.add(p, -1);
        });
        c.eq(|p| {
            gap.read(p, |i| (i > 128) as i64);
        });
        let delta = m.n - s.n - (gap.index % 128) as i64;
        c.conditional(on, delta, 127, |p| {
            m.add(p, 1);
            s.add(p, -1);
            gap.read(p, |i| -((i % 128) as i64));
        });
        zeros.push(gap.bit(0));
        let lut = |i: usize| {
            if i < 128 {
                i64::from(tables::EXP_TABLE[255 - i])
            } else {
                0
            }
        };
        let e = c.uint(lut(gap.index), 13);
        c.lut("causal_exp", gap, lut, e);
        exp.push(e);
    }
    let more = c.uint(zeros.iter().map(|z| z.n).sum::<i64>() - 1, 6);
    c.eq(|p| {
        for bit in zeros {
            bit.add(p, 1);
        }
        more.add(p, -1);
        p.add(1, -1);
    });
    let total = c.sum(&exp, 19);
    c.mark("denominator", total.base);
    divide(c, &exp, total)
}

pub(super) fn scores(c: &mut Circuit, q: &[Word], keys: &[Word], time: Hot) -> Vec<Word> {
    let n = keys.len() / HEAD;
    let mut dots = vec![Vec::new(); n];
    for (d, &a) in q.iter().enumerate() {
        let b: Vec<_> = keys.iter().skip(d).step_by(HEAD).copied().collect();
        for (row, y) in dots
            .iter_mut()
            .zip(ProductRom::signed().attention(c, a, &b, |lag| lag == 0))
        {
            row.push(y);
        }
    }
    // Q4 * Q4 / sqrt(16), rounded back to Q4.
    let values: Vec<_> = dots
        .iter()
        .map(|dot| {
            c.round(dot.iter().map(|x| x.n).sum(), 6, 7, |p| {
                for x in dot {
                    x.add(p, 1);
                }
            })
        })
        .collect();
    softmax(c, &values, Some(time))
}

pub(super) fn mix(c: &mut Circuit, prob: &[Word], values: &[Word], width: usize) -> Vec<Word> {
    let mut sums = vec![Vec::new(); width];
    for (lag, (&p, v)) in prob.iter().zip(values.chunks_exact(width)).enumerate() {
        let reads = if width == HEAD {
            ProductRom::signed().attention(c, p, v, |_| lag == 0)
        } else {
            ProductRom::signed().terms(c, p, v)
        };
        for (col, x) in sums.iter_mut().zip(reads) {
            col.push(x);
        }
    }
    sums.into_iter()
        .map(|col| {
            let n = col.iter().map(|v| v.n).sum::<i64>() + 127;
            let y = c.signed(n.div_euclid(255), 8);
            let rem = c.uint(n.rem_euclid(255), 8);
            let slack = c.uint(254 - rem.n, 8);
            c.eq(|p| {
                rem.add(p, 1);
                slack.add(p, 1);
                p.add(1, -254);
            });
            c.eq(|p| {
                for x in col {
                    x.add(p, 1);
                }
                p.add(1, 127);
                y.add(p, -255);
                rem.add(p, -1);
            });
            y
        })
        .collect()
}

// Lexicographic scores give lower IDs priority at ties. The maximum is
// an attained value and dominates every candidate except the previous
// winner. Boolean membership excludes a repeated ID.
pub(super) fn argmax(c: &mut Circuit, logits: &[Word], skip: Option<Hot>) -> (Hot, Word) {
    let n = logits.len();
    let best = (0..n)
        .filter(|&i| skip.is_none_or(|s| s.index != i))
        .max_by_key(|&i| (logits[i].n, std::cmp::Reverse(i)))
        .unwrap();
    let selected = c.hot(best, n);
    let winner = c.signed(logits[best].n, logits[0].bits);
    let cap = 1i64 << winner.bits;
    for (i, &x) in logits.iter().enumerate() {
        let sel = selected.bit(i);
        c.conditional(sel, winner.n - x.n, cap, |p| {
            winner.add(p, 1);
            x.add(p, -1);
        });
        let prev = skip.map(|s| s.bit(i));
        if let Some(v) = prev {
            let member = c.uint(sel.n + v.n, 1);
            c.eq(|p| {
                member.add(p, -1);
                v.add(p, 1);
                sel.add(p, 1);
            });
        }
        let delta =
            (winner.n - x.n + cap * prev.map_or(0, |v| v.n)) * n as i64 + i as i64 - best as i64;
        let slack = c.uint(delta, winner.bits + n.ilog2() + 1);
        c.eq(|p| {
            winner.add(p, n as i64);
            x.add(p, -(n as i64));
            selected.read(p, |j| -(j as i64));
            p.add(1, i as i64);
            if let Some(v) = prev {
                v.add(p, cap * n as i64);
            }
            slack.add(p, -1);
        });
    }
    (selected, winner)
}

fn expert(c: &mut Circuit, model: &[u8], e: Hot, x: &[Word]) -> Vec<Word> {
    // Shout(expert, row) fused with the V8 dot. A page contains
    // e_id*(x+128) in disaggregated form. Inactive pages are all zero,
    // including the bias correction. No inactive hidden state exists.
    let page_size = 3 * D * D;
    // Matrix columns are (projection, row, channel). Each column is
    // addressed by one of the two proven selectors, never a private weight.
    let bank: Vec<Vec<i64>> = if c.spec.is_some() {
        (0..page_size)
            .map(|col| {
                (0..E)
                    .map(|id| coeff(model[EXPERT + id * page_size + col]))
                    .collect()
            })
            .collect()
    } else {
        vec![]
    };
    let projection = |c: &mut Circuit, which: usize, input: &[Word], pages: &[Vec<Word>]| {
        (0..D)
            .map(|r| {
                let weights = |id: usize| matrix(model, EXPERT + ((3 * id + which) * D + r) * D, 1);
                let n = dot(weights(e.index), input);
                c.round(n, 4, 8, |p| {
                    for (id, page) in pages.iter().enumerate() {
                        let mut bias = 0;
                        for (j, v) in page.iter().enumerate() {
                            let w = bank[(which * D + r) * D + j][id];
                            v.add(p, w);
                            bias -= 128 * w;
                        }
                        e.bit(id).add(p, bias);
                    }
                })
            })
            .collect::<Vec<_>>()
    };
    let pages = c.pages(e, x);
    let gate = projection(c, 0, x, &pages);
    let up = projection(c, 1, x, &pages);
    let hidden: Vec<_> = gate
        .into_iter()
        .zip(up)
        .map(|(g, u)| {
            let addr = c.address(g);
            let lut = |i: usize| i64::from(tables::SILU_TABLE[i]);
            let a = c.signed(lut(addr.index), 8);
            c.lut("silu", addr, lut, a);
            let z = ProductRom::signed().read(c, a, &[u])[0];
            c.round(z.n, 4, 8, |p| z.add(p, 1))
        })
        .collect();
    let pages = c.pages(e, &hidden);
    let out = projection(c, 2, &hidden, &pages);
    if c.spec.is_some() {
        c.register("expert_w4", e, bank);
    }
    out
}

fn residual(c: &mut Circuit, x: &[Word], y: &[Word]) -> Vec<Word> {
    x.iter()
        .zip(y)
        .map(|(a, b)| {
            c.round(a.n + b.n, 0, 8, |p| {
                a.add(p, 1);
                b.add(p, 1);
            })
        })
        .collect()
}

pub(super) fn finish(c: &mut Circuit, model: &[u8], x: &[Word], heads: &[Word]) -> Hot {
    let projected = dense(c, matrix(model, O, D), heads, None);
    let x = residual(c, x, &projected);
    let normalized = norm(c, &x);
    let logits = dense(c, matrix(model, ROUTER, E), &normalized, None);
    let (first, s1) = argmax(c, &logits, None);
    let (second, s2) = argmax(c, &logits, Some(first));
    c.mark("first", first.base);
    c.mark("second", second.base);
    let a = c.clamp(s1, 7);
    let b = c.clamp(s2, 7);
    let prob = softmax(c, &[a, b], None);
    let mut outputs = expert(c, model, first, &normalized);
    outputs.extend(expert(c, model, second, &normalized));
    let combined = mix(c, &prob, &outputs, D);
    let y = residual(c, &x, &combined);
    c.mark("activation", y[0].base);
    // Keep full-precision integer logits for next-byte prediction.
    let logits: Vec<_> = matrix(model, LM, 256)
        .chunks_exact(D)
        .map(|w| {
            let z = c.signed(dot(w, &y), 18);
            c.eq(|p| {
                for (&k, v) in w.iter().zip(&y) {
                    v.add(p, coeff(k));
                }
                z.add(p, -1);
            });
            z
        })
        .collect();
    let next = argmax(c, &logits, None).0;
    c.mark("prediction", next.base);
    next
}
