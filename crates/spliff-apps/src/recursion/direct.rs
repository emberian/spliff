//! Compile a single-table direct verifier. A key fixes the table, row count,
//! profile and statement framing. The dense public bits are circuit inputs.
use super::*;
use spliff_core::TableFoldSummary;
use spliff_verify::{links, relation, small_links, sumcheck};

pub struct DirectCircuit {
    pub(super) vk: VerifierKey,
    pub(super) profile: TerminalProfile,
    pub(super) key: Vec<Ring60>,
    pub(super) system: relation::System,
    pub(super) rows: usize,
    pub(super) rounds: usize,
    pub(super) public: Vec<Option<usize>>,
    pub(super) template: Vec<u8>,
    variable: usize,
    pinned: Option<(Vec<Ring60>, Vec<(Slot8, Slot8)>)>,
    suffix: Vec<u8>,
    ports: bool,
}

impl DirectCircuit {
    /// `statement` supplies framing, including any application trailer. Dense
    /// public bits are erased before key generation and read from the exact
    /// byte string hashed in the circuit.
    pub fn new(
        vk: VerifierKey,
        rows: usize,
        profile: TerminalProfile,
        statement: &[u8],
    ) -> Result<Self> {
        Self::build(vk, rows, profile, statement, None)
    }

    /// For nonlinear E4 links the root and the packed link messages are
    /// public key parameters. Verify that prefix during specialization and
    /// pin its transcript and derived rows. No matrix round, response or
    /// acceptance decision enters key generation.
    pub fn with_link_prefix(
        vk: VerifierKey,
        rows: usize,
        profile: TerminalProfile,
        statement: &[u8],
        root: Vec<Ring60>,
        prefix: Vec<(Slot8, Slot8)>,
    ) -> Result<Self> {
        Self::build(vk, rows, profile, statement, Some((root, prefix)))
    }

    pub(super) fn product(profile: TerminalProfile) -> Result<Self> {
        Self::new(VerifierKey::from_srel(child_relation()), 1, profile, &[1])
    }

    fn build(
        vk: VerifierKey,
        rows: usize,
        profile: TerminalProfile,
        statement: &[u8],
        pinned: Option<(Vec<Ring60>, Vec<(Slot8, Slot8)>)>,
    ) -> Result<Self> {
        dimensions(1, profile)?;
        let [table] = vk.srel.tables.as_slice() else {
            return Err("expected a single table".into());
        };
        if vk.vk_digest != vk.srel.vk_digest()
            || rows == 0
            || rows
                .checked_mul(table.num_wires as usize)
                .is_none_or(|n| n > spliff_verify::hop::SINGLE)
        {
            return Err("invalid direct key or row count".into());
        }
        let summary = TableFoldSummary {
            table_idx: 0,
            active_rows: rows as u64,
            num_panels: 1,
            pack_rows: 1,
            stage1_digest: [0; 32],
        };
        let pt = table.public_ties as usize;
        let public_bits = rows.checked_mul(pt).ok_or("public length")?;
        let ports = links::required(&vk.srel);
        let nonlinear = ports && links::protocol::non_linear(&vk.srel);
        if nonlinear != pinned.is_some() {
            return Err("nonlinear links require exactly one fixed link prefix".into());
        }
        let mut template = statement.to_vec();
        let variable = if nonlinear {
            0
        } else if public_bits == 1 && rows == 1 && statement.len() == 1 {
            8
        } else {
            public_bits
        };
        for bit in 0..variable {
            *template.get_mut(bit / 8).ok_or("short statement")? &= !(1 << (bit % 8));
        }
        let (mut system, layout) =
            relation::compile_packed(&vk.srel, std::slice::from_ref(&summary), &template)
                .ok_or("invalid direct relation or statement framing")?;
        let stride = system.equations.len() / rows;
        let mut public = vec![None; system.equations.len()];
        // compile_packed emits zero, one, bit rows, public equalities,
        // ports and gates in each row. The public output constant is zero
        // in the template. Supply its actual bit when transposing.
        if !nonlinear {
            for i in 0..rows {
                for j in 0..pt {
                    public[i * stride + table.num_wires as usize + j] = Some(i * pt + j);
                }
            }
        }
        let mut suffix = Vec::new();
        if let Some((root, prefix)) = &pinned {
            if root.len() != profile.rank()
                || root.iter().flatten().any(|&x| x >= 1 << 42)
                || prefix
                    .iter()
                    .any(|(a, b)| a.0.iter().chain(&b.0).any(|&x| x >= P60))
            {
                return Err("invalid link prefix encoding".into());
            }
            let mut p = blank(vk.vk_digest, profile, 0, 0)?;
            p.tables.push(summary);
            p.statement_digest = *blake3::hash(statement).as_bytes();
            p.root_commitment.clone_from(root);
            let mut tr = terminal::begin(&p);
            let mut messages = prefix.clone();
            suffix = tr
                .record_suffix(|tr| {
                    small_links::verify(&mut system, &vk.srel, layout.as_ref()?, tr, &mut messages)
                })
                .ok_or("invalid link transcript")?;
            if !messages.is_empty() {
                return Err("trailing link messages".into());
            }
            public.resize(system.equations.len(), None);
        }
        let rounds = (system.equations.len() + 2).next_power_of_two().ilog2() as usize;
        let width = system.coords.div_ceil(64) + sumcheck::bank_width(profile, rounds, false);
        let key = terminal::expand(&vk.vk_digest, width);
        if rounds > 30
            || width > spliff_verify::DIRECT_TERMINAL_COLS
            || vk.terminal_key_slots.len() != spliff_verify::DIRECT_TERMINAL_COLS * PM60_RANK
            || vk
                .terminal_key_slots
                .chunks_exact(spliff_verify::DIRECT_TERMINAL_COLS)
                .zip(key.chunks_exact(width))
                .any(|(full, expected)| &full[..width] != expected)
        {
            return Err("direct matrix dimensions or key mismatch".into());
        }
        Ok(Self {
            vk,
            profile,
            key,
            system,
            rows,
            rounds,
            public,
            template,
            variable,
            pinned,
            suffix,
            ports,
        })
    }

    pub(super) fn columns(&self) -> usize {
        self.key.len() / PM60_RANK
    }

    pub(super) fn empty(&self) -> Result<SpliffProof> {
        let mut p = blank(self.vk.vk_digest, self.profile, self.columns(), self.rounds)?;
        if let Some((root, _)) = &self.pinned {
            p.root_commitment.clone_from(root);
        }
        Ok(p)
    }

    pub(super) fn parse<S: AsRef<[u8]>>(&self, c: &Child<S>, verify: bool) -> Result<SpliffProof> {
        let stmt = c.statement.as_ref();
        if c.proof.len() >= spliff_core::wire::direct_size_limit(1)
            || stmt.len() != self.template.len()
            || (self.variable..8 * stmt.len())
                .any(|i| ((stmt[i / 8] ^ self.template[i / 8]) >> (i % 8)) & 1 != 0)
        {
            return Err("unexpected statement framing or receipt length".into());
        }
        let mut p = SpliffProof::from_bytes(&c.proof).ok_or("invalid SPLF60")?;
        if let Some((root, prefix)) = &self.pinned {
            if &p.root_commitment != root || !p.sumcheck_rounds.starts_with(prefix) {
                return Err("link specialization mismatch".into());
            }
            p.sumcheck_rounds.drain(..prefix.len());
        }
        if p.vk_digest != self.vk.vk_digest
            || p.statement_digest != *blake3::hash(stmt).as_bytes()
            || p.profile != self.profile
            || p.columns != 1
            || p.tables.len() != 1
            || p.tables[0].table_idx != 0
            || p.tables[0].active_rows != self.rows as u64
            || p.tables[0].num_panels != 1
            || p.tables[0].pack_rows != 1
            || p.tables[0].stage1_digest != [0; 32]
            || p.sumcheck_rounds.len() != self.rounds + 1
            || !p.cascade_commitments.is_empty()
            || (verify && !self.vk.verify_with_profile(stmt, &c.proof, self.profile))
        {
            return Err("invalid direct child".into());
        }
        Ok(p)
    }

    pub(super) fn bind(&self, g: &mut Graph, msg: &[u32], roots: &[Bits], tr: &mut Framed) {
        let mut values = msg[self.variable..].to_vec();
        let mut pins = bytes(&self.template)[self.variable..].to_vec();
        if let Some((root, _)) = &self.pinned {
            values.extend(roots.iter().flatten());
            pins.extend(root.iter().flatten().flat_map(|&x| constant(x, 42)));
            tr.buf.extend(bytes(&self.suffix));
        } else if self.ports {
            tr.add(1, b"pm60/row-links/e4/v2", &[]);
        }
        if !pins.is_empty() {
            let id = g.stage("direct-framing", 1, |k| {
                let w = k.input(pins.len());
                k.equal(&w, &pins);
            });
            g.call(id, values);
        }
    }

    /// Derive a reusable outer relation without a child witness.
    pub fn relation(&self, count: usize, product: SlotProduct) -> Result<SrelBundle> {
        dimensions(count, self.profile)?;
        let mut g = Graph::new(true, product);
        let (iv, out) = graph(&mut g, &self.empty()?, &self.template, self, [0; 32], None)?;
        Ok(lower(
            g.stages,
            Assignments::KeyOnly(count),
            self.vk.vk_digest,
            iv,
            out,
            [0; 32],
            Output::Batch,
        )?
        .srel)
    }

    /// Check every child, then construct the private assignment of the batch.
    pub fn aggregate<S: AsRef<[u8]>>(
        &self,
        children: &[Child<S>],
        product: SlotProduct,
    ) -> Result<Witness> {
        self.compile(children, product, true)
    }

    pub(super) fn compile<S: AsRef<[u8]>>(
        &self,
        children: &[Child<S>],
        product: SlotProduct,
        verify: bool,
    ) -> Result<Witness> {
        dimensions(children.len(), self.profile)?;
        let mut batch = split::Component::default();
        for (i, child) in children.iter().enumerate() {
            let p = self
                .parse(child, verify)
                .map_err(|e| format!("child {i}: {e}"))?;
            let mut g = Graph::new(i == 0, product);
            let (iv, out) = graph(&mut g, &p, child.statement.as_ref(), self, batch.prev, None)?;
            batch.append(g, iv, out, true);
        }
        batch.lower(children.len(), self.vk.vk_digest, Output::Batch)
    }
}

fn blank(
    vk_digest: [u8; 32],
    profile: TerminalProfile,
    width: usize,
    rounds: usize,
) -> Result<SpliffProof> {
    let mut rice_response = vec![0; 32 + profile.rank() * 8 + 2];
    rice_response
        .extend(codec::rice_pack(&vec![0; width * 64], profile.rice(1)).ok_or("response shape")?);
    Ok(SpliffProof {
        vk_digest,
        statement_digest: [0; 32],
        columns: 1,
        profile,
        tables: vec![],
        root_commitment: vec![[0; 64]; profile.rank()],
        sumcheck_rounds: vec![(Slot8::ZERO, Slot8::ZERO); rounds + 1],
        cascade_commitments: vec![],
        linear_tie_rings: [[0; 64]; 3],
        schnorr_digest: [0; 32],
        rice_response,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkml_and_contracts::{transfers, Asset, Transfer};
    use ruint::aliases::U256;
    use spliff_cpu::CpuEngine;

    // The full cipher exceeds the one-table direct byte budget. Exercise
    // its projector against the native one with the same transcript.
    #[test]
    fn simon128_direct_projection() -> Result<()> {
        let _guard = super::super::tests::lock();
        let profile = TerminalProfile::CompactZk;
        let app = crate::hashes::batch(crate::hashes::Hash::Simon128, 1, false)?;
        let setup =
            DirectCircuit::new(VerifierKey::from_srel(app.srel), 1, profile, &app.statement)?;
        assert!(setup.system.coords > 8000);
        let mut p = setup.empty()?;
        for (i, pair) in p.sumcheck_rounds.iter_mut().enumerate() {
            pair.0 .0[i % 8] = i as u64 + 1;
            pair.1 .0[7 - i % 8] = 23;
        }
        let table = TableFoldSummary {
            table_idx: 0,
            active_rows: 1,
            num_panels: 1,
            pack_rows: 1,
            stage1_digest: [0; 32],
        };
        let (actual, _) =
            relation::compile_packed(&setup.vk.srel, &[table], &app.statement).unwrap();
        let mut reference = spliff_core::Transcript::new(&BEGIN_DOMAIN, &p.vk_digest);
        let (linear, rhs) = sumcheck::linear(&actual, &mut reference, &p).unwrap();
        let mut g = Graph::new(false, SlotProduct::Ntt16);
        let msg = g.data(&app.statement);
        let h = Hashes::new(&mut g);
        let f = Arithmetic::new(&mut g);
        let mut tr = Framed::new(&BEGIN_DOMAIN, bytes(&p.vk_digest));
        let rows = linear_rows(&mut g, &h, &f, &mut tr, &p, &setup, &msg)?;
        for (j, row) in rows.iter().enumerate() {
            assert_eq!(g.value(&row.rhs), rhs[j]);
            let data = row.data.iter().map(|w| g.value(w)).collect::<Vec<_>>();
            let adj = terminal::adjoint(&data);
            assert_eq!(adj, linear[j][..adj.len()]);
        }
        Ok(())
    }

    #[test]
    fn linked_statistical_receipt() -> Result<()> {
        let _guard = super::super::tests::lock();
        let profile = TerminalProfile::StatisticalLhlZk;
        let mut bundle = child_relation();
        bundle.hotwire = Some(HotwireLinkSpec {
            regions: vec![],
            virtual_reads: vec![],
            bindings: vec![WireLink::Copy(Port(0, 0, 2), Port(0, 1, 3), 1)],
        });
        let input = PublicRows {
            source: Inputs {
                rows: 2,
                width: 1,
                write: |_, r: &mut Row| r.put(1, 1),
            },
            words: vec![1, 1],
            period: 1,
            width: 1,
        };
        let mut statement = vec![3];
        statement.extend(Witness::new(&bundle.name, &[]).statement);
        statement.extend_from_slice(&2u64.to_le_bytes());
        let summary = TableFoldSummary {
            table_idx: 0,
            active_rows: 2,
            num_panels: 1,
            pack_rows: 1,
            stage1_digest: [0; 32],
        };
        let (_, layout) =
            relation::compile_packed(&bundle, &[summary], &statement).expect("linked layout");
        small_links::pad_count(&bundle, &layout.unwrap()).expect("linked pads");
        let proof = try_prove_relation_with_profile(
            &CpuEngine::new(),
            &bundle,
            &statement,
            &[&input],
            PrivacyMode::default(),
            profile,
        )
        .map_err(|e| format!("linked child failed: {e:?}"))?;
        let p = SpliffProof::from_bytes(&proof).unwrap();
        assert_eq!(p.columns, 1);
        let (sys, _) = relation::compile_packed(&bundle, &p.tables, &statement).unwrap();
        let rounds = (sys.equations.len() + small_links::tie_rows(&bundle) + 2)
            .next_power_of_two()
            .ilog2() as usize;
        let n = p.sumcheck_rounds.len() - rounds - 1;
        assert!(n > 0);
        let setup = DirectCircuit::with_link_prefix(
            VerifierKey::from_srel(bundle),
            2,
            profile,
            &statement,
            p.root_commitment.clone(),
            p.sumcheck_rounds[..n].to_vec(),
        )?;
        let child = Child {
            statement: statement.clone(),
            proof,
        };
        let decoded = setup.parse(&child, true)?;
        let mut g = Graph::new(true, SlotProduct::Ntt16);
        graph(&mut g, &decoded, &child.statement, &setup, [0; 32], None)?;
        let digest = g.stages.iter().find(|s| s.k.spec.name == "digest").unwrap();
        let (computed, declared) = digest.calls.split_at(256);
        assert_eq!(split::digest(&g, computed), split::digest(&g, declared));
        let mut wrong = p;
        wrong.sumcheck_rounds[0].0 .0[0] ^= 1;
        assert!(setup
            .parse(
                &Child {
                    statement: statement.clone(),
                    proof: wrong.to_bytes()
                },
                false
            )
            .is_err());
        Ok(())
    }

    #[test]
    fn spl_transfer_direct_receipt() -> Result<()> {
        let _guard = super::super::tests::lock();
        let cpu = CpuEngine::new();
        let profile = TerminalProfile::CompactZk;
        let app = transfers(
            Asset::Spl,
            vec![
                Transfer {
                    debit: U256::from(1u64 << 40),
                    credit: U256::from(u32::MAX),
                    amount: U256::from(17u64),
                };
                2
            ],
        )?;
        let prove = |w: &Witness| {
            try_prove_relation_with_profile(
                &cpu,
                &w.srel,
                &w.statement,
                &w.streams(),
                PrivacyMode::default(),
                profile,
            )
            .map_err(|e| format!("proof failed: {e:?}"))
        };
        let proof = prove(&app)?;
        let p = SpliffProof::from_bytes(&proof).unwrap();
        assert_eq!(p.columns, 1);
        assert!(app.statement.len() > 64);
        let child = Child {
            statement: app.statement,
            proof,
        };
        let plan = DirectCircuit::new(
            VerifierKey::from_srel(app.srel),
            2,
            profile,
            &child.statement,
        )?;
        assert!(plan.rounds > 3 && plan.system.coords > 64);
        let w = plan.aggregate(std::slice::from_ref(&child), SlotProduct::Ntt16)?;
        let public = [
            plan.vk.vk_digest,
            statements_digest(std::slice::from_ref(&child)),
        ]
        .concat();
        let mut expected = key::framed_statement(&w.srel, &public).unwrap();
        assert_eq!(w.statement, expected);
        let mut receipt = prove(&w)?;
        drop(w);
        let outer = VerifierKey::from_srel(plan.relation(1, SlotProduct::Ntt16)?);
        assert!(outer.verify_with_profile(&expected, &receipt, profile));
        let mut truncated = expected.clone();
        *truncated.last_mut().unwrap() ^= 1;
        assert!(!outer.verify(&truncated, &receipt));
        let mut wrong = child.clone();
        wrong.statement[40 + 8] ^= 1;
        expected[32..64].copy_from_slice(&statements_digest(&[wrong]));
        assert!(!outer.verify(&expected, &receipt));
        expected[32..64].copy_from_slice(&statements_digest(&[child]));
        for i in [8, 40, receipt.len() / 2, receipt.len() - 1] {
            receipt[i] ^= 1;
            assert!(!outer.verify(&expected, &receipt), "receipt byte {i}");
            receipt[i] ^= 1;
        }
        Ok(())
    }
}
