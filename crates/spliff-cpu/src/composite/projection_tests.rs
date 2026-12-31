use super::*;

struct Device {
    cache: E4,
    owner: bool,
}

impl PanelWorker for Device {
    fn shared_engine(&self) -> Option<&dyn FusedTableEngine> {
        Some(self)
    }
    fn label(&self) -> &'static str {
        self.name()
    }
    fn run(&self, _: &Session, _: &dyn TableInputStream, _: &mut Lane<'_>) -> Result<(), String> {
        panic!("unexpected panel replay")
    }
}

impl FusedTableEngine for Device {
    fn name(&self) -> &'static str {
        "projection-test"
    }
    fn project_cached_i16(
        &self,
        name: &str,
        first: usize,
        cols: usize,
        r: &[E4],
    ) -> Result<Vec<E4>, ProveError> {
        assert!(self.owner, "queried a device that did not run generation");
        assert_eq!((name, cols, r), ("layer", 2, [E4::ONE].as_slice()));
        match first {
            0 => Ok(vec![self.cache; cols]),
            1 => Err(ProveError::Unsupported),
            2 => Err(ProveError::InvalidRow),
            _ => Ok(vec![]),
        }
    }
    fn project_i16(&self, w: &[i16], r: &[E4]) -> Result<Vec<E4>, ProveError> {
        assert_eq!(r, [E4::ONE]);
        match w[0] {
            1 if !self.owner => Err(ProveError::Unsupported),
            2 if !self.owner => Err(ProveError::InvalidRow),
            3 => Ok(vec![]),
            _ => Ok(vec![self.cache; w.len()]),
        }
    }
    fn dominance_raw(
        &self,
        raw: &[i64],
        shifts: &[u8],
        winner: usize,
        score: i32,
    ) -> Result<Vec<i64>, ProveError> {
        assert_eq!(raw, [0, 4, 2]);
        assert_eq!(shifts, [1, 1, 1]);
        assert_eq!((winner, score), (1, 2));
        if self.owner {
            Ok(vec![2, 2])
        } else {
            Err(ProveError::Unsupported)
        }
    }
    fn prove_table_fused(
        &self,
        _: u16,
        _: &TableSpec,
        _: &dyn TableInputStream,
        _: &[u8; 32],
        _: PrivacyMode,
    ) -> FoldedTableState {
        panic!("unexpected trace session")
    }
}

#[test]
fn only_the_forward_owner_can_answer_cache_queries() {
    let mut e = CompositeEngine::new(0);
    e.add(
        Device {
            cache: E4::ZERO,
            owner: false,
        },
        Duration::from_millis(1),
    );
    let lookup = |e: &CompositeEngine, first| e.project_cached_i16("layer", first, 2, &[E4::ONE]);
    assert!(matches!(lookup(&e, 0), Err(ProveError::Unsupported)));
    let device = Arc::new(Device {
        cache: E4::ONE,
        owner: true,
    });
    e.add_model_worker(device.clone(), Duration::from_millis(2));
    // A resident session can request a projection under the scheduler lock.
    let _guard = e.history.lock().unwrap();
    assert_eq!(lookup(&e, 0).unwrap(), [device.cache; 2]);
    assert!(matches!(lookup(&e, 1), Err(ProveError::Unsupported)));
    assert!(matches!(lookup(&e, 2), Err(ProveError::InvalidRow)));
    assert!(matches!(lookup(&e, 3), Err(ProveError::Layout)));
}

#[test]
fn stateless_projections_retry_only_declines() {
    let mut e = CompositeEngine::new(0);
    e.add(
        Device {
            cache: E4::ONE,
            owner: true,
        },
        Duration::from_millis(2),
    );
    e.add(
        Device {
            cache: E4::ZERO,
            owner: false,
        },
        Duration::from_millis(1),
    );
    let _guard = e.history.lock().unwrap();
    let project = |x| e.project_i16(&[x, -7], &[E4::ONE]);
    assert_eq!(project(0).unwrap(), [E4::ZERO; 2]);
    assert_eq!(project(1).unwrap(), [E4::ONE; 2]);
    assert!(matches!(project(2), Err(ProveError::InvalidRow)));
    assert!(matches!(project(3), Err(ProveError::Layout)));
    assert_eq!(e.dominance_raw(&[0, 4, 2], &[1; 3], 1, 2).unwrap(), [2, 2]);
}
