//! Proof-local route decisions. Report only public dimensions and static
//! labels, never values, nonzero counts, or witness-dependent indices.
use super::{FusedTableEngine, PrivacyMode};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Default)]
pub(crate) struct Routes {
    id: usize,
    requested: &'static str,
    layer: usize,
    rings: usize,
}

impl Routes {
    pub(super) fn new(engine: Option<&dyn FusedTableEngine>, rings: usize) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        if !std::env::var_os("SPLIFF_FOLDED_ROUTES").is_some_and(|v| v == "1") {
            return Self::default();
        }
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            requested: engine.map_or("none", |e| e.name()),
            layer: 0,
            rings,
        }
    }

    pub(crate) fn next(self, rings: usize) -> Self {
        Self {
            layer: self.layer + 1,
            rings,
            ..self
        }
    }

    #[inline]
    pub(crate) fn event(&self, stage: &str, path: &str, reason: &str) {
        if self.id != 0 {
            self.write(&mut std::io::stderr().lock(), stage, path, reason);
        }
    }

    #[cold]
    fn write(&self, out: &mut impl Write, stage: &str, path: &str, reason: &str) {
        // A closed logging pipe must not interrupt proving.
        let _ = writeln!(
            out,
            "folded_route stage={stage} path={path} reason={reason} rings={} layer={} proof={} requested={}",
            self.rings, self.layer, self.id, self.requested
        );
    }
}

/// Keep eligibility and route diagnostics on the same branch. Engines
/// can still decline an eligible operation before its first challenge.
pub(super) fn w0_host_reason(
    b4: bool,
    tables: usize,
    privacy: PrivacyMode,
    rings: usize,
    resident: bool,
) -> Option<&'static str> {
    if privacy != PrivacyMode::ZkStructuralZeroSkip {
        Some("constant_time")
    } else if !b4 {
        Some("pm60")
    } else if tables == 0 {
        Some("empty_layout")
    } else if rings < 4096 {
        Some("small_layout")
    } else if !resident {
        Some("no_resident_digits")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w0_policy_and_labels() {
        let mode = PrivacyMode::ZkStructuralZeroSkip;
        let check = |b4, tables, rings, active| w0_host_reason(b4, tables, mode, rings, active);
        assert_eq!(check(true, 1, 4096, true), None);
        assert_eq!(check(true, 1, 4095, true), Some("small_layout"));
        assert_eq!(check(false, 1, 4096, true), Some("pm60"));
        assert_eq!(check(true, 0, 4096, true), Some("empty_layout"));
        assert_eq!(check(true, 2, 4096, true), None);
        assert_eq!(check(true, 3, 4096, true), None);
        assert_eq!(check(true, 2, 4095, true), Some("small_layout"));
        assert_eq!(check(true, 2, 4096, false), Some("no_resident_digits"));
        assert_eq!(check(true, 1, 4096, false), Some("no_resident_digits"));
        assert_eq!(
            w0_host_reason(true, 1, PrivacyMode::ZkConstantTime, 4096, false),
            Some("constant_time")
        );
    }

    #[test]
    fn independent_stages_share_proof_id() {
        let log = Routes {
            id: 7,
            requested: "example",
            layer: 0,
            rings: 1024,
        };
        let mut buf = Vec::new();
        log.write(&mut buf, "trace", "resident", "accepted");
        log.next(512)
            .write(&mut buf, "range", "host_replay", "unsupported");
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "folded_route stage=trace path=resident reason=accepted rings=1024 layer=0 proof=7 requested=example\n\
             folded_route stage=range path=host_replay reason=unsupported rings=512 layer=1 proof=7 requested=example\n"
        );
    }
}
