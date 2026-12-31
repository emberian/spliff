//! Opt-in resident kernel measurements. Reuse event pairs after the existing
//! readback fence, without inserting a synchronization between kernels.
use super::*;
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Profile {
    events: Vec<[Event; 2]>,
    pending: Vec<&'static str>,
    totals: BTreeMap<&'static str, (usize, f64)>,
}

impl Profile {
    pub(super) fn start(
        &mut self,
        d: &mut Driver,
        stream: Stream,
        name: &'static str,
    ) -> Result<()> {
        let i = self.pending.len();
        if i == self.events.len() {
            self.events.push([d.event()?, d.event()?]);
        }
        d.record(self.events[i][0], stream)?;
        self.pending.push(name);
        Ok(())
    }

    pub(super) fn end(&self, d: &Driver, stream: Stream) -> Result<()> {
        d.record(self.events[self.pending.len() - 1][1], stream)
    }
}

impl Session {
    pub(super) fn start_interval(&mut self, name: &'static str) -> Result<()> {
        if let Some(p) = &mut self.profile {
            p.start(&mut self.d, self.compute, name)?;
        }
        Ok(())
    }

    pub(super) fn end_interval(&self) -> Result<()> {
        if let Some(p) = &self.profile {
            p.end(&self.d, self.compute)?;
        }
        Ok(())
    }

    pub(super) fn collect_intervals(&mut self) -> Result<()> {
        if let Some(p) = &mut self.profile {
            // At this fence each HtoD copy and all compute work that
            // depended on it have completed. Count only overlap with
            // actual earlier trace, packing, row-copy and Gram intervals.
            for (i, name) in p.pending.iter().enumerate() {
                if *name != "trace_upload" {
                    continue;
                }
                let [start, end] = p.events[i];
                let duration = self.d.elapsed(start, end)?;
                let mut overlap = 0.;
                for (op, &[a, b]) in p.pending[..i].iter().zip(&p.events[..i]).rev() {
                    if *op != "trace_upload" {
                        let lo = self.d.elapsed(start, a)?.max(0.);
                        let hi = self.d.elapsed(start, b)?.min(duration);
                        if hi <= 0. {
                            break;
                        }
                        overlap += (hi - lo).max(0.);
                    }
                }
                let total = p.totals.entry("trace_upload_overlap").or_default();
                total.0 += usize::from(overlap > 0.);
                total.1 += overlap;
            }
            for (name, &[a, b]) in p.pending.drain(..).zip(&p.events) {
                let total = p.totals.entry(name).or_default();
                total.0 += 1;
                let ms = self.d.elapsed(a, b)?;
                total.1 += ms;
                match name {
                    "splf_project" | "splf_gram_u64" => self.times.gram_bin1_ms += ms,
                    "splf_z" => self.times.fold_ms += ms,
                    "b4_commit" => self.times.b4_ms += ms,
                    _ => {}
                }
            }
        }
        Ok(())
    }

    // A detached contraction or range pass reports its own traffic.
    // Preserve the resident event times for last_times() afterwards.
    pub(super) fn finish_phase(&mut self, phase: &str, mut prior: KernelTimes) {
        self.report_intervals(phase);
        prior.upload_bytes += self.times.upload_bytes;
        prior.download_bytes += self.times.download_bytes;
        prior.stream_syncs += self.times.stream_syncs;
        prior.event_syncs += self.times.event_syncs;
        self.times = prior;
    }

    pub(super) fn report_intervals(&mut self, phase: &str) {
        if let Some(p) = &mut self.profile {
            for (name, (calls, ms)) in std::mem::take(&mut p.totals) {
                eprintln!("cuda {phase} {name} calls={calls} ms={ms:.6}");
            }
            let t = self.times;
            eprintln!("cuda {phase} trace_ms={:.6} gram_bin1_ms={:.6} b4_commit_ms={:.6} fold_ms={:.6} upload_bytes={} download_bytes={} stream_syncs={} event_syncs={}", t.trace_ms, t.gram_bin1_ms, t.b4_ms, t.fold_ms, t.upload_bytes, t.download_bytes, t.stream_syncs, t.event_syncs);
        }
    }
}
