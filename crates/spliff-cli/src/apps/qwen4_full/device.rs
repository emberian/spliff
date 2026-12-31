//! Keep the forward device alive for the whole proof, including when
//! a composite delegates some of the proof to other workers.
use super::{Duration, FusedTableEngine, Result};
use spliff_cpu::composite::{CompositeEngine, PanelWorker};
use std::sync::Arc;

pub(super) struct Route<T> {
    device: Arc<T>,
    fleet: Option<CompositeEngine>,
}

impl<T: PanelWorker + FusedTableEngine + 'static> Route<T> {
    pub fn new(device: T, engine: &str, initial_ms: u64) -> Result<Self> {
        let device = Arc::new(device);
        let fleet = if engine.starts_with("cpu+") {
            let mut fleet = if let Some(n) = std::env::var_os("SPLIFF_CPU_WORKERS") {
                let workers = n
                    .to_string_lossy()
                    .parse::<usize>()
                    .map_err(|_| "invalid SPLIFF_CPU_WORKERS")?;
                if !(1..=std::thread::available_parallelism().map_or(1, usize::from))
                    .contains(&workers)
                {
                    return Err("SPLIFF_CPU_WORKERS out of range".into());
                }
                CompositeEngine::new(workers)
            } else {
                CompositeEngine::for_host(1)
            };
            fleet.add_model_worker(device.clone(), Duration::from_millis(initial_ms));
            Some(fleet)
        } else {
            None
        };
        Ok(Self { device, fleet })
    }

    pub fn forward(&self) -> &T {
        &self.device
    }

    pub fn proof(&self) -> &dyn FusedTableEngine {
        match &self.fleet {
            Some(fleet) => fleet,
            None => self.forward(),
        }
    }
}
