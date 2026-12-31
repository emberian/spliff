//! Optional wall times for the folded benchmark. Spans are inclusive.
//! One benchmark per process, including work run on Rayon workers.
#[cfg(feature = "folded-profile")]
use std::{
    collections::BTreeMap,
    sync::Mutex,
    time::{Duration, Instant},
};

#[cfg(feature = "folded-profile")]
static TIMES: Mutex<BTreeMap<&'static str, Duration>> = Mutex::new(BTreeMap::new());

#[cfg(feature = "folded-profile")]
pub fn take() -> BTreeMap<&'static str, Duration> {
    core::mem::take(&mut TIMES.lock().unwrap())
}

pub struct Span {
    #[cfg(feature = "folded-profile")]
    start: Instant,
    #[cfg(feature = "folded-profile")]
    name: &'static str,
}

impl Span {
    pub fn new(_name: &'static str) -> Self {
        Self {
            #[cfg(feature = "folded-profile")]
            start: Instant::now(),
            #[cfg(feature = "folded-profile")]
            name: _name,
        }
    }

    pub fn next(&mut self, name: &'static str) {
        *self = Self::new(name);
    }
}

#[cfg(feature = "folded-profile")]
impl Drop for Span {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed();
        *TIMES.lock().unwrap().entry(self.name).or_default() += elapsed;
    }
}
