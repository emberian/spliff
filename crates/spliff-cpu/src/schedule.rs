//! Multiple producers, one ordered consumer. The consumer also claims work,
//! so even a one-thread Rayon pool can make progress.
use std::{
    cell::{Cell, UnsafeCell},
    sync::atomic::{
        AtomicBool, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
    },
};

struct Slot<T> {
    ready: AtomicBool,
    value: UnsafeCell<T>,
}

// SAFETY: only run accesses slots. The claim cursor grants one producer
// exclusive access, ready publishes to one consumer, and advancing reduced
// releases the slot to the next lap. No reference survives either handoff.
unsafe impl<T: Send> Sync for Slot<T> {}

struct CancelOnPanic<'a>(&'a AtomicBool);
impl Drop for CancelOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Release);
        }
    }
}

thread_local! {
    // A stream can itself use Rayon. If a nested join steals another
    // producer job, it mustn't wait for the panel suspended below it.
    static PARTICIPATING: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn run<T: Send>(
    count: usize,
    init: impl Fn() -> T,
    produce: impl Fn(usize, &mut T) + Sync,
    mut consume: impl FnMut(usize, &T) + Send,
) {
    if count == 0 {
        return;
    }
    let workers = rayon::current_num_threads().min(count);
    let slots: Vec<_> = (0..count.min(2 * workers))
        .map(|_| Slot {
            ready: AtomicBool::new(false),
            value: UnsafeCell::new(init()),
        })
        .collect();
    let next = AtomicUsize::new(0);
    let reduced = AtomicUsize::new(0);
    let cancel = AtomicBool::new(false);

    let drive = |mut consumer: Option<&mut dyn FnMut(usize, &T)>| {
        let _cancel = CancelOnPanic(&cancel);
        let nested = PARTICIPATING.replace(true);
        if nested && consumer.is_none() {
            return;
        }
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                PARTICIPATING.set(self.0);
            }
        }
        let _reset = Reset(nested);
        crate::pin_current_rayon_worker();
        let mut head = 0;
        while !cancel.load(Acquire) {
            if let Some(consume) = &mut consumer {
                while head < count {
                    let slot = &slots[head % slots.len()];
                    if !slot.ready.load(Acquire) {
                        break;
                    }
                    // SAFETY: acquire observes the sole producer's release.
                    // Only this consumer can recycle the slot.
                    consume(head, unsafe { &*slot.value.get() });
                    slot.ready.store(false, Relaxed);
                    head += 1;
                    reduced.store(head, Release);
                }
                if head == count {
                    return;
                }
            }

            let i = next.load(Relaxed);
            if i == count && consumer.is_none() {
                return;
            }
            // Never reserve a panel outside the window, even when several
            // workers race for the last free slot.
            if i == count || i >= reduced.load(Acquire).saturating_add(slots.len()) {
                std::thread::yield_now();
                continue;
            }
            if next
                .compare_exchange_weak(i, i + 1, Relaxed, Relaxed)
                .is_err()
            {
                continue;
            }
            let slot = &slots[i % slots.len()];
            // SAFETY: the successful CAS uniquely owns i. Acquiring reduced
            // above ensures the previous occupant i - window was consumed.
            produce(i, unsafe { &mut *slot.value.get() });
            slot.ready.store(true, Release);
        }
    };
    rayon::scope(|scope| {
        for _ in 1..workers {
            scope.spawn(|_| drive(None));
        }
        drive(Some(&mut consume));
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn delayed_head_allows_next_wave_but_bounds_ring() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let completed = AtomicUsize::new(0);
        let consumed = AtomicUsize::new(0);
        pool.install(|| {
            run(
                512,
                || usize::MAX,
                |i, value| {
                    assert!(i < consumed.load(Acquire) + 4);
                    if i == 0 {
                        // A lockstep scheduler can't start 2 or 3 until 0 finishes.
                        let limit = Instant::now() + Duration::from_secs(5);
                        while completed.load(Acquire) < 3 {
                            assert!(Instant::now() < limit, "waiting for the next wave");
                            std::thread::yield_now();
                        }
                    }
                    *value = i;
                    completed.fetch_add(1, Release);
                },
                |i, value| {
                    assert_eq!(*value, i);
                    assert_eq!(consumed.fetch_add(1, Release), i);
                },
            );
        });
        assert_eq!(consumed.load(Acquire), 512);
    }

    #[test]
    fn unwind_releases_waiting_workers() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for producer in [false, true] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.install(|| {
                    run(
                        1000,
                        || (),
                        |i, _| {
                            assert!(!producer || i != 2, "stream error");
                        },
                        |i, _| {
                            assert!(producer || i != 2, "consumer error");
                        },
                    )
                })
            }));
            assert!(result.is_err());
        }
    }
}
