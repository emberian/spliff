//! Best-effort worker placement. Never persistently pin a serial caller.
#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
use crate::topology::CpuTopology;
use std::{
    cell::{Cell, OnceCell},
    sync::OnceLock,
};

/// Request placement for this Rayon worker once. A serial caller is unaffected.
pub fn pin_current_rayon_worker() {
    if let Some(index) = rayon::current_thread_index() {
        worker(index);
    }
}

/// Place all workers of the current Rayon pool (the global pool when
/// called outside Rayon). Placement persists for the lifetime of the workers.
pub fn pin_rayon_pool() {
    static GLOBAL: OnceLock<()> = OnceLock::new();
    thread_local! {
        static BROADCAST: Cell<bool> = const { Cell::new(false) };
    }
    let place_pool = || {
        rayon::broadcast(|ctx| {
            worker(ctx.index());
            BROADCAST.set(true);
        });
    };
    if rayon::current_thread_index().is_none() {
        GLOBAL.get_or_init(place_pool);
    } else if !BROADCAST.get() {
        // A worker may belong to a private pool. It must never wait on
        // GLOBAL while the initializing thread is waiting for this worker.
        place_pool();
    }
}

// Composite workers are scoped OS threads with their own explicit indices.
// A failed request is also final, so failures never turn into per-panel calls.
pub(super) fn worker(index: usize) {
    thread_local! {
        static PLACED: OnceCell<()> = const { OnceCell::new() };
    }
    PLACED.with(|placed| {
        placed.get_or_init(|| place(index));
    });
}

#[cfg(target_os = "linux")]
pub(super) fn allowed() -> Vec<usize> {
    extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, set: *mut usize) -> i32;
    }
    let mut words = vec![0usize; 128 / size_of::<usize>()];
    loop {
        // SAFETY: pid zero is this thread, and size is the actual writable
        // byte length. Kernels with large CPU masks require a larger buffer.
        if unsafe { sched_getaffinity(0, size_of_val(&words[..]), words.as_mut_ptr()) } == 0 {
            break;
        }
        if std::io::Error::last_os_error().raw_os_error() != Some(22) || words.len() >= 16384 {
            return Vec::new();
        }
        words.resize(2 * words.len(), 0);
    }
    let mut cpus = Vec::new();
    for (i, mut word) in words.into_iter().enumerate() {
        while word != 0 {
            cpus.push(i * usize::BITS as usize + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
    cpus
}

#[cfg(target_os = "linux")]
fn place(index: usize) {
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, set: *const usize) -> i32;
    }
    // A custom pool may restrict workers further than the first pool.
    // Never widen a mask or undo a caller's explicit placement.
    let mask = allowed();
    if mask.len() <= 1 {
        return;
    }
    let order = &CpuTopology::get().order;
    let cpu =
        if order.len() == mask.len() && order.iter().all(|cpu| mask.binary_search(cpu).is_ok()) {
            order[index % order.len()]
        } else {
            // A sibling can be the only allowed thread of a fast core.
            // Recompute primary representatives for this pool's mask.
            crate::topology::for_mask(&mask).order[index % mask.len()]
        };
    let bits = usize::BITS as usize;
    let mut one = vec![0usize; cpu / bits + 1];
    one[cpu / bits] = 1 << (cpu % bits);
    // SAFETY: pid zero affects only this thread. The singleton mask is
    // a native-word array and the kernel zero-extends short masks.
    unsafe {
        sched_setaffinity(0, size_of_val(&one[..]), one.as_ptr());
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn place(index: usize) {
    use std::ffi::c_void;
    const QOS_CLASS_USER_INITIATED: u32 = 0x19;
    const THREAD_AFFINITY_POLICY: i32 = 4;
    extern "C" {
        fn pthread_set_qos_class_self_np(class: u32, priority: i32) -> i32;
        fn pthread_self() -> *mut c_void;
        fn pthread_mach_thread_np(thread: *mut c_void) -> u32;
        fn thread_policy_set(thread: u32, flavor: i32, policy: *mut i32, count: u32) -> i32;
    }
    // One tag per physical slot. Oversubscribed workers share that
    // slot's tag, while a missing perflevel still allows the QoS request.
    let tags = &CpuTopology::get().order;
    let mut tag = index.checked_rem(tags.len()).map_or(index + 1, |i| tags[i]) as i32;
    // SAFETY: pthread_mach_thread_np borrows this thread's port. The policy
    // is one integer. Some kernels ignore or reject this cache sharing hint.
    unsafe {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
        let thread = pthread_mach_thread_np(pthread_self());
        thread_policy_set(thread, THREAD_AFFINITY_POLICY, &mut tag, 1);
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn place(index: usize) {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadIdealProcessor(thread: *mut c_void, cpu: u32) -> u32;
    }
    // The OS topology is cached, but each worker can have its own
    // primary processor group and a more restrictive affinity mask.
    let order = crate::topology::discover().order;
    if let Some(i) = index.checked_rem(order.len()) {
        // SAFETY: the pseudo-handle names this thread, within its primary group.
        unsafe {
            SetThreadIdealProcessor(GetCurrentThread(), order[i] as u32);
        }
    }
}

#[cfg(not(any(
    target_os = "linux",
    all(target_os = "macos", target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
)))]
fn place(_: usize) {}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn engine_init_places_each_pool_before_panel_work() {
    use crate::{composite::CompositeEngine, CpuEngine};
    let original = allowed();
    pin_current_rayon_worker();
    assert_eq!(allowed(), original);
    let order = &CpuTopology::get().order;
    if order.is_empty() {
        return;
    }
    let check = |ctx: rayon::BroadcastContext<'_>| {
        let mask = allowed();
        assert_eq!(mask, [order[ctx.index() % order.len()]]);
        pin_current_rayon_worker();
        assert_eq!(allowed(), mask);
    };
    let _engine = CpuEngine::new();
    rayon::broadcast(check);
    // A private pool must not consume the global once flag or vice versa.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| CompositeEngine::new(0));
    pool.broadcast(check);
    pool.broadcast(|_| pin_rayon_pool());
    assert_eq!(allowed(), original);
}
