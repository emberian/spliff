//! Best-effort worker placement. Never persistently pin a serial caller.
#[cfg(any(
    target_os = "linux",
    all(target_os = "macos", target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]
use crate::topology::CpuTopology;
use std::cell::OnceCell;

pub(super) fn current() {
    if let Some(index) = rayon::current_thread_index() {
        worker(index);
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
fn allowed() -> Vec<usize> {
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
    let order = &CpuTopology::get(&mask).order;
    let eligible = || {
        order
            .iter()
            .copied()
            .filter(|cpu| mask.binary_search(cpu).is_ok())
    };
    let Some(rank) = index.checked_rem(eligible().count()) else {
        return;
    };
    let cpu = eligible().nth(rank).unwrap();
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
    let tags = &CpuTopology::get(&[]).order;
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
    if let Some(&cpu) = CpuTopology::get(&[]).order.get(index) {
        // SAFETY: the pseudo-handle names this thread, within its primary group.
        unsafe {
            SetThreadIdealProcessor(GetCurrentThread(), cpu as u32);
        }
    }
}

#[cfg(not(any(
    target_os = "linux",
    all(target_os = "macos", target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
)))]
fn place(_: usize) {}
