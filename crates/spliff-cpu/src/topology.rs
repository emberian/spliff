//! Snapshot before the first pin. The order is also the preference order
//! for worker pools smaller than the number of available logical CPUs.
use std::sync::OnceLock;

pub(super) struct CpuTopology {
    pub order: Vec<usize>,
}

impl CpuTopology {
    pub fn get(initial: &[usize]) -> &'static Self {
        static TOPOLOGY: OnceLock<CpuTopology> = OnceLock::new();
        TOPOLOGY.get_or_init(|| Self {
            order: discover(initial),
        })
    }
}

#[cfg(target_os = "linux")]
fn discover(allowed: &[usize]) -> Vec<usize> {
    linux::rank(allowed, |cpu, name| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{name}")).ok()
    })
}

#[cfg(any(target_os = "linux", test))]
mod linux {
    use std::{cmp::Reverse, collections::BTreeSet};

    // A group's identity is its lowest *allowed* member. Don't expand
    // ranges or assume the hardware's first sibling is in the cpuset.
    fn first(list: &str, allowed: &[usize]) -> Option<usize> {
        list.trim()
            .split(',')
            .filter_map(|range| {
                let (lo, hi) = range.split_once('-').unwrap_or((range, range));
                let lo = lo.parse::<usize>().ok()?;
                let hi = hi.parse::<usize>().ok()?;
                let i = allowed.partition_point(|&cpu| cpu < lo);
                allowed.get(i).copied().filter(|&cpu| cpu <= hi)
            })
            .min()
    }

    pub(super) fn rank(
        allowed: &[usize],
        read: impl Fn(usize, &str) -> Option<String>,
    ) -> Vec<usize> {
        let mut cores = BTreeSet::new();
        let mut cpus = Vec::with_capacity(allowed.len());
        for &cpu in allowed {
            let number = |name| read(cpu, name)?.trim().parse::<usize>().ok();
            let group = |name| first(&read(cpu, name)?, allowed);
            let package =
                number("topology/physical_package_id").or_else(|| number("topology/package_id"));
            let core = number("topology/core_id");
            let seen = package.zip(core).is_some_and(|id| !cores.insert(id));
            let secondary =
                group("topology/thread_siblings_list").map_or(seen, |primary| cpu != primary);
            let capacity = number("cpu_capacity").unwrap_or(0);
            let freq = number("cpufreq/cpuinfo_max_freq").unwrap_or(0);
            let l3 = group("cache/index3/shared_cpu_list");
            let l2 = group("cache/index2/shared_cpu_list");
            cpus.push((
                secondary,
                Reverse(capacity),
                Reverse(freq),
                package,
                l3,
                l2,
                cpu,
            ));
        }
        cpus.sort_unstable();
        cpus.into_iter().map(|c| c.6).collect()
    }

    #[cfg(test)]
    #[test]
    fn sparse_mask_hybrid_caches_and_smt() {
        let allowed = [1, 2, 4, 5, 6, 8, 10, 13];
        let cpus = rank(&allowed, |cpu, name| {
            Some(
                match name {
                    "topology/thread_siblings_list" => match cpu {
                        1 => "0-1",
                        2 | 10 => "2,10",
                        5 | 13 => "5,13",
                        _ => return None,
                    },
                    "cpu_capacity" if cpu == 4 || cpu == 8 => "512",
                    "cpu_capacity" => "1024",
                    "cpufreq/cpuinfo_max_freq" if cpu == 6 => "5100000",
                    "cpufreq/cpuinfo_max_freq" => "5000000",
                    "cache/index3/shared_cpu_list" if matches!(cpu, 1 | 5 | 13) => "0-1,5,13",
                    "cache/index3/shared_cpu_list" => "2,4,6,8,10",
                    _ => return None,
                }
                .into(),
            )
        });
        assert_eq!(cpus, [6, 1, 5, 2, 4, 8, 13, 10]);
    }

    #[cfg(test)]
    #[test]
    fn package_fallback_and_missing_sysfs() {
        let mask = [2, 3, 8, 9, 1030];
        assert_eq!(rank(&mask, |_, _| None), mask);
        let cpus = rank(&mask, |cpu, path| {
            Some(match path {
                "topology/package_id" => (cpu / 8).to_string(),
                "topology/core_id" => "1".into(),
                "cpufreq/cpuinfo_max_freq" if cpu >= 8 => "5000".into(),
                _ => return None,
            })
        });
        assert_eq!(cpus, [8, 1030, 2, 9, 3]);
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn discover(_: &[usize]) -> Vec<usize> {
    use std::ffi::{c_char, c_void, CStr};
    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> i32;
    }
    let count = |name: &CStr| {
        let mut value = 0u32;
        let mut len = size_of_val(&value);
        // SAFETY: the name is nul-terminated and the size describes the
        // writable integer. No new value is supplied.
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&mut value as *mut u32).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len == size_of_val(&value) {
            value as usize
        } else {
            0
        }
    };
    let p = count(c"hw.perflevel0.physicalcpu");
    let e = count(c"hw.perflevel1.physicalcpu");
    // These are nonzero affinity tags, not logical CPU numbers.
    (1..=p + e).collect()
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn discover(_: &[usize]) -> Vec<usize> {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessAffinityMask(
            process: *mut c_void,
            allowed: *mut usize,
            system: *mut usize,
        ) -> i32;
    }
    let (mut allowed, mut system) = (0, 0);
    // SAFETY: the process pseudo-handle is valid and both outputs are pointer-sized.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) } == 0 {
        return Vec::new();
    }
    (0..64).filter(|i| allowed & (1usize << i) != 0).collect()
}
