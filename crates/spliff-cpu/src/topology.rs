//! Snapshot before the first pin. The order is also the preference order
//! for worker pools smaller than the number of available logical CPUs.
use std::sync::OnceLock;

#[derive(Default)]
pub(super) struct CpuTopology {
    pub order: Vec<usize>,
    physical: usize,
    performance: usize,
}

impl CpuTopology {
    pub fn get() -> &'static Self {
        static TOPOLOGY: OnceLock<CpuTopology> = OnceLock::new();
        TOPOLOGY.get_or_init(|| {
            let mut topology = discover();
            if topology.order.is_empty() {
                topology.physical = std::thread::available_parallelism().map_or(1, usize::from);
                topology.performance = topology.physical;
            }
            topology
        })
    }
}

/// Number of physical cores in the initial CPU mask, counting each SMT
/// group once. Falls back to available parallelism without topology data.
pub fn physical_core_count() -> usize {
    CpuTopology::get().physical
}

/// Number of physical cores in the fastest reported class. Homogeneous
/// machines and systems without class information count all physical cores.
pub fn performance_core_count() -> usize {
    CpuTopology::get().performance
}

#[cfg(not(any(
    target_os = "linux",
    all(target_os = "macos", target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
)))]
fn discover() -> CpuTopology {
    CpuTopology::default()
}

#[cfg(target_os = "linux")]
fn discover() -> CpuTopology {
    for_mask(&crate::affinity::allowed())
}

#[cfg(target_os = "linux")]
pub(super) fn for_mask(mask: &[usize]) -> CpuTopology {
    linux::rank(mask, |cpu, name| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{name}")).ok()
    })
}

#[cfg(any(target_os = "linux", test))]
mod linux {
    use super::CpuTopology;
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
    ) -> CpuTopology {
        let mut cores = BTreeSet::new();
        let mut cpus = Vec::with_capacity(allowed.len());
        for &cpu in allowed {
            let number = |name| read(cpu, name)?.trim().parse::<usize>().ok();
            let group = |name| first(&read(cpu, name)?, allowed);
            let package =
                number("topology/physical_package_id").or_else(|| number("topology/package_id"));
            let core = number("topology/core_id");
            let seen = package.zip(core).is_some_and(|id| !cores.insert(id));
            let secondary = group("topology/thread_siblings_list")
                .or_else(|| group("topology/core_cpus_list"))
                .map_or(seen, |primary| cpu != primary);
            let capacity = number("cpu_capacity").unwrap_or(0);
            // Base clocks can separate Intel P/E cores even when turbo
            // limits overlap. AMD exposes a per-core maximum on Zen 5/5c.
            let base = number("cpufreq/base_frequency").unwrap_or(0);
            let freq = number("cpufreq/amd_pstate_max_freq")
                .or_else(|| number("cpufreq/cpuinfo_max_freq"))
                .unwrap_or(0);
            let l3 = group("cache/index3/shared_cpu_list");
            let l2 = group("cache/index2/shared_cpu_list");
            cpus.push((
                secondary,
                Reverse(capacity),
                Reverse(base),
                Reverse(freq),
                package,
                l3,
                l2,
                cpu,
            ));
        }
        // A missing capacity or base clock must not demote a physical
        // core ahead of the next usable signal (e.g. maximum frequency).
        if cpus.iter().any(|c| c.1 == Reverse(0)) {
            for c in &mut cpus {
                c.1 = Reverse(0);
            }
        }
        if cpus.iter().any(|c| c.2 == Reverse(0)) {
            for c in &mut cpus {
                c.2 = Reverse(0);
            }
        }
        cpus.sort_unstable();
        let physical = cpus.partition_point(|c| !c.0);
        let primary = &cpus[..physical];
        let performance = primary.first().map_or(0, |best| {
            let by_capacity = primary.partition_point(|c| c.1 == best.1);
            if by_capacity < physical {
                by_capacity
            } else if primary.last().unwrap().2 != best.2 {
                primary.partition_point(|c| c.2 == best.2)
            } else {
                primary.partition_point(|c| c.3 == best.3)
            }
        });
        CpuTopology {
            order: cpus.into_iter().map(|c| c.7).collect(),
            physical,
            performance,
        }
    }

    #[test]
    fn intel_hybrid_single_threaded_efficiency_cores() {
        // Eight P cores with adjacent siblings and eight single-threaded E cores.
        let mask: Vec<_> = (0..24).collect();
        let cpus = rank(&mask, |cpu, path| {
            Some(match path {
                "topology/core_cpus_list" if cpu < 16 => format!("{}-{}", cpu & !1, cpu | 1),
                "topology/core_cpus_list" => cpu.to_string(),
                "cpu_capacity" if cpu != 0 => "1024".into(),
                "cpufreq/cpuinfo_max_freq" if cpu < 16 => "5100000".into(),
                "cpufreq/cpuinfo_max_freq" => "3800000".into(),
                _ => return None,
            })
        });
        assert_eq!((cpus.physical, cpus.performance), (16, 8));
        assert_eq!(
            cpus.order,
            [
                0, 2, 4, 6, 8, 10, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23, 1, 3, 5, 7, 9, 11, 13,
                15
            ]
        );
    }

    #[test]
    fn zen_hybrid_both_classes_have_smt() {
        // Four fast cores, eight compact. One fast core only has its
        // second thread in this pool. IDs need not follow clock order.
        let mask: Vec<_> = (0..24).filter(|&i| i != 8).collect();
        let cpus = rank(&mask, |cpu, path| {
            Some(match path {
                "topology/thread_siblings_list" => format!("{},{}", cpu % 12, cpu % 12 + 12),
                "cpufreq/amd_pstate_max_freq" if cpu % 12 >= 8 => "5100000".into(),
                "cpufreq/amd_pstate_max_freq" => "3300000".into(),
                _ => return None,
            })
        });
        assert_eq!((cpus.physical, cpus.performance), (12, 4));
        assert_eq!(
            cpus.order,
            [9, 10, 11, 20, 0, 1, 2, 3, 4, 5, 6, 7, 21, 22, 23, 12, 13, 14, 15, 16, 17, 18, 19]
        );
    }

    #[test]
    fn hybrid_clocks_keep_physical_cores_ahead_of_smt() {
        let mask = [0, 1, 2, 3, 4, 5];
        for field in ["cpufreq/base_frequency", "cpufreq/amd_pstate_max_freq"] {
            let topology = rank(&mask, |cpu, name| {
                Some(match name {
                    "topology/thread_siblings_list" => format!("{},{}", cpu % 3, cpu % 3 + 3),
                    "cpufreq/cpuinfo_max_freq" => "5000000".into(),
                    path if path == field && cpu % 3 == 0 => "2500000".into(),
                    path if path == field => "3300000".into(),
                    _ => return None,
                })
            });
            assert_eq!(topology.order, [1, 2, 0, 4, 5, 3]);
            assert_eq!((topology.physical, topology.performance), (3, 2));
        }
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
        assert_eq!(cpus.order, [6, 1, 5, 2, 4, 8, 13, 10]);
        assert_eq!((cpus.physical, cpus.performance), (6, 4));
    }

    #[cfg(test)]
    #[test]
    fn package_fallback_and_missing_sysfs() {
        let mask = [2, 3, 8, 9, 1030];
        let unknown = rank(&mask, |_, _| None);
        assert_eq!(unknown.order, mask);
        assert_eq!((unknown.physical, unknown.performance), (5, 5));
        let cpus = rank(&mask, |cpu, path| {
            Some(match path {
                "topology/package_id" => (cpu / 8).to_string(),
                "topology/core_id" => "1".into(),
                "cpufreq/cpuinfo_max_freq" if cpu >= 8 => "5000".into(),
                _ => return None,
            })
        });
        assert_eq!(cpus.order, [8, 1030, 2, 9, 3]);
        assert_eq!((cpus.physical, cpus.performance), (3, 2));
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn discover() -> CpuTopology {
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
    let physical = count(c"hw.physicalcpu").max(p + e);
    CpuTopology {
        // Mach uses nonzero affinity tags, independent of CPU numbers.
        order: (1..=physical).collect(),
        physical,
        performance: if p == 0 { physical } else { p },
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(super) use windows::discover;

#[cfg(any(all(windows, target_arch = "x86_64"), test))]
mod windows {
    use super::CpuTopology;
    use std::cmp::Reverse;

    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX for RelationProcessorCore,
    // including its single GROUP_AFFINITY. The record size controls the
    // stride even if a future Windows version extends the structure.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct GroupAffinity {
        mask: u64,
        group: u16,
        reserved: [u16; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Core {
        relationship: u32,
        size: u32,
        flags: u8,
        efficiency_class: u8,
        reserved: [u8; 20],
        group_count: u16,
        affinity: GroupAffinity,
    }

    fn rank(allowed: GroupAffinity, cores: &[Core]) -> CpuTopology {
        let mut remaining = allowed.mask;
        let mut cpus = Vec::new();
        for core in cores {
            if core.affinity.group != allowed.group {
                continue;
            }
            let mut mask = core.affinity.mask & remaining;
            remaining &= !mask;
            let primary = mask.trailing_zeros();
            while mask != 0 {
                let cpu = mask.trailing_zeros();
                cpus.push((cpu != primary, Reverse(core.efficiency_class), cpu as usize));
                mask &= mask - 1;
            }
        }
        // If the query failed or missed CPUs, retain the allowed IDs.
        while remaining != 0 {
            cpus.push((false, Reverse(0), remaining.trailing_zeros() as usize));
            remaining &= remaining - 1;
        }
        cpus.sort_unstable();
        let physical = cpus.partition_point(|c| !c.0);
        let performance = cpus[..physical].partition_point(|c| c.1 == cpus[0].1);
        CpuTopology {
            order: cpus.into_iter().map(|c| c.2).collect(),
            physical,
            performance,
        }
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    pub(crate) fn discover() -> CpuTopology {
        use std::{ffi::c_void, ptr, sync::OnceLock};
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn GetThreadGroupAffinity(thread: *mut c_void, affinity: *mut GroupAffinity) -> i32;
            fn GetLogicalProcessorInformationEx(
                relationship: u32,
                buffer: *mut c_void,
                length: *mut u32,
            ) -> i32;
        }
        const PROCESSOR_CORE: u32 = 0;
        const INSUFFICIENT_BUFFER: i32 = 122;
        let mut allowed = GroupAffinity::default();
        // SAFETY: a current-thread pseudo-handle and writable GROUP_AFFINITY.
        // This includes the process restriction and identifies the primary
        // group for SetThreadIdealProcessor, even on hosts with >64 CPUs.
        if unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut allowed) } == 0 {
            return CpuTopology::default();
        }
        static CORES: OnceLock<Vec<Core>> = OnceLock::new();
        let cores = CORES.get_or_init(|| {
            let mut len = 0;
            // SAFETY: a null buffer and a zero input length request the size.
            unsafe { GetLogicalProcessorInformationEx(PROCESSOR_CORE, ptr::null_mut(), &mut len) };
            if std::io::Error::last_os_error().raw_os_error() != Some(INSUFFICIENT_BUFFER) {
                return Vec::new();
            }
            let mut buf = vec![0u64; (len as usize).div_ceil(8)];
            let ptr = buf.as_mut_ptr().cast();
            // SAFETY: the aligned buffer holds at least len writable bytes.
            if unsafe { GetLogicalProcessorInformationEx(PROCESSOR_CORE, ptr, &mut len) } == 0 {
                return Vec::new();
            }
            let mut cores = Vec::new();
            let mut offset = 0;
            while offset + size_of::<Core>() <= len as usize {
                // SAFETY: a complete record prefix remains. All fields are
                // integers, and no record alignment is assumed.
                let core = unsafe { ptr.byte_add(offset).cast::<Core>().read_unaligned() };
                let size = core.size as usize;
                if size < size_of::<Core>() || offset + size > len as usize {
                    break;
                }
                if core.relationship == PROCESSOR_CORE && core.group_count == 1 {
                    cores.push(core);
                }
                offset += size;
            }
            cores
        });
        rank(allowed, cores)
    }

    #[test]
    fn hybrid_and_masked_siblings_stay_in_the_primary_group() {
        assert_eq!(size_of::<Core>(), 48);
        let core = |group, mask, efficiency_class| Core {
            affinity: GroupAffinity {
                group,
                mask,
                ..Default::default()
            },
            efficiency_class,
            ..Default::default()
        };
        let cores = [
            core(0, 0xff, 5),
            core(1, 0b0000_0001, 0),
            core(1, 0b0000_0110, 1),
            core(1, 0b0001_1000, 1),
            core(1, 0b0010_0000, 0),
            core(1, 0b1100_0000, 1),
        ];
        // Only the second thread of the last core is allowed.
        let allowed = GroupAffinity {
            group: 1,
            mask: 0xbf,
            ..Default::default()
        };
        let topology = rank(allowed, &cores);
        assert_eq!(topology.order, [1, 3, 7, 0, 5, 2, 4]);
        assert_eq!((topology.physical, topology.performance), (5, 3));
        assert_eq!(rank(allowed, &[]).order, [0, 1, 2, 3, 4, 5, 7]);
    }
}
