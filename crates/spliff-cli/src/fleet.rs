//! Device selection shared by the CLI and paired benchmark.
use spliff_cpu::{composite::CompositeEngine, CpuEngine};
use spliff_prover::FusedTableEngine;
use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::time::Duration;

#[cfg(target_family = "wasm")]
pub fn capabilities() -> String {
    CpuEngine::new().name().to_owned()
}

// Report usable backends. In particular, a driver library alone does not
// imply that the GPU can run the kernels this binary was built with.
#[cfg(not(target_family = "wasm"))]
pub fn capabilities() -> String {
    let cpu = CpuEngine::new().name().trim_start_matches("spliff-cpu-");
    let threads = rayon::current_num_threads();
    let status = |name| match Fleet::open(name) {
        Ok(_) => "ready".to_owned(),
        Err(e) => format!("unavailable ({e})"),
    };
    let cuda = status("cuda");
    let metal = status("metal");
    let vulkan = match spliff_vulkan::VulkanRdnaEngine::available_devices() {
        Err(e) => format!("unavailable ({e})"),
        Ok(adapters) if adapters.is_empty() => "none compatible".into(),
        Ok(adapters) => adapters
            .into_iter()
            .map(|d| {
                if d.discrete {
                    format!("{} (discrete)", d.name)
                } else {
                    d.name
                }
            })
            .collect::<Vec<_>>()
            .join(", "),
    };
    // Starting the XDNA worker compiles a program and can take minutes.
    // For info, identify the driver behind the device the worker would open.
    let xdna = if cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && std::path::Path::new("/dev/accel/accel0").exists()
        && std::fs::read_link("/sys/class/accel/accel0/device/driver")
            .is_ok_and(|p| p.ends_with("amdxdna"))
    {
        "amdxdna on accel0 (runtime untested)"
    } else {
        "not detected"
    };
    format!(
        "  CPU ISA          {} · {} · {threads} threads
  CUDA GPU         {cuda}
  Metal 4 GPU      {metal}
  Vulkan adapters  {vulkan}
  AMD XDNA 2 NPU   {xdna}",
        std::env::consts::ARCH,
        cpu.to_ascii_uppercase()
    )
}

enum Engine {
    Native(Box<dyn FusedTableEngine>),
    Shared(CompositeEngine),
}
pub struct Fleet {
    engine: Engine,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub xdna: Option<spliff_cpu::xdna2::Xdna2>,
}
impl Fleet {
    pub fn validate(name: &str) -> Result<(), String> {
        Self::devices(name).map(|_| ())
    }

    fn devices(name: &str) -> Result<[bool; 5], String> {
        let mut selected = [false; 5];
        if matches!(name, "auto" | "composite") {
            return Ok(selected);
        }
        for d in name.split('+') {
            let [cpu, cuda, metal, vulkan, xdna] = &mut selected;
            let device = match d {
                "cpu" => cpu,
                "cuda" => cuda,
                "metal" => metal,
                "vulkan" => vulkan,
                "xdna2" => xdna,
                _ => return Err(format!("invalid device {d}")),
            };
            if std::mem::replace(device, true) {
                return Err(format!("invalid or repeated device {d}"));
            }
        }
        Ok(selected)
    }
    #[cfg(target_family = "wasm")]
    pub fn open(name: &str) -> Result<Self, String> {
        let engine = match name {
            "cpu" | "auto" => Engine::Native(Box::new(CpuEngine::new())),
            "composite" => Engine::Shared(CompositeEngine::new(1)),
            _ => return Err("only the CPU backend is available on WebAssembly".into()),
        };
        Ok(Self { engine })
    }
    #[cfg(not(target_family = "wasm"))]
    pub fn open(name: &str) -> Result<Self, String> {
        let [cpu, use_cuda, use_metal, use_vulkan, use_xdna] = Self::devices(name)?;
        if name == "auto" {
            for device in ["cuda", "metal", "vulkan"] {
                if let Ok(fleet) = Self::open(device) {
                    return Ok(fleet);
                }
            }
            return Self::open("cpu");
        }
        let single: Option<Box<dyn FusedTableEngine>> = match name {
            "cpu" => Some(Box::new(CpuEngine::new())),
            "metal" => Some(Box::new(spliff_metal::MetalAmxEngine::try_new()?)),
            "cuda" => Some(Box::new(spliff_cuda::CudaAmpereEngine::try_new()?)),
            "vulkan" => Some(Box::new(spliff_vulkan::VulkanRdnaEngine::try_new()?)),
            _ => None,
        };
        if let Some(backend) = single {
            return Ok(Self {
                engine: Engine::Native(backend),
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                xdna: None,
            });
        }
        let auto = name == "composite";
        // Automatic composites use at most one GPU backend. Explicit selections
        // fail at initialization if the requested driver is unavailable.
        let cuda = if use_cuda {
            Some(spliff_cuda::CudaAmpereEngine::try_new()?)
        } else if auto && !cfg!(target_os = "macos") {
            spliff_cuda::CudaAmpereEngine::try_new().ok()
        } else {
            None
        };
        let vulkan = if use_vulkan {
            Some(spliff_vulkan::VulkanRdnaEngine::try_new()?)
        } else if auto && cuda.is_none() && !cfg!(target_os = "macos") {
            spliff_vulkan::VulkanRdnaEngine::try_new().ok()
        } else {
            None
        };
        let metal = if use_metal {
            Some(spliff_metal::MetalAmxEngine::try_new()?)
        } else if auto && cfg!(target_os = "macos") {
            spliff_metal::MetalAmxEngine::try_new()
                .inspect_err(|e| eprintln!("Metal unavailable ({e})"))
                .ok()
        } else {
            None
        };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let xdna =
            if use_xdna || (auto && std::path::Path::new("/dev/accel/accel0").exists()) {
                match spliff_cpu::xdna2::Xdna2::try_new() {
                    Ok(d) => Some(d),
                    Err(e) if auto => {
                        eprintln!("XDNA unavailable ({e})");
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let npu = xdna.is_some();
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let npu = if use_xdna {
            return Err("XDNA requires Linux x86-64".into());
        } else {
            false
        };
        let feeders = usize::from(cuda.is_some())
            + usize::from(vulkan.is_some())
            + usize::from(metal.is_some())
            + usize::from(npu);
        let mut engine = if !auto && !cpu {
            CompositeEngine::new(0)
        } else if let Some(v) = std::env::var_os("SPLIFF_CPU_WORKERS") {
            let n = v
                .to_string_lossy()
                .parse::<usize>()
                .map_err(|_| "invalid SPLIFF_CPU_WORKERS")?;
            if !(1..=std::thread::available_parallelism().map_or(1, usize::from)).contains(&n) {
                return Err("SPLIFF_CPU_WORKERS out of range".into());
            }
            CompositeEngine::new(n)
        } else {
            CompositeEngine::for_host(feeders)
        };
        if let Some(g) = cuda {
            engine.add(g, Duration::from_millis(1));
        }
        if let Some(g) = vulkan {
            engine.add(g, Duration::from_millis(3));
        }
        #[cfg(target_os = "macos")]
        if let Some(g) = metal {
            engine.add(g, Duration::from_millis(4));
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(d) = &xdna {
            engine.add(d.clone(), Duration::from_millis(45));
        }
        Ok(Self {
            engine: Engine::Shared(engine),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            xdna,
        })
    }
    pub fn backend(&self) -> &dyn FusedTableEngine {
        match &self.engine {
            Engine::Native(x) => &**x,
            Engine::Shared(x) => x,
        }
    }
    pub fn into_backend(self) -> Box<dyn FusedTableEngine> {
        match self.engine {
            Engine::Native(x) => x,
            Engine::Shared(x) => Box::new(x),
        }
    }
    pub fn counts(&self) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        if let Engine::Shared(engine) = &self.engine {
            for s in engine.last_stats() {
                *counts.entry(s.device).or_default() += s.panels;
            }
        }
        counts
    }
}
