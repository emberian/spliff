#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Isa {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Alder,
    #[cfg(target_arch = "x86_64")]
    Zen,
}

impl Isa {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if Self::zen() {
            return Self::Zen;
        }
        #[cfg(target_arch = "x86_64")]
        if Self::alder() {
            return Self::Alder;
        }
        #[cfg(target_arch = "x86_64")]
        if Self::avx2() {
            return Self::Avx2;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self::Neon;
        }
        Self::Scalar
    }
    #[cfg(target_arch = "x86_64")]
    pub fn zen() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512ifma")
            && is_x86_feature_detected!("avx512vpopcntdq")
            && is_x86_feature_detected!("gfni")
    }
    #[cfg(target_arch = "x86_64")]
    pub fn avx2() -> bool {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "x86_64")]
    pub fn alder() -> bool {
        Self::avx2() && is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("gfni")
    }
    #[cfg(target_arch = "aarch64")]
    pub fn dotprod() -> bool {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn use_accelerate(self) -> bool {
        // Packed byte counts and UDOT avoid expanding the public masks
        // and streaming a new f32 witness stripe for every SGEMM.
        self == Self::Neon && !Self::dotprod()
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "spliff-cpu-scalar",
            #[cfg(target_arch = "aarch64")]
            Self::Neon => {
                if cfg!(target_os = "macos") && Self::dotprod() {
                    "spliff-cpu-neon-dotprod"
                } else if cfg!(target_os = "macos") {
                    "spliff-cpu-neon-accelerate"
                } else {
                    "spliff-cpu-neon"
                }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => "spliff-cpu-avx2",
            #[cfg(target_arch = "x86_64")]
            Self::Alder => "spliff-cpu-avx2-vnni",
            #[cfg(target_arch = "x86_64")]
            Self::Zen => "spliff-cpu-avx512-ifma",
        }
    }
}
