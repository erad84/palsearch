//! CPU identification for the startup report: its name, architecture, core
//! counts and instruction sets. The model list is only for the printed name.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{CpuidResult, __cpuid_count, _xgetbv};

pub struct CpuInfo {
    pub brand: String,
    pub family: u32,
    pub model: u32,
    pub stepping: u32,
    pub arch: String,
    pub physical_cores: usize,
    pub logical: usize,
    /// `(performance, efficiency)` core counts on hybrid CPUs.
    pub hybrid_split: Option<(usize, usize)>,
    pub avx10_version: u32,
    /// Display name and whether the CPU and operating system both support it.
    pub features: Vec<(&'static str, bool)>,
}

impl CpuInfo {
    #[cfg(test)]
    pub fn has(&self, name: &str) -> bool {
        self.features.iter().any(|(feature, present)| *feature == name && *present)
    }

    pub fn report(&self) -> Vec<String> {
        let mut lines = Vec::new();
        lines.push(format!("CPU: {}", self.brand));
        let cores = match self.hybrid_split {
            Some((p, e)) => format!(
                "{} cores ({p} performance + {e} efficiency), {} threads",
                self.physical_cores, self.logical
            ),
            None => format!("{} cores, {} threads", self.physical_cores, self.logical),
        };
        lines.push(format!(
            "Architecture: {} (family {:X}h, model {:X}h, stepping {}), {cores}",
            self.arch, self.family, self.model, self.stepping
        ));

        let found: Vec<String> = self
            .features
            .iter()
            .filter(|(_, present)| *present)
            .map(|(name, _)| {
                if *name == "AVX10" {
                    format!("AVX10.{}", self.avx10_version)
                } else {
                    name.to_string()
                }
            })
            .collect();
        lines.push(format!("Instruction sets found: {}", found.join(" ")));
        lines
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unused_unsafe)]
fn cpuid(leaf: u32, sub_leaf: u32) -> CpuidResult {
    unsafe { __cpuid_count(leaf, sub_leaf) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "xsave")]
unsafe fn xcr0() -> u64 {
    _xgetbv(0)
}

fn bit(value: u32, index: u32) -> bool {
    (value >> index) & 1 == 1
}

#[cfg(target_arch = "x86_64")]
pub fn detect() -> CpuInfo {
    let leaf0 = cpuid(0, 0);
    let max_leaf = leaf0.eax;
    let mut vendor_bytes = Vec::with_capacity(12);
    for reg in [leaf0.ebx, leaf0.edx, leaf0.ecx] {
        vendor_bytes.extend_from_slice(&reg.to_le_bytes());
    }
    let vendor = String::from_utf8_lossy(&vendor_bytes).to_string();

    let leaf1 = cpuid(1, 0);
    let base_family = (leaf1.eax >> 8) & 0xF;
    let base_model = (leaf1.eax >> 4) & 0xF;
    let stepping = leaf1.eax & 0xF;
    let family = if base_family == 0xF {
        base_family + ((leaf1.eax >> 20) & 0xFF)
    } else {
        base_family
    };
    let model = if base_family == 0x6 || base_family == 0xF {
        (((leaf1.eax >> 16) & 0xF) << 4) | base_model
    } else {
        base_model
    };

    let os_xsave = bit(leaf1.ecx, 27);
    // `xgetbv` is only executed when CPUID reports the OS has enabled XSAVE.
    let xcr0 = if os_xsave { unsafe { xcr0() } } else { 0 };
    let avx_os = xcr0 & 0b110 == 0b110;
    let avx512_os = avx_os && xcr0 & 0b1110_0000 == 0b1110_0000;
    let apx_os = xcr0 & (1 << 19) != 0;
    let amx_os = xcr0 & (0b11 << 17) == 0b11 << 17;

    let (l7, l7_1) = if max_leaf >= 7 {
        let l7 = cpuid(7, 0);
        let l7_1 = if l7.eax >= 1 { cpuid(7, 1) } else { cpuid_zero() };
        (l7, l7_1)
    } else {
        (cpuid_zero(), cpuid_zero())
    };
    let avx10 = avx512_os && bit(l7_1.edx, 19);
    let avx10_version = if avx10 && max_leaf >= 0x24 {
        cpuid(0x24, 0).ebx & 0xFF
    } else {
        0
    };

    let max_ext = cpuid(0x8000_0000, 0).eax;
    let ext1 = if max_ext >= 0x8000_0001 {
        cpuid(0x8000_0001, 0)
    } else {
        cpuid_zero()
    };
    let ext21 = if max_ext >= 0x8000_0021 {
        cpuid(0x8000_0021, 0)
    } else {
        cpuid_zero()
    };
    let brand = if max_ext >= 0x8000_0004 {
        let mut bytes = Vec::with_capacity(48);
        for leaf in 0x8000_0002..=0x8000_0004u32 {
            let r = cpuid(leaf, 0);
            for reg in [r.eax, r.ebx, r.ecx, r.edx] {
                bytes.extend_from_slice(&reg.to_le_bytes());
            }
        }
        String::from_utf8_lossy(&bytes)
            .trim_matches(char::from(0))
            .trim()
            .to_string()
    } else {
        String::new()
    };
    let brand = if brand.is_empty() { vendor.clone() } else { brand };

    let avx512 = |index: u32, reg: u32| avx512_os && bit(reg, index);
    let features: Vec<(&'static str, bool)> = vec![
        ("SSE4.2", bit(leaf1.ecx, 20)),
        ("POPCNT", bit(leaf1.ecx, 23)),
        ("AES", bit(leaf1.ecx, 25)),
        ("MOVBE", bit(leaf1.ecx, 22)),
        ("AVX", avx_os && bit(leaf1.ecx, 28)),
        ("FMA", avx_os && bit(leaf1.ecx, 12)),
        ("AVX2", avx_os && bit(l7.ebx, 5)),
        ("BMI1", bit(l7.ebx, 3)),
        ("BMI2", bit(l7.ebx, 8)),
        ("LZCNT", bit(ext1.ecx, 5)),
        ("ADX", bit(l7.ebx, 19)),
        ("SHA", bit(l7.ebx, 29)),
        ("VAES", avx_os && bit(l7.ecx, 9)),
        ("VPCLMULQDQ", avx_os && bit(l7.ecx, 10)),
        ("GFNI", bit(l7.ecx, 8)),
        ("AVX-512F", avx512(16, l7.ebx)),
        ("AVX-512DQ", avx512(17, l7.ebx)),
        ("AVX-512CD", avx512(28, l7.ebx)),
        ("AVX-512BW", avx512(30, l7.ebx)),
        ("AVX-512VL", avx512(31, l7.ebx)),
        ("AVX-512IFMA", avx512(21, l7.ebx)),
        ("AVX-512VBMI", avx512(1, l7.ecx)),
        ("AVX-512VBMI2", avx512(6, l7.ecx)),
        ("AVX-512VNNI", avx512(11, l7.ecx)),
        ("AVX-512BITALG", avx512(12, l7.ecx)),
        ("AVX-512VPOPCNTDQ", avx512(14, l7.ecx)),
        ("AVX-512BF16", avx512(5, l7_1.eax)),
        ("AVX-512FP16", avx512(23, l7.edx)),
        ("AVX-512VP2INTERSECT", avx512(8, l7.edx)),
        ("AVX512_BMM", avx512(23, ext21.eax)),
        ("AVX10", avx10),
        ("AVX-VNNI", avx_os && bit(l7_1.eax, 4)),
        ("AVX-IFMA", avx_os && bit(l7_1.eax, 23)),
        ("AVX-VNNI-INT8", avx_os && bit(l7_1.edx, 4)),
        ("AVX-VNNI-INT16", avx_os && bit(l7_1.edx, 10)),
        ("AVX-NE-CONVERT", avx_os && bit(l7_1.edx, 5)),
        ("SHA512", avx_os && bit(l7_1.eax, 0)),
        ("SM3", avx_os && bit(l7_1.eax, 1)),
        ("SM4", avx_os && bit(l7_1.eax, 2)),
        ("APX", apx_os && bit(l7_1.edx, 21)),
        ("AMX", amx_os && bit(l7.edx, 24)),
    ];

    let bmm = avx512(23, ext21.eax);
    let arch = arch_name(&vendor, family, model, bmm);
    let (physical_cores, logical, hybrid_split) = core_counts();
    CpuInfo {
        brand,
        family,
        model,
        stepping,
        arch,
        physical_cores,
        logical,
        hybrid_split,
        avx10_version,
        features,
    }
}

#[cfg(target_arch = "x86_64")]
fn cpuid_zero() -> CpuidResult {
    CpuidResult {
        eax: 0,
        ebx: 0,
        ecx: 0,
        edx: 0,
    }
}

fn arch_name(vendor: &str, family: u32, model: u32, bmm: bool) -> String {
    let name = match vendor {
        "AuthenticAMD" => match family {
            0x17 if model < 0x30 => Some("AMD Zen / Zen+"),
            0x17 => Some("AMD Zen 2"),
            0x19 => match model {
                0x00..=0x0F | 0x20..=0x2F | 0x40..=0x5F => Some("AMD Zen 3"),
                0x10..=0x1F | 0x60..=0x7F | 0xA0..=0xAF => Some("AMD Zen 4"),
                _ => Some("AMD Zen 3 / Zen 4"),
            },
            0x1A if bmm => Some("AMD Zen 6"),
            0x1A => Some("AMD Zen 5"),
            _ => None,
        },
        "GenuineIntel" => match family {
            0x6 => match model {
                0x3C | 0x3F | 0x45 | 0x46 => Some("Intel Haswell"),
                0x3D | 0x47 | 0x4F | 0x56 => Some("Intel Broadwell"),
                0x4E | 0x5E => Some("Intel Skylake"),
                0x55 => Some("Intel Skylake-X / Cascade Lake"),
                0x8E | 0x9E => Some("Intel Kaby Lake / Coffee Lake"),
                0xA5 | 0xA6 => Some("Intel Comet Lake"),
                0x7D | 0x7E => Some("Intel Ice Lake"),
                0x6A | 0x6C => Some("Intel Ice Lake (server)"),
                0x8C | 0x8D => Some("Intel Tiger Lake"),
                0xA7 => Some("Intel Rocket Lake"),
                0x97 | 0x9A => Some("Intel Alder Lake"),
                0xBE => Some("Intel Alder Lake-N"),
                0xB7 | 0xBA | 0xBF => Some("Intel Raptor Lake"),
                0xAA | 0xAC => Some("Intel Meteor Lake"),
                0xC5 | 0xC6 | 0xB5 => Some("Intel Arrow Lake"),
                0xBD => Some("Intel Lunar Lake"),
                0xCC => Some("Intel Panther Lake"),
                0x8F => Some("Intel Sapphire Rapids"),
                0xCF => Some("Intel Emerald Rapids"),
                0xAD | 0xAE => Some("Intel Granite Rapids"),
                0xAF => Some("Intel Sierra Forest"),
                0xDD => Some("Intel Clearwater Forest"),
                _ => None,
            },
            0x12 => Some("Intel Nova Lake"),
            0x13 => Some("Intel Diamond Rapids"),
            _ => None,
        },
        _ => None,
    };
    match name {
        Some(name) => name.to_string(),
        None => format!("{vendor} (model not in this program's list)"),
    }
}

#[cfg(windows)]
fn core_counts() -> (usize, usize, Option<(usize, usize)>) {
    const RELATION_PROCESSOR_CORE: i32 = 0;
    extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: i32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    let fallback = || {
        let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        (logical, logical, None)
    };
    let mut length = 0u32;
    // The first call only reports the buffer size; the second fills a buffer of
    // exactly that size, so every record read below lies inside it.
    unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut length);
    }
    if length == 0 {
        return fallback();
    }
    let mut buffer = vec![0u64; (length as usize).div_ceil(8)];
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buffer.as_mut_ptr() as *mut u8, &mut length)
    };
    if ok == 0 {
        return fallback();
    }
    let bytes = unsafe { std::slice::from_raw_parts(buffer.as_ptr() as *const u8, length as usize) };
    let read_u32 = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let read_u16 = |at: usize| u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap());
    let read_u64 = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());

    let mut physical = 0usize;
    let mut logical = 0usize;
    let mut classes = Vec::new();
    let mut offset = 0usize;
    while offset + 32 <= bytes.len() {
        let size = read_u32(offset + 4) as usize;
        if size == 0 || offset + size > bytes.len() {
            break;
        }
        if read_u32(offset) as i32 == RELATION_PROCESSOR_CORE {
            physical += 1;
            classes.push(bytes[offset + 9]);
            let groups = read_u16(offset + 30) as usize;
            for group in 0..groups {
                let at = offset + 32 + group * 16;
                if at + 8 <= offset + size {
                    logical += read_u64(at).count_ones() as usize;
                }
            }
        }
        offset += size;
    }
    if physical == 0 || logical == 0 {
        return fallback();
    }
    let top = classes.iter().copied().max().unwrap_or(0);
    let low = classes.iter().copied().min().unwrap_or(0);
    let split = if top != low {
        let performance = classes.iter().filter(|class| **class == top).count();
        Some((performance, physical - performance))
    } else {
        None
    };
    (physical, logical, split)
}

/// Physical memory in bytes, or `None` if the system won't say.
#[cfg(windows)]
pub fn total_memory() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // The struct has the layout the call expects, with its size filled in.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0 && status.total_phys > 0).then_some(status.total_phys)
}

#[cfg(not(windows))]
pub fn total_memory() -> Option<u64> {
    None
}

/// The scheduling priority of the whole process; every thread inherits it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Priority {
    Idle,
    BelowNormal,
    Normal,
    AboveNormal,
    High,
}

impl Priority {
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().replace(['-', '_', ' '], "").as_str() {
            "idle" | "low" => Self::Idle,
            "below" | "belownormal" => Self::BelowNormal,
            "normal" => Self::Normal,
            "above" | "abovenormal" => Self::AboveNormal,
            "high" => Self::High,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::BelowNormal => "below normal",
            Self::Normal => "normal",
            Self::AboveNormal => "above normal",
            Self::High => "high",
        }
    }
}

/// Set this process's priority class. `Err` carries the system's error code.
#[cfg(windows)]
pub fn set_priority(priority: Priority) -> Result<(), String> {
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetPriorityClass(process: isize, class: u32) -> i32;
        fn GetLastError() -> u32;
    }
    let class = match priority {
        Priority::Idle => 0x0040,
        Priority::BelowNormal => 0x4000,
        Priority::Normal => 0x0020,
        Priority::AboveNormal => 0x8000,
        Priority::High => 0x0080,
    };
    // The pseudo-handle for this process needs no closing.
    if unsafe { SetPriorityClass(GetCurrentProcess(), class) } != 0 {
        Ok(())
    } else {
        Err(format!("error {}", unsafe { GetLastError() }))
    }
}

#[cfg(not(windows))]
pub fn set_priority(_priority: Priority) -> Result<(), String> {
    Err("not supported on this system".to_string())
}

/// While held, asks Windows to keep the system awake (the display may still
/// turn off). Dropping clears the request. Process exit clears it too.
pub struct StayAwake {
    active: bool,
}

/// Start a system-awake request for as long as the returned value is held.
pub fn stay_awake() -> StayAwake {
    StayAwake::new()
}

impl StayAwake {
    #[cfg(windows)]
    fn new() -> Self {
        extern "system" {
            fn SetThreadExecutionState(flags: u32) -> u32;
        }
        // ES_CONTINUOUS | ES_SYSTEM_REQUIRED: stay awake until cleared; do not
        // force the display on.
        const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
        const ES_CONTINUOUS: u32 = 0x8000_0000;
        let ok = unsafe { SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) } != 0;
        Self { active: ok }
    }

    #[cfg(not(windows))]
    fn new() -> Self {
        Self { active: false }
    }
}

impl Drop for StayAwake {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        #[cfg(windows)]
        {
            extern "system" {
                fn SetThreadExecutionState(flags: u32) -> u32;
            }
            const ES_CONTINUOUS: u32 = 0x8000_0000;
            unsafe { SetThreadExecutionState(ES_CONTINUOUS) };
        }
        self.active = false;
    }
}

/// Run the calling thread one step above this process's other threads. The
/// step is within the process's priority class, so at the default below-normal
/// class the thread still gives way to other programs.
#[cfg(windows)]
pub fn raise_this_thread() {
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(thread: isize, priority: i32) -> i32;
    }
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
    // Best effort: a thread left at the usual priority still works, just less promptly.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
}

#[cfg(not(windows))]
pub fn raise_this_thread() {}

/// Run the calling thread at the lowest priority inside this process, so a
/// background search gives way to the GPU helpers and the dense workers.
#[cfg(windows)]
pub fn lower_this_thread() {
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(thread: isize, priority: i32) -> i32;
    }
    const THREAD_PRIORITY_IDLE: i32 = -15;
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE) };
}

#[cfg(not(windows))]
pub fn lower_this_thread() {}

#[cfg(not(windows))]
fn core_counts() -> (usize, usize, Option<(usize, usize)>) {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    (logical, logical, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_runs_and_reports() {
        let cpu = detect();
        assert!(cpu.physical_cores >= 1);
        assert!(cpu.logical >= cpu.physical_cores);
        assert!(!cpu.brand.is_empty());
        let report = cpu.report();
        assert!(report.iter().any(|line| line.starts_with("Architecture: ")));
        assert_eq!(cpu.has("AVX2"), std::is_x86_feature_detected!("avx2"));
        assert_eq!(cpu.has("AVX-512F"), std::is_x86_feature_detected!("avx512f"));
    }

    #[test]
    fn priorities_parse_from_their_names() {
        assert_eq!(Priority::parse("below"), Some(Priority::BelowNormal));
        assert_eq!(Priority::parse("BelowNormal"), Some(Priority::BelowNormal));
        assert_eq!(Priority::parse("below-normal"), Some(Priority::BelowNormal));
        assert_eq!(Priority::parse("low"), Some(Priority::Idle));
        assert_eq!(Priority::parse("idle"), Some(Priority::Idle));
        assert_eq!(Priority::parse("Normal"), Some(Priority::Normal));
        assert_eq!(Priority::parse("above"), Some(Priority::AboveNormal));
        assert_eq!(Priority::parse("high"), Some(Priority::High));
        assert_eq!(Priority::parse("realtime"), None);
        assert_eq!(Priority::parse(""), None);
    }

    #[cfg(windows)]
    #[test]
    fn the_priority_class_is_set() {
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn GetPriorityClass(process: isize) -> u32;
        }
        let class = || unsafe { GetPriorityClass(GetCurrentProcess()) };
        let before = class();
        set_priority(Priority::BelowNormal).unwrap();
        assert_eq!(class(), 0x4000);
        set_priority(Priority::Idle).unwrap();
        assert_eq!(class(), 0x0040);
        set_priority(Priority::Normal).unwrap();
        assert_eq!(class(), 0x0020);
        assert_eq!(before, 0x0020, "tests are expected to start at normal priority");
    }

    #[cfg(windows)]
    #[test]
    fn stay_awake_sets_and_clears_the_execution_state() {
        extern "system" {
            fn SetThreadExecutionState(flags: u32) -> u32;
        }
        const ES_CONTINUOUS: u32 = 0x8000_0000;
        const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
        {
            let guard = stay_awake();
            assert!(guard.active);
            // Asking again returns the flags previously in force (non-zero).
            let previous = unsafe { SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) };
            assert_ne!(previous, 0);
        }
        let cleared = unsafe { SetThreadExecutionState(ES_CONTINUOUS) };
        assert_ne!(cleared, 0);
    }

    #[test]
    fn known_architectures_are_named() {
        assert_eq!(arch_name("AuthenticAMD", 0x19, 0x21, false), "AMD Zen 3");
        assert_eq!(arch_name("AuthenticAMD", 0x19, 0x61, false), "AMD Zen 4");
        assert_eq!(arch_name("AuthenticAMD", 0x1A, 0x44, false), "AMD Zen 5");
        assert_eq!(arch_name("AuthenticAMD", 0x1A, 0x80, true), "AMD Zen 6");
        assert_eq!(arch_name("GenuineIntel", 0x6, 0xC6, false), "Intel Arrow Lake");
        assert_eq!(arch_name("GenuineIntel", 0x12, 0x01, false), "Intel Nova Lake");
        assert!(arch_name("GenuineIntel", 0x6, 0x01, false).contains("not in this program's list"));
    }
}
