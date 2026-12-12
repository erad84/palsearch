//! Optional GPU search of pruning subtrees, through `wgpu` (Vulkan or DX12).
//!
//! The CPU expands a unit of work down to subtrees `GPU_LEVELS` above the
//! leaves and hands those to the GPU, a level at a time, one node per
//! invocation. The GPU returns the
//! leaves that pass the 2-adic suffix test; the CPU re-runs the full leaf test
//! and the decimal check on each, so a faulty GPU can only waste time. Any GPU
//! error makes the caller fall back to the CPU and redo the unit there.

use crate::prune::{dec_len, default_cut_layers, mod_p5, BloomShape, State, Tree, MAX_DL};
use crate::search::FAMILIES;
use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const SHADER: &str = include_str!("gpu.wgsl");
const BLOOM_SHADER: &str = include_str!("bloom.wgsl");
/// Bytes of Bloom filter one dispatch of its build fills: small enough for
/// the GPU's cache, so the random ORs into it rarely go out to VRAM, and so
/// each dispatch is short, well inside Windows' GPU timeout.
const BLOOM_BAND_BYTES: u64 = 24 << 20;
/// Bytes read back from the GPU at a time while fetching a built Bloom filter.
const BLOOM_READ_BYTES: u64 = 256 << 20;

const HELPERS_32: &str = r#"
// Returns (sum, carry out).
fn adc(a: u32, b: u32, carry: u32) -> vec2<u32> {
    let s = a + b;
    let s2 = s + carry;
    return vec2<u32>(s2, select(0u, 1u, s < a) + select(0u, 1u, s2 < s));
}

// Returns (difference, borrow out).
fn sbb(a: u32, b: u32, borrow: u32) -> vec2<u32> {
    let d = a - b;
    let d2 = d - borrow;
    return vec2<u32>(d2, select(0u, 1u, a < b) + select(0u, 1u, d < borrow));
}

fn add128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let x = adc(a.x, b.x, 0u);
    let y = adc(a.y, b.y, x.y);
    let z = adc(a.z, b.z, y.y);
    let w = adc(a.w, b.w, z.y);
    return vec4<u32>(x.x, y.x, z.x, w.x);
}

fn sub128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let x = sbb(a.x, b.x, 0u);
    let y = sbb(a.y, b.y, x.y);
    let z = sbb(a.z, b.z, y.y);
    let w = sbb(a.w, b.w, z.y);
    return vec4<u32>(x.x, y.x, z.x, w.x);
}

fn ge64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x >= b.x);
}

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let x = a.x + b.x;
    return vec2<u32>(x, a.y + b.y + select(0u, 1u, x < a.x));
}

fn sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn addmod(a: vec2<u32>, b: vec2<u32>, m: vec2<u32>) -> vec2<u32> {
    let s = add64(a, b);
    if ge64(s, m) {
        return sub64(s, m);
    }
    return s;
}

fn submod(a: vec2<u32>, b: vec2<u32>, m: vec2<u32>) -> vec2<u32> {
    if ge64(a, b) {
        return sub64(a, b);
    }
    return sub64(add64(a, m), b);
}
"#;

const HELPERS_64: &str = r#"
fn to64(v: vec2<u32>) -> u64 {
    return (u64(v.y) << 32u) | u64(v.x);
}

fn from64(x: u64) -> vec2<u32> {
    return vec2<u32>(u32(x), u32(x >> 32u));
}

fn add128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let l = to64(a.xy) + to64(b.xy);
    let carry = u64(select(0u, 1u, l < to64(a.xy)));
    let h = to64(a.zw) + to64(b.zw) + carry;
    return vec4<u32>(from64(l), from64(h));
}

fn sub128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let al = to64(a.xy);
    let bl = to64(b.xy);
    let borrow = u64(select(0u, 1u, al < bl));
    let h = to64(a.zw) - to64(b.zw) - borrow;
    return vec4<u32>(from64(al - bl), from64(h));
}

fn addmod(a: vec2<u32>, b: vec2<u32>, m: vec2<u32>) -> vec2<u32> {
    var s = to64(a) + to64(b);
    let mm = to64(m);
    if s >= mm {
        s = s - mm;
    }
    return from64(s);
}

fn submod(a: vec2<u32>, b: vec2<u32>, m: vec2<u32>) -> vec2<u32> {
    let x = to64(a);
    let y = to64(b);
    if x >= y {
        return from64(x - y);
    }
    return from64(x + to64(m) - y);
}
"#;

/// Decimal limbs on the GPU are base 10^9. The shader is built for each of
/// these limb counts, and a job uses the smallest that holds its numbers: 20
/// limbs (180 digits) reach about 147 hex digits, 24 about 177, 28 about 207,
/// and 36 every length the search has (254). The smaller sizes keep each
/// thread's working arrays, and so its speed, the same as before the larger
/// ones existed. 24 sits between 20 and 28 so the step past 147 is one size,
/// not two.
const GPU_SIZES: [usize; 4] = [20, 24, 28, 36];

/// The search shader for one integer width, limb count and number of bitmap
/// buffers.
fn shader_source(width: IntWidth, limbs: usize, bitmap_buffers: usize) -> String {
    let helpers = match width {
        IntWidth::W32 => HELPERS_32,
        IntWidth::W64 => HELPERS_64,
    };
    let decls: String = (1..bitmap_buffers)
        .map(|b| format!("@group(0) @binding({}) var<storage, read> bitmap{b}: array<u32>;\n", BITMAP_BINDINGS[b]))
        .collect();
    let mut read = String::from("if (buf == 0u) {\n        word = bitmap[at];\n    }");
    for b in 1..bitmap_buffers {
        read.push_str(&format!(" else if (buf == {b}u) {{\n        word = bitmap{b}[at];\n    }}"));
    }
    read.push_str(" else {\n        word = 0u;\n    }");
    SHADER
        .replace("INT_HELPERS", helpers)
        .replace("DL_WORDS", &format!("{limbs}u"))
        .replace("BITMAP_DECLS", &decls)
        .replace("BITMAP_READ", &read)
}

/// WGSL `source` as SPIR-V for Vulkan, with the same run-time checks wgpu
/// adds (array indices clamped, loops bounded, division checked), and the
/// buffers at `nontemporal` marked as streamed through once. Used for AMD
/// cards (table loads) and for tests / the Radeon GPU Analyzer.
fn spirv_for(source: &str, nontemporal: &[u32]) -> Result<Vec<u32>, String> {
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.to_string())?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("{e:?}"))?;
    let options = naga::back::spv::Options {
        lang_version: (1, 6),
        flags: naga::back::spv::WriterFlags::empty(),
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: naga::proc::BoundsCheckPolicy::Restrict,
            buffer: naga::proc::BoundsCheckPolicy::Unchecked,
            image_load: naga::proc::BoundsCheckPolicy::Restrict,
            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
        },
        ..Default::default()
    };
    let pipeline = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
    let mut words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline)).map_err(|e| e.to_string())?;
    mark_nontemporal(&mut words, nontemporal);
    Ok(words)
}

/// Mark every load from and store to the buffers at `bindings` (descriptor
/// set 0) in SPIR-V `words` as non-temporal: data used once, which the GPU
/// need not keep in its caches.
fn mark_nontemporal(words: &mut Vec<u32>, bindings: &[u32]) {
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_DECORATE: u32 = 71;
    const DECORATION_BINDING: u32 = 33;
    const NONTEMPORAL: u32 = 0x4;
    let instructions = |words: &[u32]| -> Vec<(usize, u32, usize)> {
        let mut out = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
            out.push((at, op, count.max(1)));
            at += count.max(1);
        }
        out
    };
    let mut marked = std::collections::HashSet::new();
    for &(at, op, _) in &instructions(words) {
        if op == OP_DECORATE && words[at + 2] == DECORATION_BINDING && bindings.contains(&words[at + 3]) {
            marked.insert(words[at + 1]);
        }
    }
    let mut pointers = std::collections::HashSet::new();
    let mut rewritten = Vec::with_capacity(words.len());
    rewritten.extend_from_slice(&words[..5]);
    for (at, op, count) in instructions(words) {
        let mut instruction = words[at..at + count].to_vec();
        match op {
            OP_VARIABLE if marked.contains(&instruction[2]) => {
                pointers.insert(instruction[2]);
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if pointers.contains(&instruction[3]) => {
                pointers.insert(instruction[2]);
            }
            OP_LOAD | OP_STORE => {
                let (pointer, operands) = if op == OP_LOAD { (instruction[3], 4) } else { (instruction[1], 3) };
                if pointers.contains(&pointer) {
                    if instruction.len() > operands {
                        instruction[operands] |= NONTEMPORAL;
                    } else {
                        instruction.push(NONTEMPORAL);
                        instruction[0] = ((instruction.len() as u32) << 16) | op;
                    }
                }
            }
            _ => {}
        }
        rewritten.extend(instruction);
    }
    *words = rewritten;
}

/// Which of `GPU_SIZES` holds numbers of `limbs` base-10^9 limbs.
fn size_index(limbs: usize) -> Option<usize> {
    GPU_SIZES.iter().position(|&size| size >= limbs)
}

/// Levels the GPU searches below each subtree, before the startup sweep and
/// `after_job` retune it between `MIN_LEVELS` and `MAX_LEVELS`. One more level
/// is about 1.7 times the work per subtree the helpers prepare. A node's path
/// from that subtree's root is 64 bits, so the count stays at or below 30; the
/// node buffers are what limit a batch. On the RX 9070 XT, 26 levels on large
/// unmerged units left the GPU waiting (about 7e8 nodes/s), while 28 with units
/// merged peaked near 1.7e9. An earlier slice without that merge found 26 no
/// slower than 28, which is why the sweep remeasures instead of assuming 28.
const GPU_LEVELS: usize = 28;

/// Fewest and most levels a GPU may search below each subtree. Past 31 a
/// node's path from its subtree's root no longer fits in its 64 bits.
pub const MIN_LEVELS: usize = 20;
pub const MAX_LEVELS: usize = 30;

/// `GPU_LEVELS`, or in a test `PALSEARCH_GPU_LEVELS`: what a GPU starts with.
fn gpu_levels() -> usize {
    if cfg!(test) {
        if let Some(levels) = std::env::var("PALSEARCH_GPU_LEVELS").ok().and_then(|text| text.parse::<usize>().ok()) {
            return levels.clamp(8, 31);
        }
    }
    GPU_LEVELS
}

/// A job shorter than this on the GPU says too little about its balance to
/// change the level count.
const JUDGE_SECS: f64 = 20.0;
/// Share of a job's time the GPU may wait for its helpers before it searches
/// a level more below each subtree, giving them less to do per GPU node.
const STARVED_SHARE: f64 = 0.03;
/// Below this share the GPU counts as never short of work.
const CALM_SHARE: f64 = 0.005;
/// Share of batches that may outgrow the node buffers before the GPU
/// searches a level less.
const OVERFLOW_SHARE: f64 = 0.05;
/// Calm jobs in a row before an added level is given back, toward the
/// startup choice.
const CALM_JOBS: usize = 3;

/// How many levels a GPU searches below each subtree it is handed, and what
/// adjusting it between jobs has learned (see `Levels::after_job`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Levels {
    /// In use now.
    pub now: usize,
    /// Chosen at startup, or set by hand; calm jobs ease back to it.
    pub chosen: usize,
    /// Set by hand with `--gpu-levels`: never changed.
    pub fixed: bool,
    /// The fewest levels at which batches outgrew the node buffers too often;
    /// never tried again this run.
    ceiling: usize,
    /// Jobs in a row long enough to judge with the GPU never short of work.
    calm: usize,
    /// Extra unit-depth pull learned per shader size (20/24/28/36), applied
    /// before a starved job is allowed to add a GPU level.
    feed_pull: [u8; 4],
}

impl Levels {
    pub fn new(levels: usize, fixed: bool) -> Self {
        Levels { now: levels, chosen: levels, fixed, ceiling: MAX_LEVELS + 1, calm: 0, feed_pull: [0; 4] }
    }

    /// After a job: the level count for the next job, and why, if it
    /// changes. A level more when the GPU waited for its helpers too long, a
    /// level less when too many batches overflowed, and after a few calm jobs
    /// a step back toward the startup choice.
    pub fn after_job(&mut self, stats: &StreamStats) -> Option<(usize, String)> {
        if self.fixed || stats.wall_secs < JUDGE_SECS {
            return None;
        }
        let starved = stats.starved_secs / stats.wall_secs;
        let overflowed = stats.overflows as f64 / stats.batches.max(1) as f64;
        let (next, why) = if overflowed > OVERFLOW_SHARE && self.now > MIN_LEVELS {
            self.ceiling = self.ceiling.min(self.now);
            (self.now - 1, format!("{:.0}% of its batches outgrew the node buffers", overflowed * 100.0))
        } else if starved > STARVED_SHARE && self.now < MAX_LEVELS && self.now + 1 < self.ceiling {
            (self.now + 1, format!("it waited for work {:.1}% of the last job", starved * 100.0))
        } else if starved < CALM_SHARE && self.now > self.chosen {
            self.calm += 1;
            if self.calm < CALM_JOBS {
                return None;
            }
            (self.now - 1, format!("back toward its startup {} after {CALM_JOBS} jobs with work always ready", self.chosen))
        } else {
            self.calm = 0;
            return None;
        };
        self.calm = 0;
        self.now = next;
        Some((next, why))
    }
}
/// Words per cut layer in the parameter block (see the shader's layer layout).
const LAYER_WORDS: usize = 11;
/// Index of the node-buffer capacity in the parameter block: 14 header words
/// plus `LAYER_WORDS` for each of the 8 cut layers.
const P_CAPACITY: usize = 14 + LAYER_WORDS * MAX_LAYERS;
/// Index of the batch's first subtree number, after the capacity and overflow words.
const P_ITEM_BASE: usize = P_CAPACITY + 2;
/// Words in a node: m, rev (4), lead digits (2), item, offset (2). The
/// number itself is not kept: each node works it out from its subtree's and
/// the digits on its path. Keep in step with `write_child` in the shader.
const NODE_WORDS: usize = 10;
/// Words of residues per batch subtree: `2 * MAX_LAYERS` words of `lo mod 5^j`
/// followed by `2 * MAX_LAYERS` words of precomputed `rev5 mod 5^j` (when
/// `st.m >= LEAD_DIGITS`). After them come the subtree's low 128 bits (4 words)
/// and its number's limbs.
const ROOT_WORDS: usize = 4 * MAX_LAYERS;
/// Most subtrees in one batch, so each lane's root buffer stays small.
const MAX_BATCH_ITEMS: usize = 1 << 17;

/// Words per batch subtree in the root buffer, for numbers of `dl` limbs.
fn root_words(dl: usize) -> usize {
    // Residues, low 128, one word of decimal length and top limb, then the limbs.
    ROOT_WORDS + 5 + dl
}

/// Limbs kept in the window shader, plus one carry limb just above them.
const WIN_LIMBS: usize = 8;

fn limbs_base1e9(x: &[u64], tree_dl: usize, dl: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(dl);
    for &limb in x.iter().take(tree_dl) {
        out.push((limb % 1_000_000_000) as u32);
        out.push((limb / 1_000_000_000) as u32);
    }
    out.truncate(dl);
    out.resize(dl, 0);
    out
}

fn add_base1e9(into: &mut [u32], add: &[u32]) -> bool {
    let mut carry = 0u64;
    for i in 0..into.len() {
        let part = if i < add.len() { add[i] as u64 } else { 0 };
        let sum = into[i] as u64 + part + carry;
        into[i] = (sum % 1_000_000_000) as u32;
        carry = sum / 1_000_000_000;
    }
    carry != 0
}

/// Packed `declen` in the low 16 bits and the top nonzero base-10^9 limb in the high 16.
fn gpu_meta(lo: &crate::prune::Limbs, tree_dl: usize) -> u32 {
    let declen = dec_len(lo, tree_dl);
    let mut top = 0u32;
    for (i, &limb) in lo.iter().take(tree_dl).enumerate() {
        if limb % 1_000_000_000 != 0 {
            top = (i * 2) as u32;
        }
        if limb / 1_000_000_000 != 0 {
            top = (i * 2 + 1) as u32;
        }
    }
    declen | (top << 16)
}

/// First limb of an 8-limb window covering every add from depth `d0` down,
/// with one extra limb above for carry. `None` when the adds do not fit.
fn window_start(tree: &Tree, d0: usize, dl: usize) -> Option<u32> {
    if dl <= WIN_LIMBS {
        return None;
    }
    let mut min_l = usize::MAX;
    let mut max_l = 0usize;
    let mut any = false;
    let mut total = vec![0u32; dl + 4];
    let mut overflow = false;
    let mut note = |row: &[u32]| {
        for (i, &v) in row.iter().enumerate() {
            if v != 0 {
                any = true;
                min_l = min_l.min(i);
                max_l = max_l.max(i);
            }
        }
    };
    for k in d0..tree.f {
        for d in 0..tree.base {
            let row = limbs_base1e9(&tree.w[k][d], tree.dl, dl);
            note(&row);
            overflow |= add_base1e9(&mut total, &row);
        }
        note(&limbs_base1e9(&tree.r[k], tree.dl, dl));
    }
    note(&limbs_base1e9(&tree.r[tree.f], tree.dl, dl));
    note(&total);
    if !any || overflow {
        return None;
    }
    // Eight stored limbs `[min, min + 8)` and the carry limb `min + 8`.
    if max_l > min_l + WIN_LIMBS {
        return None;
    }
    Some(min_l as u32)
}
/// Leading decimal digits a node keeps, nine to a word; no layer's 5^j may need more.
const LEAD_DIGITS: u32 = 18;
/// Counter words before the leaf triples.
const COUNTER_HEAD: usize = 5;
/// Counter words after the leaves: each depth's node count, for profiling
/// (depths run to 127 at the longest lengths the GPU takes), then at
/// `DONE_WORD` the groups of threads finished at the current level.
const LEVEL_WORDS: usize = 132;
/// Must match `DONE_WORD` in the shader.
const DONE_WORD: usize = 130;
/// Groups of threads one dispatch dimension is sure to hold (WebGPU's
/// minimum limit); wider levels run in rows. Must match the shader.
const MAX_GROUPS: u32 = 65535;
const MAX_LAYERS: usize = 8;
/// Bitmap buffers, and their bindings. Three keep the main pass at eight
/// storage buffers, the minimum every GPU must support, and hold the three
/// 763 MB 5^14 tables. GPUs that allow more get up to six, which also hold the
/// 3.8 GB 5^15 table, split over two of them.
const MIN_BITMAP_BUFFERS: usize = 3;
const BITMAP_BINDINGS: [u32; 6] = [2, 7, 8, 9, 10, 11];
/// Storage buffers the main pass has besides the bitmaps.
const OTHER_STORAGE_BUFFERS: u32 = 8;
const MAX_LEAVES: usize = 1 << 16;
const WORKGROUP: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntWidth {
    W32,
    W64,
}

impl IntWidth {
    pub fn name(self) -> &'static str {
        match self {
            IntWidth::W32 => "32-bit",
            IntWidth::W64 => "64-bit",
        }
    }
}

#[derive(Debug)]
pub struct GpuError(pub String);

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn err(message: impl Into<String>) -> GpuError {
    GpuError(message.into())
}

struct Pipelines {
    main: wgpu::ComputePipeline,
}

/// Batches a GPU can have in flight at once, each in its own set of buffers,
/// so it searches one while the CPU prepares the next or reads the last back.
pub const LANES: usize = 2;
/// Max helper units coalesced into one `StreamUnit` before dispatch.
pub const MAX_MERGED_PIECES: usize = 16;
/// Default helper threads making the GPU's next units ready at once when a
/// card is opened. Override with `--helpers` / `PALSEARCH_HELPERS`.
pub const HELPERS: usize = 8;

/// At least one helper. There is no upper limit: a sweep on a large CPU keeps
/// adding helpers until more of them stop making the search faster.
pub fn clamp_helpers(n: usize) -> usize {
    n.max(1)
}

/// Initial helpers for a newly opened GPU: `PALSEARCH_HELPERS` if set, else [`HELPERS`].
pub fn default_helpers() -> usize {
    std::env::var("PALSEARCH_HELPERS")
        .ok()
        .and_then(|text| text.parse().ok())
        .map(clamp_helpers)
        .unwrap_or(HELPERS)
}

/// One lane's buffers. A batch writes what it needs into them first, while
/// it holds the lane (see `Gpu::take_lane`).
#[derive(Clone)]
struct Lane {
    params: wgpu::Buffer,
    /// The batch's subtrees: their residues, low bits and numbers.
    roots: wgpu::Buffer,
    /// Dispatch sizes, used in turn like the node buffers: each level reads
    /// its own from one while its last group of threads writes the next
    /// level's to the other.
    indirect: [wgpu::Buffer; 2],
    nodes: [wgpu::Buffer; 2],
    counters: wgpu::Buffer,
    readback: wgpu::Buffer,
}

/// The lanes' buffers, shared by every job, and the size of each node buffer.
#[derive(Clone)]
struct FixedBuffers {
    lanes: [Lane; LANES],
    node_bytes: u64,
}

/// Node buffer sizes, largest first. Each lane has two, so four per card.
/// Bigger buffers hold bigger batches before a level overflows them.
const NODE_SIZES: [u64; 3] = [1 << 30, 768 << 20, 512 << 20];
/// Kept free below a card's budget, for what the budget does not foresee.
const MEMORY_MARGIN: u64 = 512 << 20;
/// Kept free for other programs when only the card's size is known.
const MEMORY_RESERVE: u64 = 1536 << 20;
/// What a card holds besides bitmaps and node buffers: the staging buffer,
/// each lane's counters and read-back buffer, and the job's tables.
const OTHER_BYTES: u64 = 192 << 20;

/// How much of a card one job may use: the most bitmap bytes to place on it,
/// each node buffer's size, and the limit both were sized to, if known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    pub bitmap_cap: u64,
    pub node_bytes: u64,
    pub limit: Option<u64>,
}

/// What the search may hold on a card: its budget less a margin, and never
/// more than its size less a reserve for other programs. Windows hands a
/// program a budget close to the whole card, whatever else is open, so the
/// reserve is what leaves room for them. `None` if neither is known.
fn memory_limit(memory: crate::vram::Memory) -> Option<u64> {
    let from_budget = memory.budget.map(|budget| budget.saturating_sub(MEMORY_MARGIN));
    let from_card = memory.dedicated.map(|dedicated| dedicated.saturating_sub(MEMORY_RESERVE));
    match (from_budget, from_card) {
        (Some(budget), Some(card)) => Some(budget.min(card)),
        (one, other) => one.or(other),
    }
}

/// The plan for a job wanting `bitmaps` bytes of bitmaps on the GPU, within
/// `limit`, with node buffers of at most `largest_node` bytes. The bitmaps
/// come first; the node buffers get the largest size that still fits, and if
/// even the smallest doesn't, the bitmaps are capped to make room and the
/// layers left out are applied by the CPU alone. With no limit known, every
/// bitmap that fits is placed and the node buffers keep the smallest size.
fn plan_memory(limit: Option<u64>, bitmaps: u64, largest_node: u64) -> MemoryPlan {
    let sizes: Vec<u64> = NODE_SIZES.iter().map(|&size| size.min(largest_node) / 4 * 4).collect();
    let smallest = *sizes.last().unwrap();
    let Some(limit) = limit else {
        return MemoryPlan { bitmap_cap: u64::MAX, node_bytes: smallest, limit: None };
    };
    let room = limit.saturating_sub(OTHER_BYTES);
    let nodes = |size: u64| size * 2 * LANES as u64;
    let node_bytes = sizes.iter().copied().find(|&size| bitmaps + nodes(size) <= room).unwrap_or(smallest);
    MemoryPlan { bitmap_cap: room.saturating_sub(nodes(node_bytes)), node_bytes, limit: Some(limit) }
}

/// What a set of bitmaps was built from. Equal keys mean equal bitmaps.
#[derive(PartialEq, Eq)]
struct BitmapKey {
    alphabet: [u8; 4],
    n: usize,
    cuts: Vec<(usize, u32, Option<BloomShape>)>,
    room: u64,
    cap: u64,
}

/// Where a cut's bitmap sits: its first buffer, its 32-bit word offset there,
/// and, for a table too big for one buffer, the words in each of the buffers
/// it runs through (0 for a table in one piece).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    bin: usize,
    words: usize,
    chunk: usize,
}

/// Bitmap buffers in VRAM and where each of the tree's cuts sits in them, or
/// `None` for a cut the GPU does not hold.
#[derive(Clone)]
struct GpuBitmaps {
    buffers: Vec<wgpu::Buffer>,
    placed: Vec<Option<Place>>,
    /// Bumped every time the buffers are refilled, so a job's tree can tell
    /// that its bitmaps are no longer the ones in VRAM.
    generation: u64,
}

/// Bytes copied to the GPU per staging round trip.
const STAGING_BYTES: u64 = 64 << 20;
/// Bitmap buffers are allocated in steps of this, so they can be refilled.
const BITMAP_ROUND: u64 = 64 << 20;

#[cfg(not(target_endian = "little"))]
compile_error!("the GPU bitmaps are uploaded as raw little-endian words");

/// Where each of the tree's cuts goes among `bins` bitmap buffers of up to
/// `room` bytes: the first buffer with room for it, or, for a table bigger
/// than a buffer, a run of empty buffers. `None` for one that doesn't fit,
/// would take the total past `cap`, or is past the GPU's layer count; the
/// CPU then applies it alone. Also returns each buffer's bytes.
/// Tables at or under 64 MB fit in RDNA4's Infinity Cache; when `bins >= 4`,
/// place them in the last bin and keep that binding temporal (cached).
const TEMPORAL_TABLE_MAX: u64 = 64 << 20;

fn place_bitmaps(tree: &Tree, room: u64, bins: usize, cap: u64) -> (Vec<u64>, Vec<Option<Place>>) {
    let mut used = vec![0u64; bins];
    let mut placed = Vec::with_capacity(tree.cuts.len());
    let mut count = 0;
    // Whole 64-bit words per buffer, so a split never falls inside one.
    let chunk_bytes = room / 8 * 8;
    for cut in &tree.cuts {
        let bytes = cut.bits.len() as u64 * 8;
        let total: u64 = used.iter().sum();
        let place = if count == MAX_LAYERS || total + bytes > cap {
            None
        } else if bytes <= room {
            let preferred = if bins >= 4 && bytes <= TEMPORAL_TABLE_MAX && used[bins - 1] + bytes <= room {
                Some(bins - 1)
            } else if bins >= 4 {
                (0..bins - 1)
                    .chain(std::iter::once(bins - 1))
                    .find(|&b| used[b] + bytes <= room)
            } else {
                (0..bins).find(|&b| used[b] + bytes <= room)
            };
            preferred.map(|bin| {
                let place = Place { bin, words: (used[bin] / 4) as usize, chunk: 0 };
                used[bin] += bytes;
                place
            })
        } else {
            let pieces = bytes.div_ceil(chunk_bytes) as usize;
            (0..bins.saturating_sub(pieces - 1)).find(|&b| used[b..b + pieces].iter().all(|&u| u == 0)).map(|bin| {
                for (i, slot) in used[bin..bin + pieces].iter_mut().enumerate() {
                    *slot = (bytes - i as u64 * chunk_bytes).min(chunk_bytes);
                }
                Place { bin, words: 0, chunk: (chunk_bytes / 4) as usize }
            })
        };
        count += usize::from(place.is_some());
        placed.push(place);
    }
    (used, placed)
}

/// A bitmap's bytes, for copying straight into a mapped GPU buffer.
fn as_bytes(words: &[u64]) -> &[u8] {
    // SAFETY: u64 has no padding and any byte is a valid u8. On a
    // little-endian CPU each word is its low then its high 32-bit half, the
    // order the shader reads them in.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Every lane of a GPU, held until dropped, so nothing runs while the bitmaps change.
struct AllLanes<'a>(&'a Gpu);

impl<'a> AllLanes<'a> {
    fn take(gpu: &'a Gpu) -> Self {
        for lane in 0..LANES {
            gpu.take_lane(lane);
        }
        AllLanes(gpu)
    }
}

impl Drop for AllLanes<'_> {
    fn drop(&mut self) {
        for lane in 0..LANES {
            self.0.give_lane(lane);
        }
    }
}

/// Which card a `Gpu` is, so that a failed one can be found again: its
/// backend, its vendor and device ids, and which of the cards with those ids
/// it is, for machines with two of the same card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuKey {
    backend: wgpu::Backend,
    vendor: u32,
    device: u32,
    nth: usize,
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub key: GpuKey,
    pub name: String,
    pub vendor: String,
    pub backend: String,
    pub device_type: String,
    pub max_buffer: u64,
    pub max_binding: u64,
    pub int64: bool,
    /// Timestamps can be written between dispatches, for timing each level.
    pub timestamps: bool,
    /// Bitmap buffers the main pass binds (see `BITMAP_BINDINGS`).
    bitmap_buffers: usize,
    layout_main: wgpu::BindGroupLayout,
    /// `pipelines[width][size]`, for each shader width and `GPU_SIZES` entry;
    /// `None` where that variant did not build on this GPU.
    pipelines: [[Option<Pipelines>; GPU_SIZES.len()]; 2],
    /// 8-limb window shader per integer width. Used when a job's GPU levels
    /// only touch eight base-10^9 limbs plus one carry limb.
    window_pipelines: [Option<Pipelines>; 2],
    lost: Arc<AtomicBool>,
    fixed: Mutex<Option<FixedBuffers>>,
    /// Host-visible bounce buffer for bitmap uploads, made once.
    staging: Mutex<Option<wgpu::Buffer>>,
    /// The card as Windows sees it, for its memory budget; `None` if unknown.
    card: Option<crate::vram::Card>,
    /// The memory plan of the last job, to report when it changes.
    last_plan: Mutex<Option<MemoryPlan>>,
    #[cfg(test)]
    pub test_memory: TestMemory,
    /// The bitmaps in VRAM and what they were built from; `None` for buffers
    /// whose upload was abandoned.
    bitmaps: Mutex<Option<(Option<BitmapKey>, GpuBitmaps)>>,
    /// Which lanes have a batch in flight. A lane's buffers are shared by
    /// every job, so a batch holds its lane from upload to readback, and
    /// refilling the bitmaps waits for every lane.
    lanes_busy: Mutex<[bool; LANES]>,
    lane_freed: std::sync::Condvar,
    bitmap_generation: AtomicU64,
    /// Bytes per second of the last bitmap upload, for `setup_time`.
    upload_rate: AtomicU64,
    /// The pipeline that builds Bloom filters, made the first time one is built.
    bloom: Mutex<Option<(wgpu::BindGroupLayout, wgpu::ComputePipeline)>>,
    /// Levels it searches below each subtree.
    levels: Mutex<Levels>,
    /// Helper threads making this GPU's next units ready (startup-chosen or CLI).
    helpers: AtomicUsize,
}

fn vendor_name(id: u32) -> String {
    match id {
        0x1002 | 0x1022 => "AMD".to_string(),
        0x10DE => "NVIDIA".to_string(),
        0x8086 => "Intel".to_string(),
        0x5143 => "Qualcomm".to_string(),
        0x13B5 => "ARM".to_string(),
        other => format!("vendor {other:#06x}"),
    }
}

/// Whether this AMD card is RDNA4 (gfx12) or a later generation we treat the
/// same for table nontemporal hints. RDNA2/3 keep the usual WGSL path: the
/// hint helps on an RX 9070 XT, but is unmeasured on older chips, and those
/// generations encode cache policy differently.
fn amd_rdna4_or_newer(vendor: u32, device: u32, name: &str) -> bool {
    if !matches!(vendor, 0x1002 | 0x1022) {
        return false;
    }
    // Navi 4x PCI ids (RDNA4), including further bins in this block.
    if (0x7550..=0x75ff).contains(&device) {
        return true;
    }
    let name = name.to_ascii_lowercase();
    [
        "rx 9070",
        "rx 9060",
        "r9700",
        "r9600",
        "gfx1200",
        "gfx1201",
        "gfx12",
    ]
    .iter()
    .any(|mark| name.contains(mark))
}

impl Gpu {
    /// Open the best GPU: Vulkan first, then DX12. `Err` if neither works.
    pub fn open() -> Result<Gpu, GpuError> {
        if std::env::var("PALSEARCH_BACKEND").is_ok_and(|backend| backend == "dx12") {
            return Self::open_with(wgpu::Backends::DX12);
        }
        match Self::open_with(wgpu::Backends::VULKAN) {
            Ok(gpu) => Ok(gpu),
            Err(vulkan) => Self::open_with(wgpu::Backends::DX12)
                .map_err(|dx12| err(format!("Vulkan: {vulkan}; DX12: {dx12}"))),
        }
    }

    pub fn open_with(backends: wgpu::Backends) -> Result<Gpu, GpuError> {
        let instance = Self::instance(backends);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| err(format!("no usable GPU adapter ({e})")))?;
        Self::from_adapter(adapter, 0)
    }

    fn instance(backends: wgpu::Backends) -> wgpu::Instance {
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        })
    }

    /// The cards `backends` offers, software renderers left out, each with
    /// its place among the cards with the same ids.
    fn adapters(backends: wgpu::Backends) -> Vec<(wgpu::Adapter, usize)> {
        let mut seen: Vec<(u32, u32)> = Vec::new();
        pollster::block_on(Self::instance(backends).enumerate_adapters(backends))
            .into_iter()
            .filter(|adapter| adapter.get_info().device_type != wgpu::DeviceType::Cpu)
            .map(|adapter| {
                let info = adapter.get_info();
                let nth = seen.iter().filter(|&&ids| ids == (info.vendor, info.device)).count();
                seen.push((info.vendor, info.device));
                (adapter, nth)
            })
            .collect()
    }

    /// Every usable GPU, through Vulkan, or through DX12 if Vulkan finds
    /// none. Dedicated cards come first. Also returns why any card that was
    /// found could not be opened.
    pub fn open_all() -> (Vec<Gpu>, Vec<String>) {
        let mut problems = Vec::new();
        for backends in [wgpu::Backends::VULKAN, wgpu::Backends::DX12] {
            let mut gpus = Vec::new();
            for (adapter, nth) in Self::adapters(backends) {
                let name = adapter.get_info().name;
                match Self::from_adapter(adapter, nth) {
                    Ok(gpu) => gpus.push(gpu),
                    Err(error) => problems.push(format!("{name}: {error}")),
                }
            }
            if !gpus.is_empty() {
                gpus.sort_by_key(|gpu| gpu.device_type != format!("{:?}", wgpu::DeviceType::DiscreteGpu));
                return (gpus, problems);
            }
        }
        (Vec::new(), problems)
    }

    /// The card `key` names, opened again, as after a driver reset.
    pub fn open_key(key: &GpuKey) -> Result<Gpu, GpuError> {
        let backends = wgpu::Backends::from(key.backend);
        let (adapter, nth) = Self::adapters(backends)
            .into_iter()
            .find(|(adapter, nth)| {
                let info = adapter.get_info();
                (info.vendor, info.device, *nth) == (key.vendor, key.device, key.nth)
            })
            .ok_or_else(|| err("the card is not there"))?;
        Self::from_adapter(adapter, nth)
    }

    fn from_adapter(adapter: wgpu::Adapter, nth: usize) -> Result<Gpu, GpuError> {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(err(format!("{} is a software renderer", info.name)));
        }
        let key = GpuKey { backend: info.backend, vendor: info.vendor, device: info.device, nth };
        let offered = adapter.features();
        let int64 = offered.contains(wgpu::Features::SHADER_INT64);
        let timestamp_features = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        let timestamps = offered.contains(timestamp_features);
        let limits = adapter.limits();
        let mut required_features = wgpu::Features::empty();
        if int64 {
            required_features |= wgpu::Features::SHADER_INT64;
        }
        if timestamps {
            required_features |= timestamp_features;
        }
        // RDNA4+ Vulkan: SPIR-V with nontemporal table loads (~5% on RX 9070 XT).
        // Tests also request it so PALSEARCH_SPIRV comparisons can run.
        let rdna4 = amd_rdna4_or_newer(info.vendor, info.device, &info.name);
        if offered.contains(wgpu::Features::PASSTHROUGH_SHADERS) && (rdna4 || cfg!(test)) {
            required_features |= wgpu::Features::PASSTHROUGH_SHADERS;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("palsearch"),
            required_features,
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| err(format!("could not open {} ({e})", info.name)))?;
        let lost = Arc::new(AtomicBool::new(false));
        {
            let lost = lost.clone();
            device.set_device_lost_callback(move |_, _| lost.store(true, Ordering::SeqCst));
        }
        {
            // An error outside an error scope marks the GPU unusable instead of
            // panicking; the search carries on with the CPU.
            let lost = lost.clone();
            let name = info.name.clone();
            device.on_uncaptured_error(Arc::new(move |error| {
                crate::note(format!("GPU error on {name}: {error}"));
                lost.store(true, Ordering::SeqCst);
            }));
        }
        let entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bitmap_buffers = (limits.max_storage_buffers_per_shader_stage.saturating_sub(OTHER_STORAGE_BUFFERS) as usize)
            .clamp(MIN_BITMAP_BUFFERS, BITMAP_BINDINGS.len());
        let mut main_entries = vec![
            entry(0, true),
            entry(1, true),
            entry(3, true),
            entry(4, false),
            entry(5, false),
            entry(6, false),
            entry(12, true),
            entry(13, true),
        ];
        main_entries.extend(BITMAP_BINDINGS[..bitmap_buffers].iter().map(|&binding| entry(binding, true)));
        let layout_main = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("palsearch level"),
            entries: &main_entries,
        });
        let mut gpu = Gpu {
            device,
            queue,
            key,
            name: info.name.clone(),
            vendor: vendor_name(info.vendor),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            max_buffer: limits.max_buffer_size,
            max_binding: limits.max_storage_buffer_binding_size as u64,
            int64,
            timestamps,
            bitmap_buffers,
            layout_main,
            pipelines: Default::default(),
            window_pipelines: Default::default(),
            lost,
            fixed: Mutex::new(None),
            staging: Mutex::new(None),
            card: crate::vram::Card::find(info.vendor, info.device, nth),
            last_plan: Mutex::new(None),
            #[cfg(test)]
            test_memory: TestMemory::default(),
            bitmaps: Mutex::new(None),
            lanes_busy: Mutex::new([false; LANES]),
            lane_freed: std::sync::Condvar::new(),
            bitmap_generation: AtomicU64::new(0),
            // Measured near 5 GB/s on PCIe 4; refined after the first upload.
            upload_rate: AtomicU64::new(3_000_000_000),
            bloom: Mutex::new(None),
            levels: Mutex::new(Levels::new(gpu_levels(), false)),
            helpers: AtomicUsize::new(default_helpers()),
        };
        // The smallest size must build; a larger one that doesn't only means
        // the lengths that need it stay on the CPU.
        gpu.pipelines[0][0] = Some(gpu.pipeline(IntWidth::W32, GPU_SIZES[0])?);
        for size in 1..GPU_SIZES.len() {
            gpu.pipelines[0][size] = gpu.pipeline(IntWidth::W32, GPU_SIZES[size]).ok();
        }
        if int64 {
            for size in 0..GPU_SIZES.len() {
                gpu.pipelines[1][size] = gpu.pipeline(IntWidth::W64, GPU_SIZES[size]).ok();
            }
            gpu.int64 = gpu.pipelines[1][0].is_some();
        }
        gpu.window_pipelines[0] = gpu.pipeline(IntWidth::W32, 8).ok();
        if gpu.int64 {
            gpu.window_pipelines[1] = gpu.pipeline(IntWidth::W64, 8).ok();
        }
        Ok(gpu)
    }

    fn pipeline(&self, width: IntWidth, limbs: usize) -> Result<Pipelines, GpuError> {
        let source = shader_source(width, limbs, self.bitmap_buffers);
        if let Some(module) = self.ab_shader_module(width, limbs, &source)? {
            return self.pipeline_from_module(module, width, limbs);
        }
        if self.prefer_amd_table_hints() {
            // Keep the last bitmap binding temporal so <=64 MB tables stay warm
            // in RDNA4's 64 MB Infinity Cache while multi-GB Bloom tables bypass it.
            let nt_count = if self.bitmap_buffers >= 4 {
                self.bitmap_buffers - 1
            } else {
                self.bitmap_buffers
            };
            if let Ok(module) = self.spirv_nontemporal_module(width, limbs, &BITMAP_BINDINGS[..nt_count]) {
                if let Ok(pipelines) = self.pipeline_from_module(module, width, limbs) {
                    return Ok(pipelines);
                }
            }
        }
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("palsearch tree"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        self.pipeline_from_module(module, width, limbs)
    }

    fn pipeline_from_module(&self, module: wgpu::ShaderModule, width: IntWidth, limbs: usize) -> Result<Pipelines, GpuError> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("palsearch tree"),
            bind_group_layouts: &[Some(&self.layout_main)],
            immediate_size: 0,
        });
        let main = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("palsearch tree"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(err(format!("the {} shader for {limbs} limbs did not build: {error}", width.name())));
        }
        Ok(Pipelines { main })
    }

    /// RDNA4+ on Vulkan with passthrough: mark bloom/bitmap table loads as
    /// nontemporal. Measured about 5% faster on an RX 9070 XT 120-digit slice.
    fn prefer_amd_table_hints(&self) -> bool {
        amd_rdna4_or_newer(self.key.vendor, self.key.device, &self.name)
            && self.key.backend == wgpu::Backend::Vulkan
            && self.device.features().contains(wgpu::Features::PASSTHROUGH_SHADERS)
    }

    /// SPIR-V of the search shader with nontemporal marks on `bindings`.
    fn spirv_nontemporal_module(&self, width: IntWidth, limbs: usize, bindings: &[u32]) -> Result<wgpu::ShaderModule, GpuError> {
        let source = shader_source(width, limbs, self.bitmap_buffers);
        let words = spirv_for(&source, bindings).map_err(err)?;
        let entry = wgpu::PassthroughShaderEntryPoint { name: "main".into(), workgroup_size: (WORKGROUP, 1, 1) };
        // SAFETY: naga's translation of the same shader, with the same checks,
        // plus caching hints on the named bindings.
        Ok(unsafe {
            self.device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some("palsearch tree"),
                entry_points: std::borrow::Cow::Owned(vec![entry]),
                spirv: Some(std::borrow::Cow::Owned(words)),
                ..Default::default()
            })
        })
    }

    /// A/B / test shader overrides: `PALSEARCH_SPIRV` (`plain`, `nodes`,
    /// `tables` or `both`) as SPIR-V with those buffers marked non-temporal, or
    /// `PALSEARCH_UNCHECKED` without wgpu's run-time checks. `None` for the
    /// usual way. `plain` forces SPIR-V with no nontemporal marks.
    fn ab_shader_module(&self, width: IntWidth, limbs: usize, source: &str) -> Result<Option<wgpu::ShaderModule>, GpuError> {
        let passthrough = self.device.features().contains(wgpu::Features::PASSTHROUGH_SHADERS);
        if let Some(mode) = std::env::var("PALSEARCH_SPIRV").ok().filter(|_| passthrough) {
            let mut marked: Vec<u32> = Vec::new();
            if mode == "nodes" || mode == "both" {
                marked.extend([3, 4]);
            }
            if mode == "tables" || mode == "both" {
                marked.extend(BITMAP_BINDINGS);
            }
            // `plain` (and any other value) still uses passthrough SPIR-V with `marked` as-is.
            return Ok(Some(self.spirv_nontemporal_module(width, limbs, &marked)?));
        }
        if std::env::var_os("PALSEARCH_UNCHECKED").is_some() {
            let descriptor = wgpu::ShaderModuleDescriptor {
                label: Some("palsearch tree"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            };
            // SAFETY: every index the shader makes stays inside its arrays and buffers.
            return Ok(Some(unsafe { self.device.create_shader_module_trusted(descriptor, wgpu::ShaderRuntimeChecks::unchecked()) }));
        }
        Ok(None)
    }

    /// Whether the GPU has a `width` shader big enough for this tree's numbers.
    pub fn takes(&self, tree: &Tree, width: IntWidth) -> bool {
        Self::suits(tree)
            && size_index(tree.dl * 2).is_some_and(|size| self.pipelines[width as usize][size].is_some())
    }

    /// The longest hex length the GPU can take, with its best shader width.
    pub fn longest_length(&self) -> usize {
        let width = *self.widths().last().unwrap();
        let built = (0..GPU_SIZES.len()).rev().find(|&size| self.pipelines[width as usize][size].is_some());
        built.map_or(0, |size| {
            let limbs = GPU_SIZES[size];
            // The tree holds numbers in base-10^18 limbs, two GPU limbs each.
            (1..=crate::search::Schedule::max_len(2))
                .take_while(|&n| crate::prune::decimal_limbs(n) * 2 <= limbs)
                .last()
                .unwrap_or(0)
        })
    }

    #[cfg(test)]
    pub fn report(&self) -> Vec<String> {
        self.report_as("GPU")
    }

    /// `report`, with each line headed `label` (`GPU 2`, say) instead of `GPU`.
    pub fn report_as(&self, label: &str) -> Vec<String> {
        vec![
            format!("{label}: {} ({}, {}, {})", self.name, self.vendor, self.device_type, self.backend),
            format!(
                "{label} limits: largest buffer {} MB, largest storage binding {} MB, 64-bit shader integers {}, \
                 lengths up to {} hex digits",
                self.max_buffer >> 20,
                self.max_binding >> 20,
                if self.int64 { "yes" } else { "no" },
                self.longest_length()
            ),
        ]
    }

    pub fn widths(&self) -> Vec<IntWidth> {
        let mut out = vec![IntWidth::W32];
        if self.int64 {
            out.push(IntWidth::W64);
        }
        out
    }

    /// What is known about the card's memory now.
    pub fn memory(&self) -> crate::vram::Memory {
        #[cfg(test)]
        {
            let forced = self.test_memory.budget.load(Ordering::Relaxed);
            if forced > 0 {
                return crate::vram::Memory { dedicated: Some(16 << 30), budget: Some(forced), usage: None };
            }
        }
        self.card.as_ref().map_or_else(crate::vram::Memory::default, |card| card.memory())
    }

    /// The size of each node buffer the card holds now, if it has made them.
    #[cfg(test)]
    pub fn held_node_bytes(&self) -> Option<u64> {
        lock(&self.fixed).as_ref().map(|fixed| fixed.node_bytes)
    }

    /// Whether Windows has signalled that the card's budget changed.
    fn budget_changed(&self) -> bool {
        #[cfg(test)]
        if self.test_memory.budget_changed.swap(false, Ordering::Relaxed) {
            return true;
        }
        self.card.as_ref().is_some_and(|card| card.budget_changed())
    }

    /// The largest node buffer this GPU can bind.
    fn largest_node(&self) -> u64 {
        self.max_binding.min(self.max_buffer).min(NODE_SIZES[0])
    }

    /// The memory plan for `tree`, and its bitmaps' bytes if all were placed.
    fn plan_for(&self, tree: &Tree) -> (MemoryPlan, u64) {
        let room = self.max_binding.min(self.max_buffer);
        let (used, _) = place_bitmaps(tree, room, self.bitmap_buffers, u64::MAX);
        let wanted = used.iter().sum();
        (plan_memory(memory_limit(self.memory()), wanted, self.largest_node()), wanted)
    }

    /// The startup line on this card's memory: its budget, and how much the
    /// search would hold with `bitmaps` bytes of bitmaps.
    pub fn memory_report(&self, label: &str, bitmaps: u64) -> String {
        let memory = self.memory();
        let plan = plan_memory(memory_limit(memory), bitmaps, self.largest_node());
        let gb = |bytes: u64| format!("{:.1} GB", bytes as f64 / (1u64 << 30) as f64);
        let placed = bitmaps.min(plan.bitmap_cap);
        let nodes = plan.node_bytes * 2 * LANES as u64;
        let holding = format!("bitmaps up to {}, node buffers {}", gb(placed), gb(nodes));
        match (memory.budget, memory.dedicated) {
            (Some(budget), dedicated) => format!(
                "{label} memory: budget {}{}; keeping at least {} free on the card, using up to {} ({holding})",
                gb(budget),
                dedicated.map_or(String::new(), |d| format!(" of {}", gb(d))),
                gb(if dedicated.is_some() { MEMORY_RESERVE } else { MEMORY_MARGIN }),
                gb(placed + nodes + OTHER_BYTES)
            ),
            (None, Some(dedicated)) => format!(
                "{label} memory: {} on the card, budget unknown; keeping {} free ({holding})",
                gb(dedicated),
                gb(MEMORY_RESERVE)
            ),
            (None, None) => format!("{label} memory: size and budget unknown ({holding})"),
        }
    }

    /// A buffer, or an error if the GPU is out of memory for it.
    fn try_buffer(&self, descriptor: &wgpu::BufferDescriptor<'_>) -> Result<wgpu::Buffer, GpuError> {
        #[cfg(test)]
        {
            let limit = self.test_memory.fail_above.load(Ordering::Relaxed);
            let nodes = descriptor.label.is_some_and(|label| label.starts_with("nodes"));
            let bitmap = descriptor.label == Some("bitmap") && self.test_memory.fail_bitmap_once.swap(false, Ordering::Relaxed);
            if bitmap || (nodes && limit > 0 && descriptor.size > limit) {
                return Err(err(format!("out of GPU memory for {} MB (simulated)", descriptor.size >> 20)));
            }
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = self.device.create_buffer(descriptor);
        match pollster::block_on(scope.pop()) {
            Some(error) => Err(err(format!("out of GPU memory for {} MB ({error})", descriptor.size >> 20))),
            None => Ok(buffer),
        }
    }

    /// Drop cached bitmaps, node buffers, bloom scratch and staging so the
    /// next `prepare` reallocates from a clean VRAM slate. Used after the
    /// startup bench (which can leave a wedged job holding an `Arc<Gpu>`) and
    /// before retrying a failed reopen. Does not wait on busy lanes: a wedged
    /// stream may still hold a lane; bumping `bitmap_generation` still makes
    /// that stream refuse to keep using the old buffers.
    pub fn release_cached_buffers(&self) {
        *lock(&self.bitmaps) = None;
        *lock(&self.fixed) = None;
        *lock(&self.bloom) = None;
        *lock(&self.staging) = None;
        self.bitmap_generation.fetch_add(1, Ordering::SeqCst);
    }

    /// Levels this GPU searches below each subtree, for the jobs it prepares from now on.
    pub fn levels(&self) -> usize {
        lock(&self.levels).now
    }

    pub fn level_state(&self) -> Levels {
        *lock(&self.levels)
    }

    /// Carry the level count and what was learned over to a reopened card.
    pub fn set_level_state(&self, levels: Levels) {
        *lock(&self.levels) = levels;
    }

    /// Search `levels` below each subtree from the next job on: chosen by
    /// the startup benchmark, or `fixed` by hand.
    pub fn set_levels(&self, levels: usize, fixed: bool) {
        *lock(&self.levels) = Levels::new(levels.clamp(MIN_LEVELS, MAX_LEVELS), fixed);
    }

    /// Helper threads preparing this GPU's next units.
    pub fn helpers(&self) -> usize {
        self.helpers.load(Ordering::Relaxed)
    }

    /// Set helper threads for this GPU (at least 1).
    pub fn set_helpers(&self, n: usize) {
        self.helpers.store(clamp_helpers(n), Ordering::Relaxed);
    }

    /// Unit buffer slots this GPU needs: enough for in-flight + pending merged
    /// units and every active helper so merged piece slots stay reserved until
    /// their GPU batches complete.
    pub fn unit_slots(&self) -> usize {
        (LANES + 2) * MAX_MERGED_PIECES + self.helpers()
    }

    /// Judge the job just streamed; the new level count and why, if it changes.
    pub fn after_job(&self, stats: &StreamStats) -> Option<(usize, String)> {
        lock(&self.levels).after_job(stats)
    }

    /// Same as `after_job`, but a starved long shader first pulls units in
    /// (and, past the 20-limb shader, adds helpers) before the GPU searches
    /// another level. `gpu_limbs` is the shader's base-10^9 limb count.
    pub fn finish_job(&self, stats: &StreamStats, gpu_limbs: usize) -> Option<(usize, String)> {
        // `PALSEARCH_NO_FEED_PULL=1` restores the old starve→level path for A/B.
        if std::env::var_os("PALSEARCH_NO_FEED_PULL").is_none() {
            if let Some(why) = self.try_feed(stats, gpu_limbs) {
                return Some((self.levels(), why));
            }
        }
        self.after_job(stats)
    }

    /// `Some` when this job's balance was spent on unit pull or helpers
    /// instead of a level change.
    fn try_feed(&self, stats: &StreamStats, gpu_limbs: usize) -> Option<String> {
        let size = size_index(gpu_limbs).unwrap_or(0).min(3);
        let starved = stats.starved_secs / stats.wall_secs.max(1e-9);
        let overflowed = stats.overflows as f64 / stats.batches.max(1) as f64;
        let mut levels = lock(&self.levels);
        if levels.fixed || stats.wall_secs < JUDGE_SECS {
            return None;
        }
        if overflowed > OVERFLOW_SHARE {
            if levels.feed_pull[size] == 0 {
                return None;
            }
            levels.feed_pull[size] -= 1;
            let left = levels.feed_pull[size];
            return Some(format!(
                "eased the extra unit pull to {left} on the {gpu_limbs}-limb shader after batches outgrew the node buffers"
            ));
        }
        if starved > STARVED_SHARE && levels.feed_pull[size] < 3 {
            levels.feed_pull[size] += 1;
            let pull = levels.feed_pull[size];
            drop(levels);
            let mut note = format!(
                "pulled units in {pull} more level(s) on the {gpu_limbs}-limb shader before adding a GPU level"
            );
            if size >= 1 {
                let now = self.helpers();
                let next = now.saturating_add(2);
                self.set_helpers(next);
                crate::search::note_helper_increase(next - now);
                note.push_str(&format!("; helpers {now} -> {next}"));
            }
            return Some(note);
        }
        None
    }

    /// Free the bitmaps held in VRAM for the last job, making room to build
    /// the next job's tables. Waits for every lane, so no batch is reading them.
    pub fn release_bitmaps(&self) {
        let _lanes = AllLanes::take(self);
        if lock(&self.bitmaps).take().is_some() {
            self.bitmap_generation.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn bloom_pipeline(&self) -> Result<(wgpu::BindGroupLayout, wgpu::ComputePipeline), GpuError> {
        let mut bloom = lock(&self.bloom);
        if let Some(made) = bloom.as_ref() {
            return Ok(made.clone());
        }
        let entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom build"),
            entries: &[entry(0, true), entry(1, true), entry(2, true), entry(3, false)],
        });
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom build"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_SHADER.into()),
        });
        let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom build"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bloom build"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(err(format!("the Bloom filter shader did not build: {error}")));
        }
        *bloom = Some((layout.clone(), pipeline.clone()));
        Ok((layout, pipeline))
    }

    /// The Bloom filter of every sum `x + y` mod `modulus`, `x` from `a` and
    /// `y` from `b` (each below `modulus`), as `prune::Tree::bloom_bits`
    /// builds it on the CPU, built on this GPU and read back. Built a piece
    /// of whole regions at a time, each piece as large as one buffer can be,
    /// and each piece a band of regions at a time (see the shader).
    pub fn bloom_bits(&self, a: &[u64], b: &[u64], modulus: u64, shape: BloomShape) -> Result<Vec<u64>, GpuError> {
        self.check_lost()?;
        let region_bytes = shape.region_words as u64 * 4;
        if a.is_empty() || b.is_empty() || region_bytes > self.max_binding.min(self.max_buffer) {
            return Err(err("these sums don't fit the GPU's Bloom filter build"));
        }
        let (layout, pipeline) = self.bloom_pipeline()?;
        let mut out = vec![0u64; shape.words(modulus)];
        // SAFETY: a u64 is eight bytes with no padding, and any bytes are a
        // valid u64; on a little-endian CPU the GPU's 32-bit words land in
        // the halves `Cut::probe` reads them from.
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 8) };
        let regions = shape.regions(modulus);
        let pairs = |sums: &[u64]| -> Vec<u32> { sums.iter().flat_map(|&s| [s as u32, (s >> 32) as u32]).collect() };
        let mut sorted = b.to_vec();
        sorted.sort_unstable();
        let storage = wgpu::BufferUsages::STORAGE;
        let a_buffer = self.buffer("bloom a", &pairs(a), storage);
        let b_buffer = self.buffer("bloom b", &pairs(&sorted), storage);
        let params = self.buffer("bloom params", &[0u32; 10], storage);
        let piece_regions = ((self.max_binding.min(self.max_buffer) / region_bytes) as usize).clamp(1, regions);
        let band_regions = ((BLOOM_BAND_BYTES / region_bytes) as usize).max(1);
        let read = self.try_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom readback"),
            size: BLOOM_READ_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })?;
        let wait = |what: &str| {
            self.device
                .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(60)) })
                .map_err(|e| err(format!("the GPU stopped responding while {what} ({e})")))
        };
        let groups = (a.len() as u32).div_ceil(WORKGROUP);
        let (x, y) = (groups.min(MAX_GROUPS), groups.div_ceil(MAX_GROUPS));
        let (mut building, mut reading) = (Duration::ZERO, Duration::ZERO);
        let mut first = 0usize;
        while first < regions {
            let clock = Instant::now();
            let end = (first + piece_regions).min(regions);
            let bytes = ((end - first) as u64 * region_bytes).next_multiple_of(8);
            let piece = self.try_buffer(&wgpu::BufferDescriptor {
                label: Some("bloom piece"),
                size: bytes,
                usage: storage | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })?;
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom build"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: a_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: piece.as_entire_binding() },
                ],
            });
            let mut band = first;
            while band < end {
                let band_end = (band + band_regions).min(end);
                let block = [
                    modulus as u32,
                    (modulus >> 32) as u32,
                    shape.shift,
                    shape.region_words,
                    shape.k,
                    a.len() as u32,
                    b.len() as u32,
                    band as u32,
                    band_end as u32,
                    first as u32,
                ];
                // Written before this band's dispatch and after the last's,
                // as the queue runs writes and submissions in order.
                self.queue.write_buffer(&params, 0, words_as_bytes(&block));
                let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bloom build") });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("bloom build"), timestamp_writes: None });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(x, y, 1);
                }
                self.queue.submit([encoder.finish()]);
                band = band_end;
            }
            wait("building a Bloom filter")?;
            building += clock.elapsed();
            let clock = Instant::now();
            let at = first as u64 * region_bytes;
            let valid = (end - first) as u64 * region_bytes;
            let mut done = 0u64;
            while done < bytes {
                let len = BLOOM_READ_BYTES.min(bytes - done);
                let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bloom readback") });
                encoder.copy_buffer_to_buffer(&piece, done, &read, 0, len);
                self.queue.submit([encoder.finish()]);
                let (sender, receiver) = std::sync::mpsc::channel();
                read.map_async(wgpu::MapMode::Read, 0..len, move |result| {
                    let _ = sender.send(result);
                });
                wait("reading a Bloom filter back")?;
                receiver
                    .recv()
                    .map_err(|_| err("the GPU never returned a Bloom filter"))?
                    .map_err(|e| err(format!("could not read a Bloom filter back ({e})")))?;
                {
                    let view = read.get_mapped_range(0..len).map_err(|e| err(format!("could not read a Bloom filter back ({e})")))?;
                    let take = len.min(valid.saturating_sub(done)) as usize;
                    let to = (at + done) as usize;
                    out_bytes[to..to + take].copy_from_slice(&view[..take]);
                }
                read.unmap();
                done += len;
            }
            reading += clock.elapsed();
            first = end;
        }
        self.check_lost()?;
        if cfg!(test) && std::env::var_os("PALSEARCH_SHOW_BLOOM").is_some() {
            eprintln!(
                "  Bloom filter of {} MB: built in {:.2}s, read back in {:.2}s",
                out.len() >> 17,
                building.as_secs_f64(),
                reading.as_secs_f64()
            );
        }
        Ok(out)
    }

    /// The bounce buffer for bitmap uploads, made once.
    fn staging(&self) -> Result<wgpu::Buffer, GpuError> {
        let mut staging = lock(&self.staging);
        if let Some(buffer) = staging.as_ref() {
            return Ok(buffer.clone());
        }
        let buffer = self.try_buffer(&wgpu::BufferDescriptor {
            label: Some("bitmap staging"),
            size: STAGING_BYTES,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })?;
        *staging = Some(buffer.clone());
        Ok(buffer)
    }

    /// The lanes' buffers, with node buffers of `node_bytes` each if they can
    /// be had, otherwise of the next size down that can. Kept from job to job
    /// and remade only when the size changes, with every lane held.
    fn fixed_buffers(&self, node_bytes: u64) -> Result<FixedBuffers, GpuError> {
        let mut fixed = lock(&self.fixed);
        if let Some(buffers) = fixed.as_ref() {
            if buffers.node_bytes == node_bytes {
                return Ok(buffers.clone());
            }
        }
        let _lanes = AllLanes::take(self);
        // Let the old ones go first, so the new ones have their memory.
        *fixed = None;
        let storage = wgpu::BufferUsages::STORAGE;
        let counter_words = COUNTER_HEAD + 3 * MAX_LEAVES + LEVEL_WORDS;
        let lane = |size: u64| -> Result<Lane, GpuError> {
            let nodes = |label: &str| {
                self.try_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: storage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            Ok(Lane {
                params: self.buffer("params", &[0u32; P_CAPACITY + 16], storage),
                roots: self.try_buffer(&wgpu::BufferDescriptor {
                    label: Some("subtree roots"),
                    size: (MAX_BATCH_ITEMS * root_words(GPU_SIZES[GPU_SIZES.len() - 1]) * 4) as u64,
                    usage: storage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })?,
                indirect: [
                    self.buffer("indirect a", &[0, 1, 1, 0, 0], storage | wgpu::BufferUsages::INDIRECT),
                    self.buffer("indirect b", &[0, 1, 1, 0, 0], storage | wgpu::BufferUsages::INDIRECT),
                ],
                nodes: [nodes("nodes a")?, nodes("nodes b")?],
                counters: self.buffer("counters", &vec![0u32; counter_words], storage | wgpu::BufferUsages::COPY_SRC),
                readback: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("counters read"),
                    size: (counter_words * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            })
        };
        let sizes = NODE_SIZES.iter().map(|&size| size.min(self.largest_node()) / 4 * 4).filter(|&size| size <= node_bytes);
        let mut last = None;
        for size in sizes {
            let lanes: Result<Vec<Lane>, GpuError> = (0..LANES).map(|_| lane(size)).collect();
            match lanes {
                Ok(lanes) => {
                    let lanes: [Lane; LANES] = lanes.try_into().unwrap_or_else(|_| unreachable!());
                    let buffers = FixedBuffers { lanes, node_bytes: size };
                    *fixed = Some(buffers.clone());
                    return Ok(buffers);
                }
                Err(error) => last = Some(error),
            }
        }
        Err(last.unwrap_or_else(|| err("no node buffer size fits this GPU")))
    }

    /// The tree's residue bitmaps on the GPU, at most `cap` bytes of them.
    /// They stay in VRAM, and the next job reuses them when its alphabet,
    /// length, layers and cap are the same: families 5 and 7, and 9 and F, run
    /// back to back with equal bitmaps.
    fn bitmaps_for(&self, tree: &Tree, room: u64, cap: u64, stop: &dyn Fn() -> bool) -> Result<GpuBitmaps, GpuError> {
        let key = BitmapKey {
            alphabet: tree.alphabet,
            n: tree.n,
            cuts: tree.cuts.iter().map(|cut| (cut.depth, cut.j, cut.bloom)).collect(),
            room,
            cap,
        };
        let mut cache = lock(&self.bitmaps);
        let reuse = !(cfg!(test) && std::env::var("PALSEARCH_NO_REUSE").is_ok());
        if let Some((Some(cached), bitmaps)) = cache.as_ref() {
            if *cached == key && reuse {
                return Ok(bitmaps.clone());
            }
        }
        let (used, placed) = place_bitmaps(tree, room, self.bitmap_buffers, cap);
        let staging = self.staging()?;
        // Refilling waits for any batch still reading the old contents, and
        // makes trees prepared with them refuse to run.
        let _lanes = AllLanes::take(self);
        let generation = self.bitmap_generation.fetch_add(1, Ordering::SeqCst) + 1;
        // Reuse buffers that still fit; free the rest *before* allocating
        // replacements so peak VRAM does not briefly hold both sets (that was
        // OOMing at max binding size ~2047 MB on a card that is already full).
        let old = cache.take().map(|(_, bitmaps)| bitmaps.buffers).unwrap_or_default();
        let mut kept: Vec<Option<wgpu::Buffer>> = old.into_iter().map(Some).collect();
        kept.resize(self.bitmap_buffers, None);
        let mut buffers: Vec<wgpu::Buffer> = Vec::with_capacity(self.bitmap_buffers);
        for b in 0..self.bitmap_buffers {
            let need = used[b].max(8);
            let size = need.next_multiple_of(BITMAP_ROUND).min(room / 8 * 8).max(need);
            if let Some(buffer) = kept[b].take() {
                if buffer.size() >= need {
                    buffers.push(buffer);
                    continue;
                }
                drop(buffer);
            }
            buffers.push(self.try_buffer(&wgpu::BufferDescriptor {
                label: Some("bitmap"),
                // Rounded up so the next job's slightly larger set still fits.
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })?);
        }
        drop(kept);
        let clock = Instant::now();
        for (cut, place) in tree.cuts.iter().zip(&placed) {
            let Some(place) = *place else {
                continue;
            };
            // A split table goes one piece to each buffer of its run.
            let bytes = as_bytes(&cut.bits);
            let pieces: Vec<&[u8]> = if place.chunk == 0 { vec![bytes] } else { bytes.chunks(place.chunk * 4).collect() };
            for (i, piece) in pieces.into_iter().enumerate() {
                let offset = place.words as u64 * 4;
                if let Err(error) = self.upload(&staging, &buffers[place.bin + i], offset, piece, stop) {
                    // Keep the buffers for the next job; their contents match nothing.
                    *cache = Some((None, GpuBitmaps { buffers, placed: Vec::new(), generation }));
                    return Err(error);
                }
            }
        }
        let bytes: u64 = used.iter().sum();
        let secs = clock.elapsed().as_secs_f64();
        if bytes > 0 && secs > 0.0 {
            self.upload_rate.store((bytes as f64 / secs) as u64, Ordering::Relaxed);
        }
        let bitmaps = GpuBitmaps { buffers, placed, generation };
        *cache = Some((Some(key), bitmaps.clone()));
        Ok(bitmaps)
    }

    /// Copy `data` to `target` at `offset` through the staging buffer, one
    /// chunk at a time, giving up as soon as `stop` returns true.
    fn upload(
        &self,
        staging: &wgpu::Buffer,
        target: &wgpu::Buffer,
        offset: u64,
        data: &[u8],
        stop: &dyn Fn() -> bool,
    ) -> Result<(), GpuError> {
        for (i, chunk) in data.chunks(STAGING_BYTES as usize).enumerate() {
            if stop() {
                return Err(err("the job ended before its bitmaps were on the GPU"));
            }
            let len = chunk.len() as u64;
            let (sender, receiver) = std::sync::mpsc::channel();
            staging.map_async(wgpu::MapMode::Write, 0..len, move |result| {
                let _ = sender.send(result);
            });
            self.device
                .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })
                .map_err(|e| err(format!("the GPU stopped responding ({e})")))?;
            receiver
                .recv()
                .map_err(|_| err("the GPU never mapped its staging buffer"))?
                .map_err(|e| err(format!("could not map the GPU staging buffer ({e})")))?;
            {
                let mut view = staging
                    .get_mapped_range_mut(0..len)
                    .map_err(|e| err(format!("could not write to the GPU staging buffer ({e})")))?;
                view.copy_from_slice(chunk);
            }
            staging.unmap();
            let mut encoder =
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bitmap upload") });
            encoder.copy_buffer_to_buffer(staging, 0, target, offset + i as u64 * STAGING_BYTES, len);
            self.queue.submit([encoder.finish()]);
        }
        self.check_lost()
    }

    /// About how long getting `tree` onto the GPU would take: uploading its
    /// bitmaps, unless they are already there.
    pub fn setup_time(&self, tree: &Tree) -> Duration {
        let room = self.max_binding.min(self.max_buffer);
        let (plan, _) = self.plan_for(tree);
        let cache = lock(&self.bitmaps);
        if let Some((Some(cached), _)) = cache.as_ref() {
            if cached.alphabet == tree.alphabet
                && cached.n == tree.n
                && cached.room == room
                && cached.cap == plan.bitmap_cap
                && cached.cuts.iter().copied().eq(tree.cuts.iter().map(|cut| (cut.depth, cut.j, cut.bloom)))
            {
                return Duration::ZERO;
            }
        }
        drop(cache);
        let (used, _) = place_bitmaps(tree, room, self.bitmap_buffers, plan.bitmap_cap);
        let rate = self.upload_rate.load(Ordering::Relaxed).max(1);
        Duration::from_secs_f64(used.iter().sum::<u64>() as f64 / rate as f64)
    }

    fn buffer(&self, label: &str, words: &[u32], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = (words.len().max(1) * 4) as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !words.is_empty() {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.queue.write_buffer(&buffer, 0, &bytes);
        }
        buffer
    }

    /// Wait until `lane` is free, then hold it. Wakes periodically so a halt
    /// can still make progress if the holder is stuck.
    fn take_lane(&self, lane: usize) {
        let mut busy = lock(&self.lanes_busy);
        while busy[lane] {
            let (guard, _) = self
                .lane_freed
                .wait_timeout(busy, Duration::from_millis(50))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            busy = guard;
        }
        busy[lane] = true;
    }

    fn give_lane(&self, lane: usize) {
        lock(&self.lanes_busy)[lane] = false;
        self.lane_freed.notify_all();
    }

    /// Clear busy-lane flags so a wedged stream does not block teardown forever.
    pub fn force_free_lanes(&self) {
        let mut busy = lock(&self.lanes_busy);
        for slot in busy.iter_mut() {
            *slot = false;
        }
        self.lane_freed.notify_all();
    }

    /// Destroy the device, as a driver reset would, to test the recovery.
    #[cfg(test)]
    pub fn lose(&self) {
        self.device.destroy();
    }

    fn check_lost(&self) -> Result<(), GpuError> {
        if self.lost.load(Ordering::SeqCst) {
            Err(err("the GPU device was lost"))
        } else {
            Ok(())
        }
    }

    /// Whether this tree can run on the GPU. Families 5, 7, 9 and F only
    /// (`base == 4`), and only once the tree is deep enough to fill a batch.
    /// Families 1 and 3 die out in a few levels, so they never come here.
    pub fn suits(tree: &Tree) -> bool {
        tree.base == 4 && tree.f >= 8 && size_index(tree.dl * 2).is_some()
    }

    /// Upload one job's tables and as many of its residue bitmaps as fit.
    pub fn prepare(self: &Arc<Self>, tree: &Arc<Tree>) -> Result<GpuTree, GpuError> {
        self.prepare_unless(tree, &|| false)
    }

    /// `prepare`, giving up with an error as soon as `stop` returns true.
    /// Uploading the bitmaps is the slow part, and it checks between layers.
    pub fn prepare_unless(self: &Arc<Self>, tree: &Arc<Tree>, stop: &dyn Fn() -> bool) -> Result<GpuTree, GpuError> {
        if !Self::suits(tree) {
            return Err(err("this job is too small or too sparse for the GPU"));
        }
        self.check_lost()?;
        let f = tree.f;
        let levels = self.levels();
        let d0 = f.saturating_sub(levels).max(tree.start);
        let dl = tree.dl * 2;
        let size = size_index(dl).ok_or_else(|| err("this job's numbers are too long for the GPU shaders"))?;
        let size = match std::env::var("PALSEARCH_GPU_SIZE").ok().and_then(|text| text.parse::<usize>().ok()) {
            Some(forced) if cfg!(test) => size.max(forced),
            _ => size,
        };
        // Depth → layer index for the shader (`CUT_MAP` in gpu.wgsl). Depths
        // past this still fall through as "no cut"; GPU lengths stay under it.
        const CUT_MAP: usize = 160;
        let mut tables: Vec<u32> = vec![u32::MAX; CUT_MAP];
        let limbs9 = |x: &[u64; MAX_DL]| -> Vec<u32> {
            let mut out = Vec::with_capacity(dl);
            for &limb in x.iter().take(tree.dl) {
                out.push((limb % 1_000_000_000) as u32);
                out.push((limb / 1_000_000_000) as u32);
            }
            out.truncate(dl);
            out
        };
        let off_w = tables.len();
        for k in 0..f {
            for d in 0..4 {
                if d < tree.base {
                    tables.extend(limbs9(&tree.w[k][d]));
                } else {
                    tables.extend(std::iter::repeat_n(0, dl));
                }
            }
        }
        let off_r = tables.len();
        for k in 0..=f {
            tables.extend(limbs9(&tree.r[k]));
        }
        let quad = |x: u128| [x as u32, (x >> 32) as u32, (x >> 64) as u32, (x >> 96) as u32];
        let off_lowc = tables.len();
        for k in 0..f {
            for d in 0..4 {
                tables.extend(quad(if d < tree.base { tree.lowc[k][d] } else { 0 }));
            }
        }
        let off_pow2 = tables.len();
        for row in &tree.pow_digit {
            for &value in row {
                tables.extend(quad(value));
            }
        }
        let off_kb = tables.len();
        tables.extend(tree.kb.iter().copied());
        let off_pow10 = tables.len();
        let mut power = 1u32;
        for _ in 0..10 {
            tables.push(power);
            power = power.wrapping_mul(10);
        }

        let room = self.max_binding.min(self.max_buffer);
        let (plan, wanted) = self.plan_for(tree);
        let mut node_bytes = plan.node_bytes;
        let bucket_job = std::env::var("PALSEARCH_BUCKETED").as_deref() == Ok("1")
            && tree.cuts.first().is_some_and(|c| c.bloom.is_some() && c.bits.len() * 8 >= (2 << 30));
        if bucket_job {
            node_bytes = node_bytes.min(512 << 20);
        }
        let held = lock(&self.fixed).as_ref().map(|fixed| fixed.node_bytes);
        // Smaller node buffers are made first, to free memory for the bitmaps;
        // larger ones after, once the bitmaps have what they need.
        if held.is_some_and(|held| held > node_bytes) {
            self.fixed_buffers(node_bytes)?;
        }
        let bitmaps = match self.bitmaps_for(tree, room, plan.bitmap_cap, stop) {
            Err(error) if error.0.starts_with("out of GPU memory") => {
                // Free everything we can, then retry with the smallest nodes.
                self.release_cached_buffers();
                node_bytes = self.largest_node().min(*NODE_SIZES.last().unwrap());
                self.fixed_buffers(node_bytes)?;
                self.bitmaps_for(tree, room, plan.bitmap_cap, stop)?
            }
            other => other?,
        };
        let fixed = self.fixed_buffers(node_bytes)?;
        self.note_plan(MemoryPlan { node_bytes: fixed.node_bytes, ..plan }, wanted);
        let mut layers: Vec<[u32; LAYER_WORDS]> = Vec::new();
        let mut moduli = Vec::new();
        for (cut, place) in tree.cuts.iter().zip(&bitmaps.placed) {
            let Some(place) = *place else {
                continue;
            };
            if cut.j > LEAD_DIGITS {
                return Err(err(format!("a 5^{} layer needs more leading digits than a GPU node keeps", cut.j)));
            }
            let off_pow5 = tables.len();
            for t in 0..cut.j as usize {
                for d in 0..10 {
                    let value = tree.pow5_digit[t][d] % cut.modulus;
                    tables.extend([value as u32, (value >> 32) as u32]);
                }
            }
            let off_c5 = tables.len();
            for k in 0..f {
                for d in 0..4 {
                    let value = if d < tree.base { mod_p5(&tree.w[k][d]) % cut.modulus } else { 0 };
                    tables.extend([value as u32, (value >> 32) as u32]);
                }
            }
            layers.push([
                cut.depth as u32,
                cut.j,
                cut.modulus as u32,
                (cut.modulus >> 32) as u32,
                off_pow5 as u32,
                off_c5 as u32,
                place.words as u32,
                place.bin as u32,
                place.chunk as u32,
                cut.bloom.map_or(0, |shape| shape.shift | shape.k << 8),
                cut.bloom.map_or(0, |shape| shape.region_words),
            ]);
            moduli.push(cut.modulus);
        }
        for (i, layer) in layers.iter().enumerate() {
            let depth = layer[0] as usize;
            assert!(depth < CUT_MAP, "cut depth {depth} does not fit the GPU cut map");
            tables[depth] = i as u32;
        }
        // Path-group tables: each 4 GPU levels under `d0` get 4^4 = 256 summed
        // weight rows (limbs + low 128), so `rebuild` / `lo5_of` do one add per
        // group instead of one per level. Digit 0 adds nothing (hex digit 0).
        const PATH_GROUP: usize = 4;
        const PATH_CODES: usize = 256;
        let path_groups = (f - d0).div_ceil(PATH_GROUP);
        let path_stride = dl + 4;
        let off_path = tables.len();
        for g in 0..path_groups {
            let g0 = d0 + g * PATH_GROUP;
            for code in 0..PATH_CODES {
                let mut digits = [0usize; PATH_GROUP];
                let mut c = code;
                for i in (0..PATH_GROUP).rev() {
                    digits[i] = c & 3;
                    c >>= 2;
                }
                let mut sum = vec![0u32; dl];
                let mut low = 0u128;
                for (i, &d) in digits.iter().enumerate() {
                    let k = g0 + i;
                    if k >= f || d == 0 {
                        continue;
                    }
                    let add = limbs9(&tree.w[k][d]);
                    let mut carry = 0u32;
                    for j in 0..dl {
                        let s = sum[j] as u64 + add[j] as u64 + carry as u64;
                        if s >= 1_000_000_000 {
                            sum[j] = (s - 1_000_000_000) as u32;
                            carry = 1;
                        } else {
                            sum[j] = s as u32;
                            carry = 0;
                        }
                    }
                    low = low.wrapping_add(tree.lowc[k][d]);
                }
                tables.extend(&sum);
                tables.extend(quad(low));
            }
        }
        let off_path5 = tables.len();
        for g in 0..path_groups {
            let g0 = d0 + g * PATH_GROUP;
            for (layer_i, &modulus) in moduli.iter().enumerate() {
                let off_c5 = layers[layer_i][5] as usize;
                for code in 0..PATH_CODES {
                    let mut digits = [0usize; PATH_GROUP];
                    let mut c = code;
                    for i in (0..PATH_GROUP).rev() {
                        digits[i] = c & 3;
                        c >>= 2;
                    }
                    let mut r = 0u128;
                    let modulus = modulus as u128;
                    for (i, &d) in digits.iter().enumerate() {
                        let k = g0 + i;
                        if k >= f || d == 0 {
                            continue;
                        }
                        let at = off_c5 + (k * 4 + d) * 2;
                        let add = tables[at] as u128 | ((tables[at + 1] as u128) << 32);
                        r = (r + add) % modulus;
                    }
                    tables.push(r as u32);
                    tables.push((r >> 32) as u32);
                }
            }
        }
        if (tables.len() * 4) as u64 > self.max_binding {
            return Err(err("the job's tables are larger than one GPU storage binding"));
        }
        let stride = NODE_WORDS;
        let mut params = vec![
            f as u32,
            0,
            tree.base as u32,
            dl as u32,
            0,
            MAX_LEAVES as u32,
            stride as u32,
            layers.len() as u32,
            off_w as u32,
            off_r as u32,
            off_lowc as u32,
            off_pow2 as u32,
            off_kb as u32,
            off_pow10 as u32,
        ];
        for layer in &layers {
            params.extend(layer);
        }
        params.resize(P_CAPACITY, 0);
        let capacity = (fixed.node_bytes / (stride as u64 * 4)) as u32;
        params.push(capacity);
        params.push(0);
        // `P_ITEM_BASE`, set for each batch.
        params.push(0);
        // Path-group table: offset, words per code (limbs+low128), lo5 offset, group count.
        params.push(off_path as u32);
        params.push(path_stride as u32);
        params.push(off_path5 as u32);
        params.push(path_groups as u32);
        let win = window_start(tree, d0, dl);
        let use_window = win.is_some()
            && self.window_pipelines[0].is_some()
            && (!self.int64 || self.window_pipelines[1].is_some());
        let (win0, nwin) = if use_window { (win.unwrap(), WIN_LIMBS as u32) } else { (0, dl as u32) };
        params.push(win0);
        params.push(nwin);

        let k_last = f;
        let tables = self.buffer("tables", &tables, wgpu::BufferUsages::STORAGE);
        let generation = bitmaps.generation;
        let bitmaps = bitmaps.buffers;
        let lanes = self.tree_lanes(&fixed, &tables, &bitmaps);
        let addr = layers.first().map(|layer| (layer[6], layer[7], layer[8])).unwrap_or((0, 0, 0));
        let bucketed = bucket_job.then(|| Bucketed::try_new(self, tree, d0, k_last, size, &fixed, &tables, &bitmaps, capacity as usize, addr)).flatten();
        Ok(GpuTree {
            gpu: self.clone(),
            tree: tree.clone(),
            d0,
            k_last,
            levels,
            dl,
            use_window,
            size,
            params,
            capacity: capacity as usize,
            node_bytes: fixed.node_bytes,
            lanes,
            tables,
            bitmaps,
            plan,
            last_check: Instant::now(),
            profile: None,
            flight: Default::default(),
            moduli,
            generation,
            batch: 1 << 12,
            frontier_secs: 0.0,
            gpu_secs: 0.0,
            gpu_nodes: 0,
            stats: StreamStats::default(),
            bucketed,
        })
    }

    /// Each lane's bind groups for one job's tables and bitmaps.
    fn tree_lanes(&self, fixed: &FixedBuffers, tables: &wgpu::Buffer, bitmaps: &[wgpu::Buffer]) -> [TreeLane; LANES] {
        let lane = |lane: &Lane| {
            // Side 0 reads `nodes[0]` with its size in `indirect[0]`, and writes
            // the children to `nodes[1]` and their dispatch size to `indirect[1]`.
            let bind = |side: usize| {
                let (input, output) = (&lane.nodes[side], &lane.nodes[1 - side]);
                let mut entries = vec![
                    wgpu::BindGroupEntry { binding: 0, resource: lane.params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tables.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: input.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: output.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: lane.counters.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: lane.indirect[1 - side].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: lane.indirect[side].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 13, resource: lane.roots.as_entire_binding() },
                ];
                entries.extend(
                    bitmaps
                        .iter()
                        .zip(BITMAP_BINDINGS)
                        .map(|(buffer, binding)| wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }),
                );
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("palsearch level"),
                    layout: &self.layout_main,
                    entries: &entries,
                })
            };
            TreeLane { buffers: lane.clone(), binds: [bind(0), bind(1)] }
        };
        std::array::from_fn(|i| lane(&fixed.lanes[i]))
    }

    /// Tell the user when a job's memory plan differs from the last job's:
    /// the budget changed, or a job's bitmaps no longer all fit.
    fn note_plan(&self, plan: MemoryPlan, wanted: u64) {
        let mut last = lock(&self.last_plan);
        let changed = last.is_some_and(|last| last.node_bytes != plan.node_bytes);
        let capped = wanted > plan.bitmap_cap;
        if changed || (capped && last.is_none_or(|last| last.bitmap_cap != plan.bitmap_cap)) {
            let budget = plan.limit.map_or("unknown".to_string(), |limit| format!("{:.1} GB", limit as f64 / (1u64 << 30) as f64));
            crate::note(format!(
                "{}: node buffers now {} MB each{} (usable GPU memory {budget}).",
                self.name,
                plan.node_bytes >> 20,
                if capped { "; some residue bitmaps left to the CPU" } else { "" }
            ));
        }
        *last = Some(plan);
    }
}

/// Test overrides for one card: a memory budget in bytes (0 for the real
/// one), a budget-change signal, a size above which buffers fail as if out of
/// memory, and a bitmap buffer that fails that way once.
#[cfg(test)]
#[derive(Default)]
pub struct TestMemory {
    pub budget: AtomicU64,
    pub budget_changed: AtomicBool,
    pub fail_above: AtomicU64,
    pub fail_bitmap_once: AtomicBool,
}

/// A batch's results as read back: the head words, the leaves found as
/// `(item, offset)`, and each depth's node count when profiling.
struct Readback {
    head: [u32; COUNTER_HEAD],
    leaves: Vec<(usize, u64)>,
    levels: Vec<u32>,
}

/// Per-level timings, for profiling: each lane's timestamp queries and the
/// buffers they are read back through, and the totals so far by depth.
struct Profile {
    queries: [wgpu::QuerySet; LANES],
    resolved: [wgpu::Buffer; LANES],
    read: [wgpu::Buffer; LANES],
    secs: Vec<f64>,
    nodes: Vec<u64>,
    batches: u64,
}

/// One lane's buffers as one job binds them.
struct TreeLane {
    buffers: Lane,
    /// `binds[0]` reads `nodes[0]` and writes `nodes[1]` and `indirect[1]`;
    /// `binds[1]` the reverse.
    binds: [wgpu::BindGroup; 2],
}

/// Where the GPU stream's time went, for tuning.
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamStats {
    /// Time in `stream`.
    pub wall_secs: f64,
    /// Time in `stream` with at least one batch in flight: roughly, the GPU busy.
    pub busy_secs: f64,
    pub batches: u64,
    pub units: u64,
    /// Subtrees handed to the GPU, and the nodes it searched below them.
    pub items: u64,
    pub gpu_nodes: u64,
    /// Batches whose widest level did not fit a node buffer, searched again in halves.
    pub overflows: u64,
    /// The stream thread's time: packing and submitting batches, waiting for
    /// results, re-checking leaves, and waiting for the helper's next unit.
    pub submit_secs: f64,
    pub wait_secs: f64,
    pub check_secs: f64,
    pub starved_secs: f64,
    pub leaves: u64,
    pub leaf_digest: u64,
}

/// One job's data on the GPU.
pub struct GpuTree {
    gpu: Arc<Gpu>,
    tree: Arc<Tree>,
    /// Depth of the subtrees the GPU searches, and the last dispatched depth.
    pub d0: usize,
    k_last: usize,
    /// The GPU's level count when this job was prepared.
    levels: usize,
    dl: usize,
    /// The 8-limb window shader is the one `submit_packed` runs.
    use_window: bool,
    /// Which `GPU_SIZES` shader variant this job's numbers need.
    size: usize,
    params: Vec<u32>,
    /// Nodes each node buffer holds, and the buffers' size in bytes.
    capacity: usize,
    node_bytes: u64,
    lanes: [TreeLane; LANES],
    /// The job's tables and bitmaps, for binding again if the node buffers change.
    tables: wgpu::Buffer,
    bitmaps: Vec<wgpu::Buffer>,
    /// The memory plan the job was prepared with.
    plan: MemoryPlan,
    /// When the card's budget was last looked at.
    last_check: Instant,
    /// Level-by-level timing, when asked for.
    profile: Option<Profile>,
    /// Each lane's batch in flight, if any.
    flight: [Option<wgpu::SubmissionIndex>; LANES],
    moduli: Vec<u64>,
    /// Which fill of the shared bitmap buffers this tree was prepared with.
    generation: u64,
    /// Subtrees per batch, grown while the widest level stays well inside `capacity`.
    batch: usize,
    /// Time split, for tuning: CPU frontier, GPU round trips, and GPU node count.
    #[cfg_attr(not(test), allow(dead_code))]
    pub frontier_secs: f64,
    pub gpu_secs: f64,
    pub gpu_nodes: u64,
    pub stats: StreamStats,
    /// Bucketed probe of a multi-GB Bloom layer, when this job has one.
    bucketed: Option<Bucketed>,
}

const BUCKETS: u32 = 128;
const BUCKET_CAP: u32 = 550_000; // 128 * 550k = 70.4M probes (~845 MB across 3 buffers)
const MAX_PARENTS: u32 = 50_000_000; // 50M * 40 B = 2.00 GB, under the 2 GB buffer limit

/// GPU buffers for the bucketed Bloom probe. Several fields are never read
/// from Rust: they keep the buffers alive while the shaders use them.
#[allow(dead_code)]
struct Bucketed {
    k_bloom: usize,
    bits_base: u32,
    buf_base: u32,
    chunk: u32,
    b_w: wgpu::Buffer,
    b_mask: wgpu::Buffer,
    b_ref: wgpu::Buffer,
    b_parents: wgpu::Buffer,
    b_counts: wgpu::Buffer,
    b_counts_read: wgpu::Buffer,
    b_params: wgpu::Buffer,
    b_roots: wgpu::Buffer,
    stage1_pipe: [Option<wgpu::ComputePipeline>; 2],
    alloc_pipe: [Option<wgpu::ComputePipeline>; 2],
    copy_pipe: [Option<wgpu::ComputePipeline>; 2],
    gather_pipe: [Option<wgpu::ComputePipeline>; 2],
    gather_bg: wgpu::BindGroup,
    stage1_bg: wgpu::BindGroup,
    stage2_pipe: wgpu::ComputePipeline,
    indirect_pipe: wgpu::ComputePipeline,
    keep_pipe: [Option<wgpu::ComputePipeline>; 2],
    size_pipe: wgpu::ComputePipeline,
    size_bg: wgpu::BindGroup,
    probe_indirect: wgpu::Buffer,
    hit_ref: wgpu::Buffer,
    stage2_bg: wgpu::BindGroup,
    stage3_binds: [wgpu::BindGroup; 2],
}

const BUCKET_STAGE1_EXTRA: &str = r#"
@group(1) @binding(0) var<storage, read_write> b_w: array<u32>;
@group(1) @binding(1) var<storage, read_write> b_mask: array<u32>;
@group(1) @binding(2) var<storage, read_write> b_ref: array<u32>;
@group(1) @binding(3) var<storage, read_write> b_parents: array<u32>;
@group(1) @binding(4) var<storage, read_write> b_counts: array<atomic<u32>>;
@group(1) @binding(5) var<storage, read_write> b_out: array<u32>;
@group(1) @binding(6) var<uniform> b_params: vec4<u32>; // x=bucket_cap, y=ring_base, z=stage3_cap, w=item_base
@group(1) @binding(7) var<storage, read_write> hit_ref: array<u32>;

@compute @workgroup_size(1)
fn alloc_ring() {
    let n = min(level[3], 14000000u);
    let base = atomicAdd(&b_counts[128], n);
    atomicStore(&b_counts[142], base);
    if level[3] > 14000000u || base + n > 50000000u {
        atomicStore(&b_counts[130], 1u);
    }
}

@compute @workgroup_size(64)
fn copy_frontier(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let node = gid.y * groups.x * 64u + gid.x;
    if node >= level[3] || node >= 14000000u {
        return;
    }
    let src = node * params[P_STRIDE];
    let dst = (atomicLoad(&b_counts[142]) + node) * 10u;
    b_parents[dst] = input[src];
    b_parents[dst + 1u] = input[src + 1u];
    b_parents[dst + 2u] = input[src + 2u];
    b_parents[dst + 3u] = input[src + 3u];
    b_parents[dst + 4u] = input[src + 4u];
    b_parents[dst + 5u] = input[src + 5u];
    b_parents[dst + 6u] = input[src + 6u];
    b_parents[dst + 7u] = b_params.w + input[src + 7u];
    b_parents[dst + 8u] = input[src + 8u];
    b_parents[dst + 9u] = input[src + 9u];
}

@compute @workgroup_size(64)
fn stage1_emit(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let k = level[4];
    let stride = params[P_STRIDE];
    let node = gid.y * groups.x * 64u + gid.x;
    if node >= level[3] {
        return;
    }
    let at = node * stride;
    cur_m = input[at];
    cur_rev = vec4<u32>(input[at + 1u], input[at + 2u], input[at + 3u], input[at + 4u]);
    lead = vec2<u32>(input[at + 5u], input[at + 6u]);
    let item = input[at + 7u];
    let offset = vec2<u32>(input[at + 8u], input[at + 9u]);
    cur_item = item;
    cur_offset = offset;
    rebuild(k);
    var len = 0u;
    if !extend(k, &len) {
        return;
    }
    let keep = vec4<bool>(
        child_passes_2adic_fast(k, 0u, len),
        child_passes_2adic_fast(k, 1u, len),
        child_passes_2adic_fast(k, 2u, len),
        child_passes_2adic_fast(k, 3u, len),
    );
    if !any(keep) {
        return;
    }
    let l = layer_at(k + 1u);
    let global_item = b_params.w + item;
    if l == 0xffffffffu || cur_m < layer(l, L_J) {
        let kept_n = select(0u, 1u, keep.x) + select(0u, 1u, keep.y) + select(0u, 1u, keep.z) + select(0u, 1u, keep.w);
        let pruned_noncut = params[P_BASE] - kept_n;
        if pruned_noncut > 0u {
            let prev_lo = atomicAdd(&counters[3], pruned_noncut);
            if prev_lo + pruned_noncut < prev_lo {
                atomicAdd(&counters[4], 1u);
            }
        }
        let first = atomicAdd(&b_counts[129], kept_n);
        if first + kept_n <= b_params.z {
            var slot = first;
            for (var d = 0u; d < 4u; d++) {
                if keep[d] {
                    let o = slot * stride;
                    let co = mul4_add(offset, d);
                    b_out[o] = cur_m;
                    b_out[o + 1u] = cur_rev.x;
                    b_out[o + 2u] = cur_rev.y;
                    b_out[o + 3u] = cur_rev.z;
                    b_out[o + 4u] = cur_rev.w;
                    b_out[o + 5u] = lead.x;
                    b_out[o + 6u] = lead.y;
                    b_out[o + 7u] = global_item;
                    b_out[o + 8u] = co.x;
                    b_out[o + 9u] = co.y;
                    slot += 1u;
                }
            }
        } else {
            atomicStore(&b_counts[130], 1u);
        }
        return;
    }
    let p_slot = atomicLoad(&b_counts[142]) + node;
    if node >= 14000000u || p_slot >= 50000000u {
        atomicStore(&b_counts[130], 1u);
        return;
    }
    let modulus = layer_mod(l);
    let rev5 = rev5_of(l, cur_m);
    let lo5 = lo5_of(l, k);
    let c5 = layer(l, L_C5) + k * 8u;
    let shape = layer(l, L_SHAPE);
    let shift = shape & 255u;
    let region_words = layer(l, L_REGION);
    let k_bits = shape >> 8u;
    for (var d = 0u; d < 4u; d++) {
        if keep[d] {
            let shifted = select(lo5, addmod(lo5, pair(c5 + d * 2u), modulus), d > 0u);
            let t = submod(rev5, shifted, modulus);
            var region: u32;
            if shift >= 32u {
                region = t.y >> (shift - 32u);
            } else {
                region = (t.x >> shift) | (t.y << (32u - shift));
            }
            let w = region * region_words + mul_hi(fmix32(t.x ^ fmix32(t.y ^ 0x3c6ef372u)), region_words);
            let bits = fmix32(t.x ^ fmix32(t.y ^ 0xa54ff53au));
            var mask = 0u;
            for (var i = 0u; i < 6u; i++) {
                if i >= k_bits { break; }
                mask |= 1u << ((bits >> (5u * i)) & 31u);
            }
            let b = min(127u, w >> 23u);
            let slot = atomicAdd(&b_counts[b], 1u);
            if slot < b_params.x {
                let idx = b * b_params.x + slot;
                b_w[idx] = w;
                b_mask[idx] = mask;
                b_ref[idx] = (p_slot << 2u) | d;
            } else {
                atomicStore(&b_counts[130], 1u);
            }
        }
    }
}

@compute @workgroup_size(64)
fn gather_hit(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = gid.y * groups.x * 64u + gid.x;
    if i >= atomicLoad(&b_counts[140]) {
        return;
    }
    let r = hit_ref[i];
    let d = r & 3u;
    let po = (r >> 2u) * 10u;
    cur_m = b_parents[po];
    cur_rev = vec4<u32>(b_parents[po + 1u], b_parents[po + 2u], b_parents[po + 3u], b_parents[po + 4u]);
    lead = vec2<u32>(b_parents[po + 5u], b_parents[po + 6u]);
    let item = b_parents[po + 7u];
    let offset = vec2<u32>(b_parents[po + 8u], b_parents[po + 9u]);
    cur_item = item;
    cur_offset = offset;
    let k = atomicLoad(&b_counts[141]);
    rebuild(k);
    var len = 0u;
    if !extend(k, &len) {
        return;
    }
    let o = (atomicLoad(&b_counts[129]) + i) * params[P_STRIDE];
    let co = mul4_add(offset, d);
    b_out[o] = cur_m;
    b_out[o + 1u] = cur_rev.x;
    b_out[o + 2u] = cur_rev.y;
    b_out[o + 3u] = cur_rev.z;
    b_out[o + 4u] = cur_rev.w;
    b_out[o + 5u] = lead.x;
    b_out[o + 6u] = lead.y;
    b_out[o + 7u] = item;
    b_out[o + 8u] = co.x;
    b_out[o + 9u] = co.y;
}

@compute @workgroup_size(1)
fn keep_nodes() {
    let lo = atomicLoad(&counters[3]);
    let hi = atomicLoad(&counters[4]);
    let prev = atomicAdd(&b_counts[131], lo);
    if prev + lo < prev {
        atomicAdd(&b_counts[132], 1u);
    }
    atomicAdd(&b_counts[132], hi);
}
"#;

const BUCKET_STAGE2_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> buf0: array<u32>;
@group(0) @binding(1) var<storage, read> buf1: array<u32>;
@group(0) @binding(2) var<storage, read> b_w: array<u32>;
@group(0) @binding(3) var<storage, read> b_mask: array<u32>;
@group(0) @binding(4) var<storage, read> b_ref: array<u32>;
@group(0) @binding(5) var<storage, read> b_parents: array<u32>;
@group(0) @binding(6) var<storage, read_write> b_counts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> b_out: array<u32>;
@group(0) @binding(12) var<storage, read_write> hit_ref: array<u32>;
// [0] = bucket_cap, bits_base, chunk, bucket index
// [1] = buf_base, stage3_cap, unused, unused
@group(0) @binding(8) var<uniform> bp: array<vec4<u32>, 2>;

fn mul4_add(off: vec2<u32>, d: u32) -> vec2<u32> {
    let shifted = off.x << 2u;
    let new_lo = shifted + d;
    let carry = select(0u, 1u, new_lo < shifted);
    let new_hi = (off.y << 2u) + (off.x >> 30u) + carry;
    return vec2<u32>(new_lo, new_hi);
}

@compute @workgroup_size(64)
fn stage2_probe(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 64u + gid.x;
    let b = bp[0].w;
    let n = atomicLoad(&b_counts[b]);
    if i >= n { return; }
    let idx = b * bp[0].x + i;
    let w = b_w[idx];
    let mask = b_mask[idx];
    let chunk = bp[0].z;
    var buf = bp[1].x;
    var at = bp[0].y + w;
    if chunk != 0u {
        buf = bp[1].x + w / chunk;
        at = w % chunk;
    }
    var word: u32;
    if buf == 0u {
        word = buf0[at];
    } else if buf == 1u {
        word = buf1[at];
    } else {
        word = 0u;
    }
    if (word & mask) == mask {
        let i = atomicAdd(&b_counts[140], 1u);
        if i < 8000000u {
            hit_ref[i] = b_ref[idx];
        } else {
            atomicStore(&b_counts[130], 1u);
        }
    }
}

@group(0) @binding(9) var<storage, read_write> level_indirect: array<u32>;
@group(0) @binding(10) var<storage, read_write> out_counters: array<atomic<u32>>;

@compute @workgroup_size(1)
fn write_indirect() {
    let n = atomicLoad(&b_counts[129]) + atomicLoad(&b_counts[140]);
    let overflow = atomicLoad(&b_counts[130]);
    if overflow != 0u {
        atomicStore(&out_counters[2], 1u);
    }
    if overflow != 0u || n == 0u {
        level_indirect[0] = 1u;
        level_indirect[1] = 1u;
        level_indirect[2] = 1u;
        level_indirect[3] = 0u;
        level_indirect[4] = bp[1].z;
        return;
    }
    let needed = max(1u, (n + 63u) / 64u);
    let rows = max(1u, (needed + 65534u) / 65535u);
    level_indirect[0] = (needed + rows - 1u) / rows;
    level_indirect[1] = rows;
    level_indirect[2] = 1u;
    level_indirect[3] = n;
    level_indirect[4] = bp[1].z;
}
"#;

impl Bucketed {
    fn try_new(
        gpu: &Gpu,
        tree: &Tree,
        d0: usize,
        k_last: usize,
        size: usize,
        fixed: &FixedBuffers,
        tables: &wgpu::Buffer,
        bitmaps: &[wgpu::Buffer],
        capacity: usize,
        addr: (u32, u32, u32),
    ) -> Option<Self> {
        let cut = tree.cuts.first()?;
        if cut.bloom.is_none() || cut.bits.len() * 8 < (2 << 30) || cut.depth <= d0 || cut.depth >= k_last || bitmaps.len() < 2 {
            return None;
        }
        let device = &gpu.device;
        let probe_bytes = (BUCKETS as u64) * (BUCKET_CAP as u64) * 4;
        let parent_bytes = (MAX_PARENTS as u64) * 10 * 4;
        let mk = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let b_w = mk("b_w", probe_bytes, wgpu::BufferUsages::STORAGE);
        let b_mask = mk("b_mask", probe_bytes, wgpu::BufferUsages::STORAGE);
        let b_ref = mk("b_ref", probe_bytes, wgpu::BufferUsages::STORAGE);
        let b_parents = mk("b_parents", parent_bytes, wgpu::BufferUsages::STORAGE);
        let b_counts = mk("b_counts", 256 * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let b_counts_read = mk("b_counts_read", 256 * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let b_params = mk("b_params", 256 * 256, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let b_roots = mk("b_roots", 128 << 20, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let probe_indirect = mk("probe_indirect", 128 * 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT);
        let hit_ref = mk("hit_ref", 8 << 20, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);

        let rw = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let ro = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let uni = |binding, dyn_off| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: dyn_off, min_binding_size: std::num::NonZeroU64::new(if dyn_off { 32 } else { 16 }) },
            count: None,
        };

        let s1_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("s1_bgl"),
            entries: &[rw(0), rw(1), rw(2), rw(3), rw(4), rw(5), uni(6, false), rw(7)],
        });
        let stage1_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("s1_bg"),
            layout: &s1_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_mask.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_parents.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_counts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: fixed.lanes[0].nodes[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &b_params, offset: 0, size: std::num::NonZeroU64::new(16) }) },
                wgpu::BindGroupEntry { binding: 7, resource: hit_ref.as_entire_binding() },
            ],
        });
        let s1_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("s1_pl"),
            bind_group_layouts: &[Some(&gpu.layout_main), Some(&s1_bgl)],
            immediate_size: 0,
        });
        let limbs = GPU_SIZES[size];
        let mut stage1_pipe: [Option<wgpu::ComputePipeline>; 2] = [None, None];
        let mut alloc_pipe: [Option<wgpu::ComputePipeline>; 2] = [None, None];
        let mut copy_pipe: [Option<wgpu::ComputePipeline>; 2] = [None, None];
        let mut gather_pipe: [Option<wgpu::ComputePipeline>; 2] = [None, None];
        for width in gpu.widths() {
            let src = format!("{}\n{}", shader_source(width, limbs, gpu.bitmap_buffers), BUCKET_STAGE1_EXTRA);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("stage1_emit"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            stage1_pipe[width as usize] = Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("stage1_emit"),
                layout: Some(&s1_pl),
                module: &module,
                entry_point: Some("stage1_emit"),
                compilation_options: Default::default(),
                cache: None,
            }));
            alloc_pipe[width as usize] = Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("alloc_ring"),
                layout: Some(&s1_pl),
                module: &module,
                entry_point: Some("alloc_ring"),
                compilation_options: Default::default(),
                cache: None,
            }));
            copy_pipe[width as usize] = Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("copy_frontier"),
                layout: Some(&s1_pl),
                module: &module,
                entry_point: Some("copy_frontier"),
                compilation_options: Default::default(),
                cache: None,
            }));
            gather_pipe[width as usize] = Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gather_hit"),
                layout: Some(&s1_pl),
                module: &module,
                entry_point: Some("gather_hit"),
                compilation_options: Default::default(),
                cache: None,
            }));
        }

        let s2_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("s2_bgl"),
            entries: &[ro(0), ro(1), ro(2), ro(3), ro(4), ro(5), rw(6), rw(7), uni(8, true), rw(9), rw(10), rw(12)],
        });
        let stage2_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("s2_bg"),
            layout: &s2_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: bitmaps[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bitmaps[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_mask.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: b_parents.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: b_counts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: fixed.lanes[0].nodes[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &b_params, offset: 0, size: std::num::NonZeroU64::new(32) }) },
                wgpu::BindGroupEntry { binding: 9, resource: fixed.lanes[0].indirect[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: fixed.lanes[0].counters.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: hit_ref.as_entire_binding() },
            ],
        });
        let s2_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("s2_pl"),
            bind_group_layouts: &[Some(&s2_bgl)],
            immediate_size: 0,
        });
        let s2_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage2_probe"),
            source: wgpu::ShaderSource::Wgsl(BUCKET_STAGE2_WGSL.into()),
        });
        let stage2_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("stage2_probe"),
            layout: Some(&s2_pl),
            module: &s2_mod,
            entry_point: Some("stage2_probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let indirect_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("write_indirect"),
            layout: Some(&s2_pl),
            module: &s2_mod,
            entry_point: Some("write_indirect"),
            compilation_options: Default::default(),
            cache: None,
        });
        let size_src = r#"
@group(0) @binding(0) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> probe_indirect: array<u32>;
@compute @workgroup_size(128)
fn size_probes(@builtin(local_invocation_id) lid: vec3<u32>) {
    let b = lid.x;
    let n = atomicLoad(&counts[b]);
    let needed = max(1u, (n + 63u) / 64u);
    let rows = max(1u, (needed + 65534u) / 65535u);
    let at = b * 4u;
    probe_indirect[at] = select((needed + rows - 1u) / rows, 1u, n == 0u);
    probe_indirect[at + 1u] = select(rows, 1u, n == 0u);
    probe_indirect[at + 2u] = 1u;
}
"#;
        let size_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("size_bgl"),
            entries: &[rw(0), rw(1)],
        });
        let size_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("size_bg"),
            layout: &size_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b_counts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: probe_indirect.as_entire_binding() },
            ],
        });
        let size_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("size_pl"),
            bind_group_layouts: &[Some(&size_bgl)],
            immediate_size: 0,
        });
        let size_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("size_probes"),
            source: wgpu::ShaderSource::Wgsl(size_src.into()),
        });
        let size_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("size_probes"),
            layout: Some(&size_pl),
            module: &size_mod,
            entry_point: Some("size_probes"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut keep_pipe: [Option<wgpu::ComputePipeline>; 2] = [None, None];
        for width in gpu.widths() {
            let src = format!("{}\n{}", shader_source(width, limbs, gpu.bitmap_buffers), BUCKET_STAGE1_EXTRA);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("keep_nodes"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            keep_pipe[width as usize] = Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("keep_nodes"),
                layout: Some(&s1_pl),
                module: &module,
                entry_point: Some("keep_nodes"),
                compilation_options: Default::default(),
                cache: None,
            }));
        }

        // Stage 3 uses lane 0's node/counter/indirect buffers with `b_roots` as binding 12.
        let lane0 = &fixed.lanes[0];
        let bind_s3 = |side: usize| {
            let (input, output) = (&lane0.nodes[side], &lane0.nodes[1 - side]);
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: lane0.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tables.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bitmaps[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: input.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: output.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: lane0.counters.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: lane0.indirect[1 - side].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: lane0.indirect[side].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: b_roots.as_entire_binding() },
            ];
            for (b, &binding) in BITMAP_BINDINGS[1..gpu.bitmap_buffers].iter().enumerate() {
                entries.push(wgpu::BindGroupEntry { binding, resource: bitmaps[b + 1].as_entire_binding() });
            }
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("s3_main"),
                layout: &gpu.layout_main,
                entries: &entries,
            })
        };
        let stage3_binds = [bind_s3(0), bind_s3(1)];
        let dummy_in = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gather-in"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dummy_out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gather-out"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut gather_entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: lane0.params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: tables.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: bitmaps[0].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: dummy_in.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: dummy_out.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: lane0.counters.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: lane0.indirect[1].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 12, resource: lane0.indirect[0].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 13, resource: b_roots.as_entire_binding() },
        ];
        for (b, &binding) in BITMAP_BINDINGS[1..gpu.bitmap_buffers].iter().enumerate() {
            gather_entries.push(wgpu::BindGroupEntry { binding, resource: bitmaps[b + 1].as_entire_binding() });
        }
        let gather_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gather-main"),
            layout: &gpu.layout_main,
            entries: &gather_entries,
        });
        let _ = capacity;
        Some(Bucketed {
            k_bloom: cut.depth,
            bits_base: addr.0,
            buf_base: addr.1,
            chunk: addr.2,
            b_w,
            b_mask,
            b_ref,
            b_parents,
            b_counts,
            b_counts_read,
            b_params,
            b_roots,
            stage1_pipe,
            alloc_pipe,
            copy_pipe,
            gather_pipe,
            gather_bg,
            stage1_bg,
            stage2_pipe,
            indirect_pipe,
            keep_pipe,
            size_pipe,
            size_bg,
            probe_indirect,
            hit_ref,
            stage2_bg,
            stage3_binds,
        })
    }
}

impl Drop for GpuTree {
    fn drop(&mut self) {
        self.drain();
    }
}

/// What the GPU returned for a batch of subtrees.
pub struct GpuOutput {
    /// `(item, offset within the item's subtree)` of leaves that passed the 2-adic test.
    pub leaves: Vec<(usize, u64)>,
    pub nodes: u64,
}

/// A batch whose widest level did not fit: the caller retries it in halves.
const OVERFLOW: &str = "overflow";

/// Packs subtrees into the words the shader reads, for one job.
#[derive(Clone)]
pub struct Packer {
    /// GPU limbs per number, and the tree's base-10^18 limbs.
    dl: usize,
    tree_dl: usize,
    moduli: Vec<u64>,
}

impl Packer {
    /// `items` packed, numbered from `first`: the shader hands each leaf back
    /// with the number of the subtree it came from. Also returns each
    /// subtree's root words, `root_words(dl)` each: its number mod every
    /// layer's 5^j, its low 128 bits and its number, which the shader builds
    /// every node's from instead of each node carrying them.
    fn pack(&self, items: &[(State, u128)], first: usize) -> (Vec<u32>, Vec<u32>) {
        let quad = |x: u128| [x as u32, (x >> 32) as u32, (x >> 64) as u32, (x >> 96) as u32];
        let mut out = Vec::with_capacity(items.len() * NODE_WORDS);
        let mut roots = Vec::with_capacity(items.len() * root_words(self.dl));
        for (item, (st, _)) in items.iter().enumerate() {
            out.push(st.m);
            out.extend(quad(st.rev));
            out.extend(lead_digits(&st.lo[..self.tree_dl], st.m));
            out.push((first + item) as u32);
            out.push(0);
            out.push(0);
            let lo5 = mod_p5(&st.lo);
            let mut root_res = [0u32; ROOT_WORDS];
            let pre_rev5 = st.m >= LEAD_DIGITS;
            for (l, &modulus) in self.moduli.iter().enumerate() {
                let n = lo5 % modulus;
                root_res[2 * l] = n as u32;
                root_res[2 * l + 1] = (n >> 32) as u32;
                if pre_rev5 {
                    let r = st.rev5 % modulus;
                    root_res[2 * MAX_LAYERS + 2 * l] = r as u32;
                    root_res[2 * MAX_LAYERS + 2 * l + 1] = (r >> 32) as u32;
                } else {
                    root_res[2 * MAX_LAYERS + 2 * l] = 0;
                    root_res[2 * MAX_LAYERS + 2 * l + 1] = u32::MAX;
                }
            }
            for l in self.moduli.len()..MAX_LAYERS {
                root_res[2 * MAX_LAYERS + 2 * l + 1] = u32::MAX;
            }
            roots.extend(root_res);
            roots.extend(quad(st.low));
            roots.push(gpu_meta(&st.lo, self.tree_dl));
            let start = roots.len();
            for &limb in st.lo.iter().take(self.tree_dl) {
                roots.push((limb % 1_000_000_000) as u32);
                roots.push((limb / 1_000_000_000) as u32);
            }
            roots.resize(start + self.dl, 0);
        }
        (out, roots)
    }
}

/// The first `m` (at most `LEAD_DIGITS`) leading decimal digits of the
/// number with base-10^18 limbs `limbs`, lowest first, as the shader keeps
/// them: digit i times 10^(i mod 9), summed into word i / 9.
fn lead_digits(limbs: &[u64], m: u32) -> [u32; 2] {
    const LIMB: u32 = 18;
    let top = limbs.iter().rposition(|&limb| limb != 0).unwrap_or(0);
    let mut in_top = 1;
    while in_top < LIMB && limbs[top] >= 10u64.pow(in_top) {
        in_top += 1;
    }
    let len = top as u32 * LIMB + in_top;
    let mut out = [0u32; 2];
    for i in 0..m.min(LEAD_DIGITS).min(len) {
        let pos = len - 1 - i;
        let digit = (limbs[(pos / LIMB) as usize] / 10u64.pow(pos % LIMB) % 10) as u32;
        out[(i / 9) as usize] += digit * 10u32.pow(i % 9);
    }
    out
}

/// Words as the raw little-endian bytes a GPU buffer takes.
fn words_as_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and any byte is a valid u8; the endianness
    // check above makes these the bytes the shader expects.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

impl GpuTree {
    #[cfg(test)]
    pub fn batch(&self) -> usize {
        self.batch
    }

    #[cfg(test)]
    pub fn layers(&self) -> usize {
        self.moduli.len()
    }

    /// What packing subtrees for this job needs, to do it away from the GPU's thread.
    pub fn packer(&self) -> Packer {
        Packer { dl: self.dl, tree_dl: self.tree.dl, moduli: self.moduli.clone() }
    }

    /// Depth of the units to hand this job's GPU, for the node buffers it got.
    pub fn unit_depth(&self) -> usize {
        let extra = lock(&self.gpu.levels).feed_pull[self.size.min(3)] as usize;
        unit_depth_for(&self.tree, self.levels, self.capacity, extra)
    }

    /// Words per packed subtree, as per node.
    fn stride(&self) -> usize {
        NODE_WORDS
    }

    /// Root words per packed subtree.
    fn root_words(&self) -> usize {
        root_words(self.dl)
    }

    /// Read `lane`'s results back from the GPU, once its batch, `submission`,
    /// is done: the head words, the leaves found, and (if `words` reaches
    /// them) each depth's node count. Batches in other lanes keep running.
    fn read_counters(&self, lane: usize, submission: Option<wgpu::SubmissionIndex>, words: usize) -> Result<Readback, GpuError> {
        let gpu = &self.gpu;
        let readback = &self.lanes[lane].buffers.readback;
        let bytes = (words * 4) as u64;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, 0..bytes, move |result| {
            let _ = sender.send(result);
        });
        gpu.device
            .poll(wgpu::PollType::Wait { submission_index: submission, timeout: Some(Duration::from_secs(20)) })
            .map_err(|e| err(format!("the GPU stopped responding ({e})")))?;
        receiver
            .recv()
            .map_err(|_| err("the GPU never returned its results"))?
            .map_err(|e| err(format!("could not read the GPU results ({e})")))?;
        let view = readback.get_mapped_range(0..bytes).map_err(|e| err(format!("could not read the GPU results ({e})")))?;
        // Only the words in use are read: the leaf area is far larger than
        // the few leaves a batch finds.
        let word = |i: usize| u32::from_le_bytes([view[4 * i], view[4 * i + 1], view[4 * i + 2], view[4 * i + 3]]);
        let head = [word(0), word(1), word(2), word(3), word(4)];
        let found = (head[1] as usize).min(MAX_LEAVES);
        let leaves = (0..found)
            .map(|i| {
                let at = COUNTER_HEAD + 3 * i;
                (word(at) as usize, word(at + 1) as u64 | ((word(at + 2) as u64) << 32))
            })
            .collect();
        let level_at = COUNTER_HEAD + 3 * MAX_LEAVES;
        let levels = (level_at..words).map(word).collect();
        drop(view);
        readback.unmap();
        gpu.check_lost()?;
        Ok(Readback { head, leaves, levels })
    }

    /// Profile this job's batches level by level: each level's time on the
    /// GPU and its node count. `false` if the GPU can't time inside a pass.
    pub fn profile(&mut self, on: bool) -> bool {
        if !on {
            self.profile = None;
            return true;
        }
        if !self.gpu.timestamps {
            return false;
        }
        let stamps = (self.k_last + 2 - self.d0) as u32;
        let device = &self.gpu.device;
        let buffer = |label: &str, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: stamps as u64 * 8, usage, mapped_at_creation: false })
        };
        self.profile = Some(Profile {
            queries: std::array::from_fn(|_| {
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("level times"),
                    ty: wgpu::QueryType::Timestamp,
                    count: stamps,
                })
            }),
            resolved: std::array::from_fn(|_| buffer("level times", wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC)),
            read: std::array::from_fn(|_| buffer("level times read", wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)),
            secs: vec![0.0; self.tree.f + 1],
            nodes: vec![0; self.tree.f + 1],
            batches: 0,
        });
        true
    }

    /// Add a batch's level times and node counts to the profile.
    fn record_profile(&mut self, batch: Submitted, levels: &[u32]) -> Result<(), GpuError> {
        let stamps = self.k_last + 2 - self.d0;
        let period = self.gpu.queue.get_timestamp_period() as f64 * 1e-9;
        let Some(profile) = self.profile.as_mut() else {
            return Ok(());
        };
        let read = &profile.read[batch.lane];
        let (sender, receiver) = std::sync::mpsc::channel();
        read.map_async(wgpu::MapMode::Read, 0..(stamps * 8) as u64, move |result| {
            let _ = sender.send(result);
        });
        self.gpu
            .device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) })
            .map_err(|e| err(format!("the GPU stopped responding ({e})")))?;
        receiver.recv().map_err(|_| err("no level times"))?.map_err(|e| err(format!("no level times ({e})")))?;
        let view = read.get_mapped_range(0..(stamps * 8) as u64).map_err(|e| err(format!("no level times ({e})")))?;
        let times: Vec<u64> = view.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
        drop(view);
        read.unmap();
        for k in self.d0..=self.k_last {
            let i = k - self.d0;
            profile.secs[k] += times[i + 1].saturating_sub(times[i]) as f64 * period;
            profile.nodes[k] += if k == self.d0 { batch.items as u64 } else { levels.get(k).copied().unwrap_or(0) as u64 };
        }
        profile.batches += 1;
        Ok(())
    }

    /// The profile so far, a line per level: its share of the GPU's time, its
    /// time and nodes per batch, and the groups of 64 threads it runs.
    pub fn profile_report(&self) -> Vec<String> {
        let Some(profile) = &self.profile else {
            return vec!["no profile".to_string()];
        };
        let batches = profile.batches.max(1) as f64;
        let total: f64 = profile.secs.iter().sum();
        let mut lines = vec![format!(
            "{} batches, {:.2} ms of GPU time each; levels from depth {} to {}:",
            profile.batches,
            total / batches * 1e3,
            self.d0,
            self.k_last
        )];
        for k in self.d0..=self.k_last {
            let nodes = profile.nodes[k] as f64 / batches;
            lines.push(format!(
                "  depth {k:>3}: {:>5.1}% of the time, {:>8.1} µs, {:>10.0} nodes, {:>8.0} groups",
                profile.secs[k] / total.max(1e-12) * 100.0,
                profile.secs[k] / batches * 1e6,
                nodes,
                (nodes / WORKGROUP as f64).ceil()
            ));
        }
        lines
    }

    /// Most subtrees one batch may hold.
    pub fn batch_limit(&self) -> usize {
        self.batch.min(self.capacity).min(MAX_BATCH_ITEMS).max(1)
    }

    /// Start searching subtrees (states at depth `d0`, not yet tested) packed
    /// by this job's `Packer`, in a free lane: `packed` and `roots` hold
    /// the subtrees numbered `first` on. `collect` waits for the result;
    /// meanwhile the other lane can take another batch.
    pub fn submit_packed(&mut self, packed: &[u32], roots: &[u32], first: usize, width: IntWidth) -> Result<Submitted, GpuError> {
        let count = packed.len() / self.stride();
        if count > MAX_BATCH_ITEMS || roots.len() != count * self.root_words() {
            return Err(err("a batch's subtrees and roots don't match"));
        }
        let gpu = self.gpu.clone();
        gpu.check_lost()?;
        if !self.moduli.is_empty() && gpu.bitmap_generation.load(Ordering::SeqCst) != self.generation {
            return Err(err("another job's bitmaps have replaced this one's on the GPU"));
        }
        let pipelines = if self.use_window {
            self.gpu.window_pipelines[width as usize].as_ref()
        } else {
            self.gpu.pipelines[width as usize][self.size].as_ref()
        }
        .ok_or_else(|| err(format!("no {} shader for {} limbs on this GPU", width.name(), GPU_SIZES[self.size])))?;
        if count > self.capacity {
            return Err(err(OVERFLOW));
        }
        let lane = (0..LANES).find(|&lane| self.flight[lane].is_none()).ok_or_else(|| err("every GPU lane is in use"))?;
        gpu.take_lane(lane);
        let TreeLane { buffers, binds } = &self.lanes[lane];
        let mut params = self.params.clone();
        params[1] = self.d0 as u32;
        params[4] = count as u32;
        params[P_ITEM_BASE] = first as u32;
        gpu.queue.write_buffer(&buffers.params, 0, words_as_bytes(&params));
        gpu.queue.write_buffer(&buffers.nodes[0], 0, words_as_bytes(packed));
        gpu.queue.write_buffer(&buffers.roots, 0, words_as_bytes(roots));
        // The node total starts with this level; every later level is added on the GPU.
        gpu.queue.write_buffer(&buffers.counters, 0, words_as_bytes(&[0, 0, 0, count as u32, 0]));
        let done_at = ((COUNTER_HEAD + 3 * MAX_LEAVES + DONE_WORD) * 4) as u64;
        gpu.queue.write_buffer(&buffers.counters, done_at, words_as_bytes(&[0]));
        // At least one group, as the shader keeps every level, in rows of at
        // most `MAX_GROUPS`: see `next_level`.
        let needed = (count as u32).div_ceil(WORKGROUP).max(1);
        let rows = needed.div_ceil(MAX_GROUPS);
        let groups = needed.div_ceil(rows);
        gpu.queue.write_buffer(&buffers.indirect[0], 0, words_as_bytes(&[groups, rows, 1, count as u32, self.d0 as u32]));

        let words = self.result_words();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("palsearch") });
        {
            // One pass and one dispatch for every level. Each dispatch in a
            // compute pass is its own synchronisation scope, so the dispatch
            // whose last group of threads writes the next level's size
            // finishes before the dispatch that reads it.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("palsearch levels"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipelines.main);
            let profile = self.profile.as_ref().map(|profile| &profile.queries[lane]);
            let mut side = 0usize;
            for k in self.d0..=self.k_last {
                if let Some(queries) = profile {
                    pass.write_timestamp(queries, (k - self.d0) as u32);
                }
                pass.set_bind_group(0, &binds[side], &[]);
                pass.dispatch_workgroups_indirect(&buffers.indirect[side], 0);
                side ^= 1;
            }
            if let Some(queries) = profile {
                pass.write_timestamp(queries, (self.k_last + 1 - self.d0) as u32);
            }
        }
        encoder.copy_buffer_to_buffer(&buffers.counters, 0, &buffers.readback, 0, (words * 4) as u64);
        if let Some(profile) = &self.profile {
            let stamps = (self.k_last + 2 - self.d0) as u32;
            encoder.resolve_query_set(&profile.queries[lane], 0..stamps, &profile.resolved[lane], 0);
            encoder.copy_buffer_to_buffer(&profile.resolved[lane], 0, &profile.read[lane], 0, stamps as u64 * 8);
        }
        self.flight[lane] = Some(gpu.queue.submit([encoder.finish()]));
        Ok(Submitted { lane, items: count })
    }

    /// Counter words a batch's result is read from: the head and the leaves,
    /// and with profiling, each depth's node count.
    fn result_words(&self) -> usize {
        COUNTER_HEAD + 3 * MAX_LEAVES + if self.profile.is_some() { LEVEL_WORDS } else { 0 }
    }

    /// Wait for a batch `submit` started and read its result.
    pub fn collect(&mut self, batch: Submitted) -> Result<GpuOutput, GpuError> {
        let submission = self.flight[batch.lane].take();
        let counters = self.read_counters(batch.lane, submission, self.result_words());
        self.gpu.give_lane(batch.lane);
        let counters = counters?;
        if counters.head[2] != 0 {
            return Err(err(OVERFLOW));
        }
        if counters.head[1] as usize > MAX_LEAVES {
            return Err(err("more leaves than the GPU result buffer holds"));
        }
        let leaves = counters.leaves;
        let nodes = counters.head[3] as u64 | ((counters.head[4] as u64) << 32);
        if self.profile.is_some() {
            self.record_profile(batch, &counters.levels)?;
        }
        // A batch that fits grows until it fills about a quarter of a node buffer.
        if batch.items >= self.batch && nodes < self.capacity as u64 / 4 * (self.tree.f - self.d0) as u64 {
            self.batch = (self.batch * 2).min(1 << 20);
        }
        Ok(GpuOutput { leaves, nodes })
    }

    /// The smaller node buffer size the card's budget now calls for, if
    /// Windows has signalled a change since the last look and the budget no
    /// longer leaves room for the buffers held. Looks at most every 100 ms.
    fn shrink_wanted(&mut self) -> Option<u64> {
        if self.last_check.elapsed() < Duration::from_millis(100) {
            return None;
        }
        self.last_check = Instant::now();
        if !self.gpu.budget_changed() {
            return None;
        }
        let bitmaps: u64 = self.bitmaps.iter().map(|buffer| buffer.size()).sum();
        let plan = plan_memory(memory_limit(self.gpu.memory()), bitmaps, self.gpu.largest_node());
        (plan.node_bytes < self.node_bytes).then_some(plan.node_bytes)
    }

    /// Remake the node buffers at `node_bytes` each, once no batch is in
    /// flight. The job's bitmaps stay; the next job plans them again.
    fn shrink_nodes(&mut self, node_bytes: u64) -> Result<(), GpuError> {
        self.drain();
        let fixed = self.gpu.fixed_buffers(node_bytes)?;
        self.lanes = self.gpu.tree_lanes(&fixed, &self.tables, &self.bitmaps);
        self.node_bytes = fixed.node_bytes;
        self.capacity = (fixed.node_bytes / (self.stride() as u64 * 4)) as usize;
        self.params[P_CAPACITY] = self.capacity as u32;
        self.batch = self.batch.min(self.capacity);
        self.plan.node_bytes = fixed.node_bytes;
        *lock(&self.gpu.last_plan) = Some(self.plan);
        crate::note(format!(
            "{}: its memory budget dropped; node buffers now {} MB each for the rest of the job.",
            self.gpu.name,
            fixed.node_bytes >> 20
        ));
        Ok(())
    }

    /// Wait for every batch still in flight and let its lane go, its result unread.
    fn drain(&mut self) {
        for lane in 0..LANES {
            if let Some(submission) = self.flight[lane].take() {
                let _ = self
                    .gpu
                    .device
                    .poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(Duration::from_secs(20)) });
                self.gpu.give_lane(lane);
            }
        }
    }

    /// Search packed subtrees, numbered `base` on, and wait for the result,
    /// splitting the batch whenever a level overflows a node buffer. The
    /// leaves keep the numbers the subtrees were packed with.
    pub fn run_split(&mut self, packed: &[u32], roots: &[u32], base: usize, width: IntWidth) -> Result<GpuOutput, GpuError> {
        let count = packed.len() / self.stride();
        let result = self.submit_packed(packed, roots, base, width).and_then(|batch| self.collect(batch));
        match result {
            Err(e) if e.0 == OVERFLOW && count > 1 => {
                self.stats.overflows += 1;
                self.batch = (count / 2).max(1);
                let half = count / 2;
                let (words, root_words) = (half * self.stride(), half * self.root_words());
                let mut out = self.run_split(&packed[..words], &roots[..root_words], base, width)?;
                let rest = self.run_split(&packed[words..], &roots[root_words..], base + half, width)?;
                out.nodes += rest.nodes;
                out.leaves.extend(rest.leaves);
                Ok(out)
            }
            other => other,
        }
    }
}

/// Levels above the GPU's that a GPU unit spans, for node buffers holding
/// `capacity` nodes. Each unit's frontier is a batch of thousands of subtrees,
/// enough to fill the GPU at the top levels of a batch; a level further, and
/// too many batches outgrow the node buffers and have to be searched again in
/// halves. Measured on fixed slices at 104 and 120 hex digits: about two
/// levels more for each doubling of the capacity. With ~27 million nodes (1 GB
/// buffers) and the GPU kept fed, 19 was about 4% faster than 18 with no
/// overflows at 26 GPU levels; 19 with 27 GPU levels overflowed heavily.
fn unit_levels(capacity: usize) -> usize {
    match capacity {
        c if c >= 9_000_000 => 19,
        c if c >= 6_400_000 => 17,
        c if c >= 4_500_000 => 16,
        c if c >= 3_200_000 => 15,
        _ => 14,
    }
}

/// Depth of the units the GPU worker claims, for a GPU searching `levels`
/// below each subtree with node buffers holding `capacity` nodes: shallow
/// enough that each unit's frontier fills a few large dispatches.
///
/// At the 26-level baseline, pull units in by a few levels so helpers can prep
/// them faster than the GPU burns them; [`stream`] merges consecutive small
/// units into large batches so the card still sees ~tens of thousands of
/// subtrees per dispatch (occupancy). Past 26, each extra GPU level widens the
/// hottest band ~1.7× — pull in by ~1.5 unit levels per extra GPU level so
/// 28–29 stay under the 5% overflow retune threshold on 1 GB node buffers.
pub fn unit_depth_for(tree: &Tree, levels: usize, capacity: usize, learned_pull: usize) -> usize {
    const BASELINE: usize = 26;
    /// At 26, unit_levels(1GB)=19 is too deep: prep ~5× GPU time per unit and
    /// the stream starves (~7e8/s wall). Pulling 5 → above=14 keeps helpers
    /// ahead; merges rebuild occupancy.
    const BASELINE_PULL: usize = 5;
    let extra = levels.saturating_sub(BASELINE);
    // At 28 levels the short-slice A/B preferred above=14 (pull 5) over the
    // old above=16 (pull 3): ~2% more nodes/s with no overflows.
    let level_pull = if extra == 0 {
        BASELINE_PULL
    } else {
        extra + extra.div_ceil(2) + 2
    };
    // 24-limb shaders (about 148+ hex digits) and larger pack a heavier
    // frontier. Pull one more level at 24 limbs, two at 28 and 36, before
    // any pull learned from a starved job. `PALSEARCH_NO_SHADER_PULL=1`
    // turns the length-aware extra off for A/B.
    let shader_pull = if std::env::var_os("PALSEARCH_NO_SHADER_PULL").is_some() {
        0
    } else {
        match size_index(tree.dl * 2) {
            Some(1) => 1,
            Some(size) if size >= 2 => 2,
            _ => 0,
        }
    };
    let pull_in = level_pull + shader_pull + learned_pull;
    let mut above = unit_levels(capacity).saturating_sub(pull_in);
    if cfg!(test) {
        if let Some(levels) = std::env::var("PALSEARCH_GPU_UNIT_LEVELS").ok().and_then(|text| text.parse().ok()) {
            above = levels;
        }
    }
    tree.f.saturating_sub(levels + above).max(tree.start)
}

/// Packed-node word that holds the subtree's index in its unit (see `Packer::pack`).
const PACKED_ITEM_AT: usize = 7;

/// Merge `extra` onto the end of `into`, renumbering packed item indices.
/// Used by `stream` to coalesce small, cheap-to-prep units into one large
/// batch source so the GPU stays occupied without multi-hundred-ms frontiers.
fn merge_stream_units(into: &mut StreamUnit, extra: StreamUnit, stride: usize) {
    let offset = into.roots.len();
    let mut packed = extra.packed;
    for i in 0..extra.roots.len() {
        let at = i * stride + PACKED_ITEM_AT;
        if at < packed.len() {
            packed[at] = (offset + i) as u32;
        }
    }
    into.packed.extend(packed);
    into.root_words.extend(extra.root_words);
    into.roots.extend(extra.roots);
    into.nodes += extra.nodes;
    into.leaves.extend(extra.leaves);
    into.hits.extend(extra.hits);
    into.pieces.extend(extra.pieces);
}

/// Max packed subtrees after merges, by GPU levels. Deeper searches widen each
/// subtree ~1.7× per level — merging up to 48k at 29 overflows 1 GB node
/// buffers; at 28 it peaks ~1.7e9/s on a 9070 XT with few overflows.
fn merge_unit_cap(levels: usize) -> usize {
    match levels {
        ..=26 => 48_000,
        27 => 36_000,
        28 => 28_000,
        _ => 0, // no merge: pull_in already sizes units for 29–30
    }
}

/// The unit tests' unit depth: 12 levels above the GPU's, small enough for
/// one CPU thread to search each unit again for comparison.
#[cfg(test)]
pub fn unit_depth(tree: &Tree) -> usize {
    tree.f.saturating_sub(gpu_levels() + 12).max(tree.start)
}

/// The CPU's half of a GPU search of a range: the nodes at the GPU's start
/// depth, and the pieces at the range's ends that the CPU searches itself.
pub struct Frontier {
    pub(crate) items: Vec<(State, u128)>,
    pub(crate) partial: Vec<(u128, u128)>,
    pub(crate) nodes: u64,
}

/// Walk `[a, b)` down to depth `d0`. `None` if halted. Needs only the tree,
/// so it can run on another thread while the GPU searches the previous range.
pub fn frontier(tree: &Tree, d0: usize, a: u128, b: u128, halted: &dyn Fn() -> bool) -> Option<Frontier> {
    let mut items = Vec::new();
    let mut partial = Vec::new();
    let mut walk = crate::prune::Visit::new(halted);
    if !tree.frontier(a, b, d0, &mut items, &mut partial, &mut walk) {
        return None;
    }
    Some(Frontier { items, partial, nodes: walk.nodes })
}

/// Search `[a, b)` with the GPU doing the bottom levels. Returns `Ok(None)`
/// if halted, and an error if the GPU failed (the caller redoes the range).
pub fn search_range(
    gpu_tree: &mut GpuTree,
    width: IntWidth,
    a: u128,
    b: u128,
    halted: &dyn Fn() -> bool,
) -> Result<Option<crate::prune::Visit<'static>>, GpuError> {
    let started = Instant::now();
    let tree = gpu_tree.tree.clone();
    let Some(front) = frontier(&tree, gpu_tree.d0, a, b, halted) else {
        return Ok(None);
    };
    gpu_tree.frontier_secs += started.elapsed().as_secs_f64();
    let packer = gpu_tree.packer();
    let (packed, root_words) = packer.pack(&front.items, 0);
    let mut ready = StreamUnit {
        tag: 0,
        start: a,
        end: b,
        pieces: vec![(0, a, b)],
        roots: front.items.iter().map(|&(_, root)| root).collect(),
        packed,
        root_words,
        nodes: front.nodes,
        leaves: Vec::new(),
        hits: Vec::new(),
    };
    for (from, to) in front.partial {
        let mut cpu = crate::prune::Visit::new(halted);
        if !tree.search_range(from, to, &mut cpu) {
            return Ok(None);
        }
        ready.nodes += cpu.nodes;
        ready.leaves.extend(cpu.leaves);
        ready.hits.extend(cpu.hits);
    }
    let unit = Mutex::new(Some(ready));
    let next = |_tag: usize| lock(&unit).take();
    let mut found = None;
    if !stream(gpu_tree, width, 1, &next, &mut |unit| found = Some(unit), &|_, _| {}, halted)? {
        return Ok(None);
    }
    Ok(found.map(|unit| {
        static NEVER: fn() -> bool = || false;
        let mut visit = crate::prune::Visit::new(&NEVER);
        visit.nodes = unit.nodes;
        visit.leaves = unit.leaves;
        visit.hits = unit.hits;
        visit
    }))
}

/// A batch `GpuTree::submit` started, for `GpuTree::collect`.
#[derive(Clone, Copy)]
pub struct Submitted {
    lane: usize,
    items: usize,
}

/// A unit ready for `stream`: its subtrees at the GPU's start depth, packed,
/// with each one's first index; and the frontier walk's nodes and what the
/// CPU found in the partial pieces at its ends, to which `stream` adds the
/// GPU's. `tag` is the caller's, `0..tags`, for the slot it is in.
pub struct StreamUnit {
    pub tag: usize,
    pub start: u128,
    pub end: u128,
    /// `(slot_tag, start, end)` for each helper unit coalesced into this batch
    /// source so every piece keeps its own slot and exact proof range.
    pub pieces: Vec<(usize, u128, u128)>,
    roots: Vec<u128>,
    packed: Vec<u32>,
    /// Each subtree's root words (see `Packer::pack`).
    root_words: Vec<u32>,
    pub nodes: u64,
    /// Indices that reached the leaf test, and the palindromes among them.
    pub leaves: Vec<u128>,
    pub hits: Vec<u128>,
}

impl StreamUnit {
    /// Whether this unit has whole subtrees for the GPU (not only edge pieces).
    pub fn has_gpu_work(&self) -> bool {
        !self.packed.is_empty()
    }
}

/// Walk `[a, b)` to the GPU's start depth and pack its whole subtrees.
/// Partial pieces at the ends are left for the CPU search threads.
/// `None` if halted. The live search uses this; a helper does not search
/// those edges itself.
#[allow(clippy::too_many_arguments)]
pub fn prepare_stream_unit(
    tree: &Tree,
    d0: usize,
    packer: &Packer,
    tag: usize,
    a: u128,
    b: u128,
    halted: &dyn Fn() -> bool,
) -> Option<(StreamUnit, Vec<(u128, u128)>)> {
    let front = frontier(tree, d0, a, b, halted)?;
    let (packed, root_words) = packer.pack(&front.items, 0);
    let unit = StreamUnit {
        tag,
        start: a,
        end: b,
        pieces: vec![(tag, a, b)],
        roots: front.items.iter().map(|&(_, root)| root).collect(),
        packed,
        root_words,
        nodes: front.nodes,
        leaves: Vec::new(),
        hits: Vec::new(),
    };
    Some((unit, front.partial))
}

/// A unit in `stream`: the next of its items to submit, and its batches in flight.
struct Streaming {
    unit: StreamUnit,
    next: usize,
    open: usize,
}

/// A batch in flight in `stream`: whose it is (by position since the stream
/// began), which of its unit's items, and the GPU's handle.
struct InFlight {
    seq: u64,
    from: usize,
    to: usize,
    batch: Submitted,
}

/// Search units on the GPU, keeping every lane busy. `next(tag)`, run on a
/// helper thread while the GPU works, gives the next unit with that tag, or
/// `None` once there are no more; up to `tags` units are open at once, each
/// tag in use by one of them. `done` gets each unit as its last batch comes
/// back, with every leaf the GPU returned re-checked on the CPU, and leaves
/// and hits sorted. Batches of several units overlap, so the GPU never waits
/// for one unit to finish before starting the next, and each batch's result
/// is read and re-checked while the other lane's batch runs.
///
/// `Ok(true)` once `next` has run out and every unit is done, `Ok(false)` if
/// `halted` stopped it (units not yet done are dropped, and the caller
/// searches them again), and an error if the GPU failed.
fn stream_bucketed(
    gpu_tree: &mut GpuTree,
    width: IntWidth,
    tags: usize,
    next: &(dyn Fn(usize) -> Option<StreamUnit> + Sync),
    done: &mut dyn FnMut(StreamUnit),
    on_nodes: &dyn Fn(usize, u64),
    halted: &dyn Fn() -> bool,
) -> Result<bool, GpuError> {
    let tree = gpu_tree.tree.clone();
    let gpu = gpu_tree.gpu.clone();
    let (k_bloom, bits_base, buf_base, chunk) = {
        let b = gpu_tree.bucketed.as_ref().unwrap();
        (b.k_bloom, b.bits_base, b.buf_base, b.chunk)
    };
    let root_stride = gpu_tree.root_words();
    let max_roots = (128 << 20) / (root_stride * 4);
    let began = Instant::now();
    let zeros = vec![0u8; 256 * 4];
    gpu.queue.write_buffer(&gpu_tree.bucketed.as_ref().unwrap().b_counts, 0, &zeros);
    gpu.queue.write_buffer(&gpu_tree.bucketed.as_ref().unwrap().b_counts, 141 * 4, &(k_bloom as u32 - 1).to_le_bytes());

    let result = std::thread::scope(|scope| -> Result<bool, GpuError> {
        let mut free: Vec<usize> = (0..tags).rev().collect();
        let mut ahead: Vec<std::thread::ScopedJoinHandle<(usize, Option<StreamUnit>)>> = Vec::new();
        let mut exhausted = false;
        let mut pending: Vec<(StreamUnit, usize, usize)> = Vec::new();
        let mut flush_roots: usize = 0;
        let mut ring_base: u32 = 0;

        let flush = |gpu_tree: &mut GpuTree, pending: &mut Vec<(StreamUnit, usize, usize)>, flush_roots: &mut usize, ring_base: &mut u32, free: &mut Vec<usize>, done: &mut dyn FnMut(StreamUnit)| -> Result<(), GpuError> {
            if pending.is_empty() {
                return Ok(());
            }
            let bkt = gpu_tree.bucketed.as_ref().unwrap();
            let capacity = gpu_tree.capacity as u32;
            let mut pdata = vec![0u32; (BUCKETS as usize) * 64];
            for b in 0..BUCKETS {
                let off = b as usize * 64;
                pdata[off] = BUCKET_CAP;
                pdata[off + 1] = bits_base;
                pdata[off + 2] = chunk;
                pdata[off + 3] = b;
                pdata[off + 4] = buf_base;
                pdata[off + 5] = capacity;
                pdata[off + 6] = k_bloom as u32;
            }
            gpu.queue.write_buffer(&bkt.b_params, 0, words_as_bytes(&pdata));
            let pipelines = gpu.pipelines[width as usize][gpu_tree.size].as_ref().ok_or_else(|| err("no pipeline"))?;
            let lane0 = &gpu_tree.lanes[0];
            let mut params = gpu_tree.params.clone();
            params[1] = gpu_tree.d0 as u32;
            params[P_ITEM_BASE] = 0;
            gpu.queue.write_buffer(&lane0.buffers.params, 0, words_as_bytes(&params));
            gpu.queue.write_buffer(&lane0.buffers.counters, 0, words_as_bytes(&[0, 0, 0, 0, 0]));
            let done_at = ((COUNTER_HEAD + 3 * MAX_LEAVES + DONE_WORD) * 4) as u64;
            gpu.queue.write_buffer(&lane0.buffers.counters, done_at, words_as_bytes(&[0]));
            let rwords = gpu_tree.result_words();
            let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bucket-flush") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("size-probes"), timestamp_writes: None });
                pass.set_pipeline(&bkt.size_pipe);
                pass.set_bind_group(0, &bkt.size_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("stage2"), timestamp_writes: None });
                pass.set_pipeline(&bkt.stage2_pipe);
                for b in 0..BUCKETS {
                    pass.set_bind_group(0, &bkt.stage2_bg, &[b * 256]);
                    pass.dispatch_workgroups_indirect(&bkt.probe_indirect, (b as u64) * 16);
                }
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gather"), timestamp_writes: None });
                let gather = bkt.gather_pipe[width as usize].as_ref().ok_or_else(|| err("no gather"))?;
                pass.set_pipeline(gather);
                pass.set_bind_group(0, &bkt.gather_bg, &[]);
                pass.set_bind_group(1, &bkt.stage1_bg, &[]);
                let needed = (8u32 << 20).div_ceil(WORKGROUP);
                let rows = needed.div_ceil(MAX_GROUPS);
                let cols = needed.div_ceil(rows);
                pass.dispatch_workgroups(cols, rows, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("indirect"), timestamp_writes: None });
                pass.set_pipeline(&bkt.indirect_pipe);
                pass.set_bind_group(0, &bkt.stage2_bg, &[0]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("stage3"), timestamp_writes: None });
                pass.set_pipeline(&pipelines.main);
                let mut side = 0usize;
                for _k in k_bloom..=gpu_tree.k_last {
                    pass.set_bind_group(0, &bkt.stage3_binds[side], &[]);
                    pass.dispatch_workgroups_indirect(&lane0.buffers.indirect[side], 0);
                    side ^= 1;
                }
            }
            enc.copy_buffer_to_buffer(&lane0.buffers.counters, 0, &lane0.buffers.readback, 0, (rwords * 4) as u64);
            enc.copy_buffer_to_buffer(&bkt.b_counts, 131 * 4, &bkt.b_counts_read, 0, 8);
            let sub = gpu.queue.submit([enc.finish()]);
            let counters = gpu_tree.read_counters(0, Some(sub), rwords)?;
            if counters.head[2] != 0 {
                return Err(err(OVERFLOW));
            }
            let (tx, rx) = std::sync::mpsc::channel();
            bkt.b_counts_read.map_async(wgpu::MapMode::Read, 0..8, move |r| { let _ = tx.send(r); });
            gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) })
                .map_err(|e| err(format!("node total wait failed ({e})")))?;
            rx.recv().map_err(|_| err("node total"))?.map_err(|e| err(format!("node total ({e})")))?;
            let view = bkt.b_counts_read.get_mapped_range(0..8).map_err(|e| err(format!("node total ({e})")))?;
            let kept = u32::from_le_bytes(view[0..4].try_into().unwrap()) as u64
                | ((u32::from_le_bytes(view[4..8].try_into().unwrap()) as u64) << 32);
            drop(view);
            bkt.b_counts_read.unmap();
            let s3_nodes = (counters.head[3] as u64 | ((counters.head[4] as u64) << 32)).saturating_add(kept);
                gpu_tree.gpu_nodes += s3_nodes;
                gpu_tree.stats.gpu_nodes += s3_nodes;
                if let Some((first, _, _)) = pending.first_mut() {
                    first.nodes += s3_nodes;
                    on_nodes(first.tag, s3_nodes);
                }
                for (global_item, offset) in counters.leaves {
                    let pos = pending.partition_point(|&(_, _, end)| end <= global_item);
                    if let Some((unit, start, _)) = pending.get_mut(pos) {
                        let index = unit.roots[global_item - *start] + offset as u128;
                        if let Some(palindrome) = tree.leaf_check(index) {
                            unit.leaves.push(index);
                            if palindrome {
                                unit.hits.push(index);
                            }
                        }
                    }
                }
            gpu.queue.write_buffer(&gpu_tree.bucketed.as_ref().unwrap().b_counts, 0, &zeros);
            gpu.queue.write_buffer(&gpu_tree.bucketed.as_ref().unwrap().b_counts, 141 * 4, &(k_bloom as u32 - 1).to_le_bytes());
            *ring_base = 0;
            *flush_roots = 0;
            for (mut unit, _, _) in pending.drain(..) {
                unit.leaves.sort_unstable();
                unit.hits.sort_unstable();
                for &(ptag, _, _) in &unit.pieces {
                    free.push(ptag);
                }
                gpu_tree.stats.units += 1;
                done(unit);
            }
            Ok(())
        };

        let helper_n = gpu.helpers();
        loop {
            if halted() {
                return Ok(false);
            }
            while ahead.len() < helper_n && !exhausted {
                let Some(tag) = free.pop() else { break };
                ahead.push(scope.spawn(move || {
                    crate::cpu::raise_this_thread();
                    (tag, next(tag))
                }));
            }
            if ahead.is_empty() {
                flush(gpu_tree, &mut pending, &mut flush_roots, &mut ring_base, &mut free, done)?;
                return Ok(true);
            }
            let ready = ahead.iter().position(|h| h.is_finished()).unwrap_or(0);
            let (tag, unit) = ahead.remove(ready).join().map_err(|_| err("a GPU helper thread failed"))?;
            let Some(unit) = unit else {
                free.push(tag);
                exhausted = true;
                continue;
            };
            on_nodes(unit.tag, unit.nodes);
            if unit.roots.is_empty() {
                for &(ptag, _, _) in &unit.pieces {
                    free.push(ptag);
                }
                gpu_tree.stats.units += 1;
                done(unit);
                continue;
            }
            if !pending.is_empty() && flush_roots + unit.roots.len() > max_roots {
                flush(gpu_tree, &mut pending, &mut flush_roots, &mut ring_base, &mut free, done)?;
            }
            let root_start = flush_roots;
            let count = unit.roots.len();
            let k_split = k_bloom - 1;
            {
                let bkt = gpu_tree.bucketed.as_ref().unwrap();
                let pipelines = gpu.pipelines[width as usize][gpu_tree.size].as_ref().ok_or_else(|| err("no pipeline"))?;
                let s1_pipe = bkt.stage1_pipe[width as usize].as_ref().ok_or_else(|| err("no bucket shader"))?;
                let lane1 = &gpu_tree.lanes[1];
                gpu.queue.write_buffer(&bkt.b_roots, (root_start * root_stride * 4) as u64, words_as_bytes(&unit.root_words));
                gpu.queue.write_buffer(&bkt.b_params, 0, words_as_bytes(&[BUCKET_CAP, ring_base, gpu_tree.capacity as u32, root_start as u32]));
                let mut params = gpu_tree.params.clone();
                params[1] = gpu_tree.d0 as u32;
                params[4] = count as u32;
                params[P_ITEM_BASE] = 0;
                gpu.queue.write_buffer(&lane1.buffers.params, 0, words_as_bytes(&params));
                gpu.queue.write_buffer(&lane1.buffers.nodes[0], 0, words_as_bytes(&unit.packed));
                gpu.queue.write_buffer(&lane1.buffers.roots, 0, words_as_bytes(&unit.root_words));
                gpu.queue.write_buffer(&lane1.buffers.counters, 0, words_as_bytes(&[0, 0, 0, count as u32, 0]));
                let done_at = ((COUNTER_HEAD + 3 * MAX_LEAVES + DONE_WORD) * 4) as u64;
                gpu.queue.write_buffer(&lane1.buffers.counters, done_at, words_as_bytes(&[0]));
                let needed = (count as u32).div_ceil(WORKGROUP).max(1);
                let rows = needed.div_ceil(MAX_GROUPS);
                let cols = needed.div_ceil(rows);
                gpu.queue.write_buffer(&lane1.buffers.indirect[0], 0, words_as_bytes(&[cols, rows, 1, count as u32, gpu_tree.d0 as u32]));
                let rwords = gpu_tree.result_words();
                let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("stage1") });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("stage1"), timestamp_writes: None });
                    pass.set_pipeline(&pipelines.main);
                    let mut side = 0usize;
                    for _k in gpu_tree.d0..k_split {
                        pass.set_bind_group(0, &lane1.binds[side], &[]);
                        pass.dispatch_workgroups_indirect(&lane1.buffers.indirect[side], 0);
                        side ^= 1;
                    }
                    let alloc = bkt.alloc_pipe[width as usize].as_ref().ok_or_else(|| err("no ring alloc"))?;
                    pass.set_pipeline(alloc);
                    pass.set_bind_group(0, &lane1.binds[side], &[]);
                    pass.set_bind_group(1, &bkt.stage1_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                    let copy = bkt.copy_pipe[width as usize].as_ref().ok_or_else(|| err("no frontier copy"))?;
                    pass.set_pipeline(copy);
                    pass.set_bind_group(0, &lane1.binds[side], &[]);
                    pass.set_bind_group(1, &bkt.stage1_bg, &[]);
                    pass.dispatch_workgroups_indirect(&lane1.buffers.indirect[side], 0);
                    pass.set_pipeline(s1_pipe);
                    pass.set_bind_group(0, &lane1.binds[side], &[]);
                    pass.set_bind_group(1, &bkt.stage1_bg, &[]);
                    pass.dispatch_workgroups_indirect(&lane1.buffers.indirect[side], 0);
                    let keep = bkt.keep_pipe[width as usize].as_ref().ok_or_else(|| err("no node counter"))?;
                    pass.set_pipeline(keep);
                    pass.set_bind_group(0, &lane1.binds[side], &[]);
                    pass.set_bind_group(1, &bkt.stage1_bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                let _ = rwords;
                gpu.queue.submit([enc.finish()]);
                gpu_tree.stats.batches += 1;
                gpu_tree.stats.items += count as u64;
                ring_base += 1;
                flush_roots += count;
                pending.push((unit, root_start, flush_roots));
                if ring_base >= 8 || flush_roots > max_roots {
                    flush(gpu_tree, &mut pending, &mut flush_roots, &mut ring_base, &mut free, done)?;
                }
            }
        }
    });
    gpu_tree.stats.wall_secs += began.elapsed().as_secs_f64();
    gpu_tree.stats.busy_secs = gpu_tree.stats.wall_secs;
    result
}

pub fn stream(
    gpu_tree: &mut GpuTree,
    width: IntWidth,
    tags: usize,
    next: &(dyn Fn(usize) -> Option<StreamUnit> + Sync),
    done: &mut dyn FnMut(StreamUnit),
    on_nodes: &dyn Fn(usize, u64),
    halted: &dyn Fn() -> bool,
) -> Result<bool, GpuError> {
    if gpu_tree.bucketed.is_some() {
        return stream_bucketed(gpu_tree, width, tags, next, done, on_nodes, halted);
    }
    let tree = gpu_tree.tree.clone();
    let (stride, root_stride) = (gpu_tree.stride(), gpu_tree.root_words());
    let began = Instant::now();
    let result = std::thread::scope(|scope| -> Result<bool, GpuError> {
        let mut free: Vec<usize> = (0..tags).rev().collect();
        let mut units: VecDeque<Streaming> = VecDeque::new();
        let mut flight: VecDeque<InFlight> = VecDeque::new();
        // `units[0]` is the `first_seq`th unit since the stream began.
        let mut first_seq = 0u64;
        let mut exhausted = false;
        let mut ahead: Vec<std::thread::ScopedJoinHandle<'_, (usize, Option<StreamUnit>)>> = Vec::new();
        // Whether a batch was in flight since `mark`, the last pass of the loop.
        let (mut mark, mut busy) = (Instant::now(), false);
        // Smaller node buffers the card's budget calls for, made once no
        // batch is in flight; nothing more is submitted until then.
        let mut shrink: Option<u64> = None;
        loop {
            let now = Instant::now();
            if busy {
                gpu_tree.stats.busy_secs += (now - mark).as_secs_f64();
            }
            (mark, busy) = (now, !flight.is_empty());
            // Units whose every batch is back are done, oldest first.
            while units.front().is_some_and(|unit| unit.open == 0 && unit.next >= unit.unit.roots.len()) {
                let Streaming { mut unit, .. } = units.pop_front().unwrap();
                first_seq += 1;
                unit.leaves.sort_unstable();
                unit.hits.sort_unstable();
                for &(ptag, _, _) in &unit.pieces {
                    free.push(ptag);
                }
                gpu_tree.stats.units += 1;
                done(unit);
            }
            if halted() {
                // Collect outstanding batches first. Returning while a lane is
                // still busy makes the next job's prepare wait forever, and the
                // level sweep then reports that the GPU did not start again.
                while let Some(InFlight { batch, .. }) = flight.pop_front() {
                    let _ = gpu_tree.collect(batch);
                }
                return Ok(false);
            }
            if shrink.is_none() {
                shrink = gpu_tree.shrink_wanted();
            }
            if let Some(size) = shrink.filter(|_| flight.is_empty()) {
                gpu_tree.shrink_nodes(size)?;
                shrink = None;
            }
            // Keep the next units coming while the GPU works.
            let helper_n = gpu_tree.gpu.helpers();
            while ahead.len() < helper_n && !exhausted {
                let Some(tag) = free.pop() else {
                    break;
                };
                ahead.push(scope.spawn(move || {
                    crate::cpu::raise_this_thread();
                    (tag, next(tag))
                }));
            }
            let waiting = units.iter().all(|unit| unit.next >= unit.unit.roots.len());
            let ready = ahead.iter().position(|helper| helper.is_finished());
            let take = ready.or_else(|| (waiting && flight.len() < LANES && !ahead.is_empty()).then_some(0));
            if let Some(at) = take {
                let gpu_idle = flight.is_empty();
                let started = Instant::now();
                let (tag, unit) = ahead.remove(at).join().map_err(|_| err("a GPU helper thread failed"))?;
                if gpu_idle {
                    gpu_tree.stats.starved_secs += started.elapsed().as_secs_f64();
                }
                match unit {
                    Some(unit) => {
                        on_nodes(unit.tag, unit.nodes);
                        // Absorb into the newest unit while it is still fully
                        // pending so ready helper frontiers coalesce into one
                        // large GPU batch source.
                        let add = unit.roots.len();
                        let cap = merge_unit_cap(gpu_tree.levels);
                        let can_merge = cap > 0
                            && free.len() >= helper_n
                            && units.back().is_some_and(|last| {
                                last.next == 0
                                    && last.open == 0
                                    && last.unit.pieces.len() < MAX_MERGED_PIECES
                                    && last.unit.roots.len() < cap
                                    && last.unit.roots.len() + add <= cap
                            });
                        if can_merge {
                            let last = units.back_mut().unwrap();
                            merge_stream_units(&mut last.unit, unit, stride);
                        } else {
                            units.push_back(Streaming { unit, next: 0, open: 0 });
                        }
                    }
                    None => {
                        free.push(tag);
                        exhausted = true;
                    }
                }
                continue;
            }
            if flight.len() < LANES && shrink.is_none() {
                if let Some(at) = units.iter().position(|unit| unit.next < unit.unit.roots.len()) {
                    let limit = gpu_tree.batch_limit();
                    let unit = &mut units[at];
                    let (from, to) = (unit.next, (unit.next + limit).min(unit.unit.roots.len()));
                    let started = Instant::now();
                    let packed = &unit.unit.packed[from * stride..to * stride];
                    let roots = &unit.unit.root_words[from * root_stride..to * root_stride];
                    let batch = gpu_tree.submit_packed(packed, roots, from, width)?;
                    gpu_tree.stats.submit_secs += started.elapsed().as_secs_f64();
                    unit.next = to;
                    unit.open += 1;
                    flight.push_back(InFlight { seq: first_seq + at as u64, from, to, batch });
                    gpu_tree.stats.batches += 1;
                    gpu_tree.stats.items += (to - from) as u64;
                    continue;
                }
            }
            if let Some(InFlight { seq, from, to, batch }) = flight.pop_front() {
                let at = (seq - first_seq) as usize;
                let started = Instant::now();
                let out = match gpu_tree.collect(batch) {
                    Err(error) if error.0 == OVERFLOW => {
                        gpu_tree.stats.overflows += 1;
                        let unit = &units[at].unit;
                        let roots = &unit.root_words[from * root_stride..to * root_stride];
                        gpu_tree.run_split(&unit.packed[from * stride..to * stride], roots, from, width)?
                    }
                    other => other?,
                };
                gpu_tree.gpu_secs += started.elapsed().as_secs_f64();
                gpu_tree.stats.wait_secs += started.elapsed().as_secs_f64();
                gpu_tree.gpu_nodes += out.nodes;
                gpu_tree.stats.gpu_nodes += out.nodes;
                let checking = Instant::now();
                let Streaming { unit, open, .. } = &mut units[at];
                *open -= 1;
                unit.nodes += out.nodes;
                on_nodes(unit.tag, out.nodes);
                // Subtrees are packed with their place in the unit, which every
                // leaf comes back with.
                for (n, (item, offset)) in out.leaves.into_iter().enumerate() {
                    if n % 256 == 0 && halted() {
                        break;
                    }
                    if !(from..to).contains(&item) {
                        return Err(err("the GPU returned a leaf for an item it was not given"));
                    }
                    let index = unit.roots[item] + offset as u128;
                    if let Some(palindrome) = tree.leaf_check(index) {
                        unit.leaves.push(index);
                        if palindrome {
                            unit.hits.push(index);
                        }
                    }
                }
                gpu_tree.stats.check_secs += checking.elapsed().as_secs_f64();
                continue;
            }
            if exhausted && ahead.is_empty() && units.is_empty() {
                return Ok(true);
            }
        }
    });
    gpu_tree.drain();
    gpu_tree.stats.wall_secs += began.elapsed().as_secs_f64();
    result
}

/// Plant known decimal palindromes and confirm both GPU shader widths find
/// every one. Exit code 0 on success; skips with 0 when no GPU is present.
pub fn run_planted(cut_threads: usize) -> i32 {
    let gpu = match Gpu::open() {
        Ok(gpu) => Arc::new(gpu),
        Err(err) => {
            println!("Planted solutions (GPU): no GPU ({err}); skipped.");
            return 0;
        }
    };
    let never = || false;
    let lengths = [40usize, 80, 120, 142];
    let cut_threads = cut_threads.max(1);
    let mut found = 0usize;
    let mut failed = false;
    println!(
        "Planted solutions (GPU): {} lengths × 4 dense families = {} cases.",
        lengths.len(),
        lengths.len() * 4
    );
    for family in 2..6 {
        for &n in &lengths {
            let f = (n - 1) / 2;
            let start = f.saturating_sub(14);
            let digits: Vec<u8> = (0..f)
                .map(|k| ((k * 3 + family * 7 + n) % 4) as u8)
                .collect();
            let (c_limbs, c_low, part, leaf_index) =
                crate::prune::plant_for_digits(family, n, start, &digits);
            let mut tree = Tree::with_prefix(&FAMILIES[family], n, start, part);
            let layers = default_cut_layers(&tree, 64 << 20);
            tree.build_cuts(&layers, cut_threads);
            tree.apply_offset(&c_limbs, c_low);
            if tree.dead {
                println!(
                    "FAIL family {} n={n}: planted solution killed in prefix",
                    FAMILIES[family].name
                );
                failed = true;
                continue;
            }
            let tree = Arc::new(tree);
            let mut gpu_tree = match gpu.prepare(&tree) {
                Ok(prepared) => prepared,
                Err(err) => {
                    println!(
                        "FAIL family {} n={n}: GPU prepare ({err})",
                        FAMILIES[family].name
                    );
                    failed = true;
                    continue;
                }
            };
            let a = leaf_index.saturating_sub(4096);
            let b = (leaf_index + 4096).min(tree.count);
            let mut widths_ok = true;
            for width in gpu.widths() {
                match search_range(&mut gpu_tree, width, a, b, &never) {
                    Ok(Some(found_visit)) if found_visit.hits.contains(&leaf_index) => {}
                    Ok(Some(_)) => {
                        println!(
                            "FAIL family {} n={n} {}: planted solution missed",
                            FAMILIES[family].name,
                            width.name()
                        );
                        widths_ok = false;
                        failed = true;
                    }
                    Ok(None) => {
                        println!(
                            "FAIL family {} n={n} {}: search returned None",
                            FAMILIES[family].name,
                            width.name()
                        );
                        widths_ok = false;
                        failed = true;
                    }
                    Err(err) => {
                        println!(
                            "FAIL family {} n={n} {}: {err}",
                            FAMILIES[family].name,
                            width.name()
                        );
                        widths_ok = false;
                        failed = true;
                    }
                }
            }
            if widths_ok {
                println!(
                    "PASS family {} n={n} leaf={leaf_index}",
                    FAMILIES[family].name
                );
                found += 1;
            }
        }
    }
    if failed || found != lengths.len() * 4 {
        println!("Result: FAIL ({found}/{} found)", lengths.len() * 4);
        1
    } else {
        println!("Result: PASS ({found}/{} found)", lengths.len() * 4);
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prune::{default_cut_layers, Visit};
    use crate::search::FAMILIES;

    fn open() -> Option<Arc<Gpu>> {
        match Gpu::open() {
            Ok(gpu) => Some(Arc::new(gpu)),
            Err(e) => {
                eprintln!("no GPU for this test: {e}");
                None
            }
        }
    }

    #[test]
    fn rdna4_detection_covers_known_cards_and_skips_older_amd() {
        assert!(amd_rdna4_or_newer(0x1002, 0x7550, "AMD Radeon RX 9070 XT"));
        assert!(amd_rdna4_or_newer(0x1002, 0x7590, "AMD Radeon RX 9060 XT"));
        assert!(amd_rdna4_or_newer(0x1002, 0x1234, "AMD Radeon RX 9070"));
        assert!(!amd_rdna4_or_newer(0x1002, 0x744c, "AMD Radeon RX 7900 XTX"));
        assert!(!amd_rdna4_or_newer(0x1002, 0x73bf, "AMD Radeon RX 6900 XT"));
        assert!(!amd_rdna4_or_newer(0x10de, 0x7550, "NVIDIA"));
    }

    #[test]
    #[ignore]
    fn gpu_open_each_backend() {
        for (name, backends) in [("vulkan", wgpu::Backends::VULKAN), ("dx12", wgpu::Backends::DX12)] {
            eprintln!("opening {name}...");
            match Gpu::open_with(backends) {
                Ok(gpu) => eprintln!("{name}: {:?}", gpu.report()),
                Err(e) => eprintln!("{name}: {e}"),
            }
        }
    }

    #[test]
    fn window_fits_long_lengths() {
        for &(family, n) in &[(5usize, 120usize), (4, 143), (5, 148), (2, 170)] {
            let tree = Tree::new_part(&FAMILIES[family], n, 0);
            let dl = tree.dl * 2;
            let d0 = tree.f.saturating_sub(28).max(tree.start);
            let win = window_start(&tree, d0, dl);
            assert!(
                win.is_none(),
                "family {} n={n} fit win={win:?}, but these adds occupy low limbs too",
                FAMILIES[family].name
            );
        }
    }

    /// The GPU explores exactly the nodes the CPU does and returns the same
    /// leaves, for both shader widths, with and without cut layers.
    #[test]
    fn gpu_matches_cpu_exactly() {
        let Some(gpu) = open() else {
            return;
        };
        for (family, n, cuts) in [(2usize, 50usize, true), (3, 52, false), (4, 61, true), (5, 70, true), (2, 90, true)] {
            let mut tree = Tree::new(&FAMILIES[family], n);
            if cuts {
                let layers = default_cut_layers(&tree, 1 << 30);
                tree.build_cuts(&layers, 16);
            }
            let tree = Arc::new(tree);
            let mut gpu_tree = gpu.prepare(&tree).unwrap();
            let unit = tree.size[unit_depth(&tree)];
            let starts = [0u128, unit * 3, tree.count / 2 / unit * unit, tree.count - unit];
            for &a in &starts {
                let b = a + unit;
                let never = || false;
                let mut cpu = Visit::new(&never);
                tree.search_range(a, b, &mut cpu);
                for width in gpu.widths() {
                    let found = search_range(&mut gpu_tree, width, a, b, &never).unwrap().unwrap();
                    let label = format!("family {} n={n} {} at {a}", FAMILIES[family].name, width.name());
                    assert_eq!(found.leaves, cpu.leaves, "{label}");
                    assert_eq!(found.hits, cpu.hits, "{label}");
                    if tree.cuts.is_empty() {
                        assert_eq!(found.nodes, cpu.nodes, "{label}");
                    } else if gpu_tree.layers() == tree.cuts.len() {
                        assert!(found.nodes <= cpu.nodes, "{label}: {} > {}", found.nodes, cpu.nodes);
                    }
                }
            }
            // A clipped range: partial frontier nodes go to the CPU.
            let a = unit * 2 + 12345;
            let b = unit * 5 - 999;
            let never = || false;
            let mut cpu = Visit::new(&never);
            tree.search_range(a, b, &mut cpu);
            let found = search_range(&mut gpu_tree, IntWidth::W32, a, b, &never).unwrap().unwrap();
            assert_eq!(found.leaves, cpu.leaves);
        }
    }

    #[test]
    #[ignore]
    fn gpu_finds_planted_solutions_at_full_size() {
        assert_eq!(run_planted(4), 0);
    }

    /// Between jobs: a level more when the GPU waited for its helpers, a
    /// level less when batches overflowed (never back up to that count), and
    /// back toward the startup choice after calm jobs; never for short jobs
    /// or a count set by hand.
    #[test]
    fn the_level_count_follows_how_each_job_went() {
        let job = |starved: f64, overflows: u64| StreamStats {
            wall_secs: 100.0,
            starved_secs: starved * 100.0,
            batches: 1000,
            overflows,
            ..Default::default()
        };
        let mut levels = Levels::new(26, false);
        assert_eq!(levels.after_job(&job(0.01, 0)), None, "a little waiting is fine");
        assert_eq!(levels.after_job(&job(0.05, 0)).map(|(n, _)| n), Some(27));
        assert_eq!(levels.after_job(&job(0.05, 0)).map(|(n, _)| n), Some(28));
        let short = StreamStats { wall_secs: 5.0, starved_secs: 2.0, batches: 10, ..Default::default() };
        assert_eq!(levels.after_job(&short), None, "too short to judge");
        // Overflowing at 28: down to 27, and never back up to 28.
        assert_eq!(levels.after_job(&job(0.0, 80)).map(|(n, _)| n), Some(27));
        assert_eq!(levels.after_job(&job(0.10, 0)), None);
        // Calm jobs: after three, a step back toward 26; a busy one resets the count.
        assert_eq!(levels.after_job(&job(0.0, 0)), None);
        assert_eq!(levels.after_job(&job(0.01, 0)), None);
        assert_eq!(levels.after_job(&job(0.0, 0)), None);
        assert_eq!(levels.after_job(&job(0.0, 0)), None);
        assert_eq!(levels.after_job(&job(0.0, 0)).map(|(n, _)| n), Some(26));
        assert_eq!(levels.after_job(&job(0.0, 0)), None, "never below the startup choice for calm");
        assert_eq!(levels.now, 26);
        // The ends of the range, and a count set by hand.
        let mut top = Levels::new(MAX_LEVELS, false);
        assert_eq!(top.after_job(&job(0.5, 0)), None);
        let mut bottom = Levels::new(MIN_LEVELS, false);
        assert_eq!(bottom.after_job(&job(0.0, 500)), None);
        let mut fixed = Levels::new(26, true);
        assert_eq!(fixed.after_job(&job(0.5, 500)), None);
    }

    #[test]
    fn lead_digits_are_the_numbers_leading_digits() {
        // 1234567890123456789 012345678901234567 as base-10^18 limbs, lowest first.
        let limbs = [12_345_678_901_234_567u64, 1_234_567_890_123_456_789 % 1_000_000_000_000_000_000, 1];
        let text = format!("{}{:018}{:018}", limbs[2], limbs[1], limbs[0]);
        let digit = |packed: [u32; 2], i: u32| packed[(i / 9) as usize] / 10u32.pow(i % 9) % 10;
        for m in [0u32, 1, 5, 8, 9, 10, 15, 17, 18, 30] {
            let packed = lead_digits(&limbs, m);
            for i in 0..m.min(LEAD_DIGITS) {
                let want = text.as_bytes()[i as usize] - b'0';
                assert_eq!(digit(packed, i) as u8, want, "m={m} digit {i} of {text}");
            }
            for i in m.min(LEAD_DIGITS)..LEAD_DIGITS {
                assert_eq!(digit(packed, i), 0, "m={m}: digit {i} should be empty");
            }
        }
    }

    #[test]
    fn memory_plans_fit_the_budget() {
        const GB: u64 = 1 << 30;
        const MB: u64 = 1 << 20;
        let gpu_room = |plan: MemoryPlan, bitmaps: u64| bitmaps.min(plan.bitmap_cap) + plan.node_bytes * 4 + OTHER_BYTES;
        // Plenty: the largest node buffers, every bitmap.
        let plan = plan_memory(Some(12 * GB), 7 * GB, GB);
        assert_eq!((plan.node_bytes, plan.bitmap_cap >= 7 * GB), (GB, true));
        assert!(gpu_room(plan, 7 * GB) <= 12 * GB);
        // Tighter: the node buffers step down before any bitmap is left out.
        assert_eq!(plan_memory(Some(7 * GB + 3 * GB + OTHER_BYTES), 7 * GB, GB).node_bytes, 768 * MB);
        assert_eq!(plan_memory(Some(10 * GB), 7 * GB, GB).node_bytes, 512 * MB);
        // Too tight even for the smallest: the bitmaps are capped to fit.
        let plan = plan_memory(Some(8 * GB), 7 * GB, GB);
        assert_eq!(plan.node_bytes, 512 * MB);
        assert_eq!(plan.bitmap_cap, 8 * GB - OTHER_BYTES - 2 * GB);
        assert!(gpu_room(plan, 7 * GB) <= 8 * GB);
        // A card that can't bind 1 GB uses what it can.
        assert_eq!(plan_memory(Some(16 * GB), GB, 256 * MB).node_bytes, 256 * MB);
        // Nothing known: today's sizes, no cap.
        assert_eq!(plan_memory(None, 7 * GB, GB), MemoryPlan { bitmap_cap: u64::MAX, node_bytes: 512 * MB, limit: None });
        // The limit: the budget less a margin, but never past the card less a reserve.
        let memory = |budget, dedicated| crate::vram::Memory { budget, dedicated, usage: None };
        assert_eq!(memory_limit(memory(Some(12 * GB), Some(16 * GB))), Some(12 * GB - MEMORY_MARGIN));
        assert_eq!(memory_limit(memory(Some(15 * GB), Some(16 * GB))), Some(16 * GB - MEMORY_RESERVE));
        assert_eq!(memory_limit(memory(Some(12 * GB), None)), Some(12 * GB - MEMORY_MARGIN));
        assert_eq!(memory_limit(memory(None, Some(16 * GB))), Some(16 * GB - MEMORY_RESERVE));
        assert_eq!(memory_limit(memory(None, None)), None);
    }

    /// The GPU's results for a few units of `tree`, against the CPU's: equal
    /// leaves and hits, and equal nodes when the GPU holds every bitmap.
    fn check_against_cpu(gpu_tree: &mut GpuTree, tree: &Tree, label: &str) {
        let depth = unit_depth(tree);
        let unit = tree.size[depth];
        let (mut a, mut nodes, mut checked) = (0u128, 0u64, 0);
        while checked < 3 {
            let Some((start, _)) = tree.first_unit(a, tree.count, depth, &mut nodes) else {
                break;
            };
            let (start, end) = (start / unit * unit, start / unit * unit + unit);
            a = end;
            let never = || false;
            let mut cpu = Visit::new(&never);
            tree.search_range(start, end, &mut cpu);
            let found = search_range(gpu_tree, IntWidth::W32, start, end, &never).unwrap().unwrap();
            assert_eq!(found.leaves, cpu.leaves, "{label} at {start}");
            assert_eq!(found.hits, cpu.hits, "{label} at {start}");
            if gpu_tree.layers() == tree.cuts.len() {
                assert!(found.nodes <= cpu.nodes, "{label} at {start}");
            }
            checked += 1;
        }
        assert!(checked > 0, "{label}: no live unit");
    }

    /// Budgets that give each node buffer size, and one too small for every
    /// bitmap: the GPU still finds exactly what the CPU does.
    #[test]
    fn gpu_matches_cpu_at_every_memory_budget() {
        if open().is_none() {
            return;
        }
        let mut tree = Tree::new(&FAMILIES[3], 104);
        tree.build_cuts(&default_cut_layers(&tree, 3 << 30), 16);
        let tree = Arc::new(tree);
        let probe = open().unwrap();
        let (_, wanted) = probe.plan_for(&tree);
        let largest = probe.largest_node();
        drop(probe);
        let fits = |node: u64| wanted + 4 * node + OTHER_BYTES + MEMORY_MARGIN;
        let mut cases: Vec<(u64, u64, bool)> = NODE_SIZES
            .iter()
            .map(|&size| size.min(largest))
            .map(|size| (fits(size), size, false))
            .collect();
        cases.push((wanted / 2 + 4 * NODE_SIZES[2].min(largest) + OTHER_BYTES + MEMORY_MARGIN, NODE_SIZES[2].min(largest), true));
        for (budget, node_bytes, capped) in cases {
            let gpu = open().unwrap();
            gpu.test_memory.budget.store(budget, Ordering::Relaxed);
            let mut gpu_tree = gpu.prepare(&tree).unwrap();
            let label = format!("budget {} MB", budget >> 20);
            assert_eq!(gpu_tree.node_bytes, node_bytes, "{label}");
            if capped {
                assert!(gpu_tree.layers() < tree.cuts.len(), "{label}: every bitmap was placed");
            } else {
                assert_eq!(gpu_tree.layers(), tree.cuts.len(), "{label}: a bitmap was left out");
            }
            check_against_cpu(&mut gpu_tree, &tree, &label);
        }
    }

    /// Node buffers that can't be had at the planned size fall back to a
    /// smaller one, and a bitmap upload that runs out of memory shrinks the
    /// node buffers and tries again; the GPU still finds what the CPU does.
    #[test]
    fn gpu_falls_back_when_memory_runs_out() {
        if open().is_none() {
            return;
        }
        let mut tree = Tree::new(&FAMILIES[2], 90);
        tree.build_cuts(&default_cut_layers(&tree, 1 << 30), 16);
        let tree = Arc::new(tree);
        let gpu = open().unwrap();
        if gpu.largest_node() < NODE_SIZES[0] {
            eprintln!("this GPU can't bind 1 GB buffers; nothing to fall back from");
            return;
        }
        gpu.test_memory.budget.store(16 << 30, Ordering::Relaxed);
        gpu.test_memory.fail_above.store(900 << 20, Ordering::Relaxed);
        let mut gpu_tree = gpu.prepare(&tree).unwrap();
        assert_eq!(gpu_tree.node_bytes, NODE_SIZES[1]);
        check_against_cpu(&mut gpu_tree, &tree, "node buffers over 900 MB fail");
        drop(gpu_tree);

        let gpu = open().unwrap();
        gpu.test_memory.budget.store(16 << 30, Ordering::Relaxed);
        gpu.test_memory.fail_bitmap_once.store(true, Ordering::Relaxed);
        let mut gpu_tree = gpu.prepare(&tree).unwrap();
        assert_eq!(gpu_tree.node_bytes, NODE_SIZES[2]);
        assert_eq!(gpu_tree.layers(), tree.cuts.len());
        check_against_cpu(&mut gpu_tree, &tree, "a bitmap buffer fails once");
    }

    /// A job with all three 5^14 tables, which only fit in separate buffers.
    /// The binding limit is lowered so each table lands in its own buffer.
    #[test]
    fn gpu_matches_cpu_with_every_bitmap_buffer() {
        let mut gpu = match Gpu::open() {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("no GPU for this test: {e}");
                return;
            }
        };
        let table_bytes = 5u64.pow(14).div_ceil(64) * 8;
        if gpu.max_binding.min(gpu.max_buffer) < table_bytes {
            eprintln!("this GPU can't hold a 5^14 table");
            return;
        }
        gpu.max_binding = table_bytes + (64 << 20);
        let gpu = Arc::new(gpu);
        let mut tree = Tree::new(&FAMILIES[3], 104);
        let layers = default_cut_layers(&tree, 3 << 30);
        assert_eq!(layers.iter().filter(|layer| layer.0 == 14).count(), 3, "{layers:?}");
        tree.build_cuts(&layers, 16);
        let tree = Arc::new(tree);
        let mut gpu_tree = gpu.prepare(&tree).unwrap();
        assert_eq!(gpu_tree.layers(), tree.cuts.len());
        let unit_depth = unit_depth(&tree);
        let unit = tree.size[unit_depth];
        let mut a = 0u128;
        let mut checked = 0;
        let mut nodes = 0u64;
        while checked < 6 {
            let Some((start, end)) = tree.first_unit(a, tree.count, unit_depth, &mut nodes) else {
                break;
            };
            let start = start / unit * unit;
            let end = (start + unit).max(end);
            let never = || false;
            let mut cpu = Visit::new(&never);
            tree.search_range(start, end, &mut cpu);
            for width in gpu.widths() {
                let found = search_range(&mut gpu_tree, width, start, end, &never).unwrap().unwrap();
                let label = format!("{} at {start}", width.name());
                assert_eq!(found.leaves, cpu.leaves, "{label}");
                assert!(found.nodes <= cpu.nodes, "{label}");
            }
            checked += 1;
            a = end;
        }
        assert!(checked > 0);
    }

    /// A job with the 3.8 GB 5^15 table, which the GPU holds split over two
    /// buffers, alongside the three 5^14 tables: the GPU still explores
    /// the same leaves as the CPU.
    #[test]
    fn gpu_matches_cpu_with_a_split_table() {
        let Some(gpu) = open() else {
            return;
        };
        let mut tree = Tree::new(&FAMILIES[2], 110);
        let layers = default_cut_layers(&tree, 7 << 30);
        assert_eq!(layers[0], (15, 16), "{layers:?}");
        tree.build_cuts(&layers, 16);
        let tree = Arc::new(tree);
        let mut gpu_tree = gpu.prepare(&tree).unwrap();
        if gpu_tree.layers() < tree.cuts.len() {
            eprintln!("this GPU can't hold every table; nothing to compare");
            return;
        }
        let depth = tree.f - 28;
        let unit = tree.size[depth];
        let (mut a, mut nodes, mut checked) = (0u128, 0u64, 0);
        while checked < 4 {
            let Some((start, _)) = tree.first_unit(a, tree.count, depth, &mut nodes) else {
                break;
            };
            let (start, end) = (start / unit * unit, start / unit * unit + unit);
            a = end;
            let never = || false;
            let mut cpu = Visit::new(&never);
            tree.search_range(start, end, &mut cpu);
            for width in gpu.widths() {
                let found = search_range(&mut gpu_tree, width, start, end, &never).unwrap().unwrap();
                let label = format!("{} at {start}", width.name());
                assert_eq!(found.leaves, cpu.leaves, "{label}");
                assert!(found.nodes <= cpu.nodes, "{label}");
            }
            checked += 1;
        }
        assert!(checked > 0);
    }

    /// Not a check: the shaders as SPIR-V, for AMD's Radeon GPU Analyzer, into
    /// `PALSEARCH_SPV_DIR`: with the run-time checks wgpu adds on Vulkan
    /// (array indices clamped, loops bounded, division checked) and without.
    /// `cargo test --release dump_spirv -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dump_spirv() {
        use wgpu::naga;
        let dir = std::path::PathBuf::from(std::env::var("PALSEARCH_SPV_DIR").unwrap_or_else(|_| ".".into()));
        std::fs::create_dir_all(&dir).unwrap();
        let spirv = |name: &str, source: &str, checked: bool, nontemporal: &[u32]| {
            let module = naga::front::wgsl::parse_str(source).unwrap();
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap();
            let policy = if checked { naga::proc::BoundsCheckPolicy::Restrict } else { naga::proc::BoundsCheckPolicy::Unchecked };
            let options = naga::back::spv::Options {
                lang_version: (1, 6),
                flags: naga::back::spv::WriterFlags::empty(),
                bounds_check_policies: naga::proc::BoundsCheckPolicies {
                    index: policy,
                    buffer: naga::proc::BoundsCheckPolicy::Unchecked,
                    image_load: policy,
                    binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
                },
                force_loop_bounding: checked,
                emit_int_div_checks: checked,
                ..Default::default()
            };
            let pipeline = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
            let mut words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline)).unwrap();
            mark_nontemporal(&mut words, nontemporal);
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let path = dir.join(format!("{name}-{}.spv", if checked { "checked" } else { "unchecked" }));
            std::fs::write(&path, bytes).unwrap();
            println!("{}", path.display());
        };
        for checked in [true, false] {
            for (width, label) in [(IntWidth::W32, "w32"), (IntWidth::W64, "w64")] {
                for limbs in [20, 28] {
                    spirv(&format!("tree-{label}-{limbs}"), &shader_source(width, limbs, BITMAP_BINDINGS.len()), checked, &[]);
                }
            }
            spirv("bloom", BLOOM_SHADER, checked, &[]);
        }
        let source = shader_source(IntWidth::W64, 20, BITMAP_BINDINGS.len());
        spirv("tree-w64-20-nt-nodes", &source, true, &[3, 4]);
        spirv("tree-w64-20-nt-tables", &source, true, &BITMAP_BINDINGS);
    }

    /// Bloom filters built on the GPU are bit for bit the ones the CPU builds:
    /// every shape, filters from a few words up, built a piece at a time when
    /// the buffers are small, and a full-size layer of a real job.
    #[test]
    fn gpu_builds_bloom_filters_exactly_as_the_cpu_does() {
        let Some(gpu) = open() else {
            return;
        };
        let mut small = match Gpu::open() {
            Ok(gpu) => gpu,
            Err(_) => return,
        };
        small.max_binding = 1 << 20;
        for (family, n, j, u, bytes, k) in [
            (2usize, 60usize, 18u32, 9usize, 1u64 << 18, 3u32),
            (5, 70, 18, 10, 4096, 2),
            (3, 64, 12, 8, 256, 4),
            (4, 61, 9, 7, 64, 1),
            (2, 80, 16, 11, 1 << 22, 6),
            (5, 120, 18, 12, 8 << 20, 3),
        ] {
            let tree = Tree::new(&FAMILIES[family], n);
            let modulus = 5u64.pow(j);
            let shape = BloomShape::new(modulus, bytes, k);
            let (a, b) = tree.half_sums(j, u);
            let cpu = tree.bloom_bits(j, u, shape, 8);
            for (label, gpu) in [("one piece", &*gpu), ("1 MB pieces", &small)] {
                let built = gpu.bloom_bits(&a, &b, modulus, shape).unwrap();
                assert!(built == cpu, "family {family} n={n} 5^{j} at {u} free places, {bytes} bytes, k = {k}, {label}");
            }
        }
        let tree = Tree::new(&FAMILIES[2], 120);
        let shape = crate::prune::bloom_shape(18, 15).unwrap();
        let (a, b) = tree.half_sums(18, 15);
        let built = gpu.bloom_bits(&a, &b, 5u64.pow(18), shape).unwrap();
        assert!(built == tree.bloom_bits(18, 15, shape, 16), "the 1 GB layer at 15 free places");
    }

    /// Search units of `depth` at the start of the tree on the GPU and the
    /// CPU, and require the same leaves and the same node count from both.
    fn check_units(gpu: &Gpu, gpu_tree: &mut GpuTree, tree: &Tree, depth: usize, units: usize, label: &str) {
        let unit = tree.size[depth];
        let (mut a, mut nodes, mut checked) = (0u128, 0u64, 0);
        while checked < units {
            let Some((start, _)) = tree.first_unit(a, tree.count, depth, &mut nodes) else {
                break;
            };
            let (start, end) = (start / unit * unit, start / unit * unit + unit);
            a = end;
            let never = || false;
            let mut cpu = Visit::new(&never);
            tree.search_range(start, end, &mut cpu);
            for width in gpu.widths() {
                let found = search_range(gpu_tree, width, start, end, &never).unwrap().unwrap();
                let label = format!("{label} {} at {start}", width.name());
                assert_eq!(found.leaves, cpu.leaves, "{label}");
                assert_eq!(found.hits, cpu.hits, "{label}");
                assert!(found.nodes <= cpu.nodes, "{label}");
            }
            checked += 1;
        }
        assert!(checked > 0, "{label}: no live units");
    }

    /// The Bloom filter layers long jobs get, the 4 GB one split over
    /// buffers when the GPU's are smaller: the GPU looks residues up exactly
    /// as the CPU does, so it explores exactly the same nodes.
    #[test]
    fn gpu_matches_cpu_with_the_bloom_layers() {
        let Some(gpu) = open() else {
            return;
        };
        let mut tree = Tree::new(&FAMILIES[2], 114);
        let layers = default_cut_layers(&tree, 7 << 30);
        assert_eq!(layers[0], (18, 16), "{layers:?}");
        tree.build_cuts(&layers, 16);
        let tree = Arc::new(tree);
        let mut gpu_tree = gpu.prepare(&tree).unwrap();
        if gpu_tree.layers() < tree.cuts.len() {
            eprintln!("this GPU can't hold every table; nothing to compare");
            return;
        }
        check_units(&gpu, &mut gpu_tree, &tree, tree.f - 28, 4, "n=114");
    }

    /// Bloom filters of every size from a few words, nearly full, to sparse
    /// ones, with the buffers made small enough that the largest is split:
    /// the GPU still explores exactly the nodes the CPU does.
    #[test]
    fn gpu_matches_cpu_with_every_bloom_filter_size() {
        let mut gpu = match Gpu::open() {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("no GPU for this test: {e}");
                return;
            }
        };
        gpu.max_binding = 24 << 20;
        let gpu = Arc::new(gpu);
        for (family, n) in [(2usize, 90usize), (3, 104)] {
            let mut tree = Tree::new(&FAMILIES[family], n);
            for (j, u, bytes, k) in [(18u32, 14usize, 64u64 << 20, 3u32), (18, 12, 4 << 20, 2), (16, 11, 8 << 10, 4), (12, 9, 1 << 20, 1), (18, 7, 64, 6)] {
                let shape = BloomShape::new(5u64.pow(j), bytes, k);
                let bits = tree.bloom_bits(j, u, shape, 16);
                tree.set_bloom_cut(j, u, shape, Arc::new(bits));
            }
            let tree = Arc::new(tree);
            let mut gpu_tree = gpu.prepare(&tree).unwrap();
            assert_eq!(gpu_tree.layers(), tree.cuts.len());
            check_units(&gpu, &mut gpu_tree, &tree, unit_depth(&tree), 4, &format!("family {} n={n}", FAMILIES[family].name));
        }
    }

    /// Lengths that need the larger shader variants: the GPU still explores
    /// exactly the nodes the CPU does, for both widths.
    #[test]
    fn gpu_matches_cpu_with_every_shader_size() {
        let Some(gpu) = open() else {
            return;
        };
        // 170 → 24 GPU limbs, 200 → 28, 230 → 36.
        for (family, n, size) in [(2usize, 170usize, 1usize), (3, 200, 2), (4, 230, 3)] {
            assert_eq!(size_index(crate::prune::decimal_limbs(n) * 2), Some(size));
            // The first part with live nodes, with the small residue bitmaps,
            // over ranges a few levels deeper than the GPU's, and few enough
            // nodes for one CPU thread to check.
            let mut checked = 0;
            let probe = Tree::new_part(&FAMILIES[family], n, 0);
            let mut from = 0;
            while let Some(part) = probe.next_live_part(from) {
                from = part + 1;
                let mut tree = Tree::new_part(&FAMILIES[family], n, part);
                let depth = tree.f - (gpu_levels() + 4);
                let mut nodes = 0;
                let Some((first, _)) = tree.first_unit(0, tree.count, depth, &mut nodes) else {
                    continue;
                };
                tree.build_cuts(&default_cut_layers(&tree, 64 << 20), 16);
                let tree = Arc::new(tree);
                let mut gpu_tree = gpu.prepare(&tree).unwrap();
                assert_eq!(gpu_tree.size, size);
                let unit = tree.size[depth];
                let mut a = first / unit * unit;
                while checked < 3 && a < tree.count {
                    let Some((start, _)) = tree.first_unit(a, tree.count, depth, &mut nodes) else {
                        break;
                    };
                    let (start, end) = (start / unit * unit, start / unit * unit + unit);
                    let never = || false;
                    let mut cpu = Visit::new(&never);
                    tree.search_range(start, end, &mut cpu);
                    for width in gpu.widths() {
                        assert!(gpu.takes(&tree, width));
                        let found = search_range(&mut gpu_tree, width, start, end, &never).unwrap().unwrap();
                        let label = format!("family {} n={n} part {part} {} at {start}", FAMILIES[family].name, width.name());
                        assert_eq!(found.leaves, cpu.leaves, "{label}");
                        assert_eq!(found.hits, cpu.hits, "{label}");
                        assert!(found.nodes <= cpu.nodes, "{label}");
                    }
                    checked += 1;
                    a = end;
                }
                break;
            }
            assert!(checked > 0, "no live unit found at {n} hex digits");
        }
    }

    /// Prints GPU rates against one CPU thread.
    /// `cargo test --release gpu_rates -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gpu_rates() {
        let Some(gpu) = open() else {
            return;
        };
        for line in gpu.report() {
            println!("{line}");
        }
        for n in [92usize, 96, 100] {
            let mut tree = Tree::new(&FAMILIES[2], n);
            tree.build_cuts(&default_cut_layers(&tree, 1 << 30), 16);
            let tree = Arc::new(tree);
            let mut gpu_tree = gpu.prepare(&tree).unwrap();
            let unit = tree.size[unit_depth(&tree)];
            for width in gpu.widths() {
                let started = std::time::Instant::now();
                let mut nodes = 0u64;
                let mut a = 0u128;
                while started.elapsed().as_secs_f64() < 3.0 && a < tree.count {
                    let never = || false;
                    nodes += search_range(&mut gpu_tree, width, a, a + unit, &never).unwrap().unwrap().nodes;
                    a += unit;
                }
                let secs = started.elapsed().as_secs_f64();
                println!(
                    "n={n} {}: {:.3e} nodes/s (batch {}); frontier {:.2}s, GPU {:.2}s for {:.3e} nodes = {:.3e}/s on the GPU alone",
                    width.name(),
                    nodes as f64 / secs,
                    gpu_tree.batch(),
                    gpu_tree.frontier_secs,
                    gpu_tree.gpu_secs,
                    gpu_tree.gpu_nodes as f64,
                    gpu_tree.gpu_nodes as f64 / gpu_tree.gpu_secs.max(1e-9)
                );
                gpu_tree.frontier_secs = 0.0;
                gpu_tree.gpu_secs = 0.0;
                gpu_tree.gpu_nodes = 0;
            }
            let started = std::time::Instant::now();
            let mut nodes = 0u64;
            let mut a = 0u128;
            while started.elapsed().as_secs_f64() < 3.0 && a < tree.count {
                let never = || false;
                let mut cpu = Visit::new(&never);
                tree.search_range(a, a + unit, &mut cpu);
                nodes += cpu.nodes;
                a += unit;
            }
            println!("n={n} one CPU thread: {:.3e} nodes/s", nodes as f64 / started.elapsed().as_secs_f64());
        }
    }

    /// Standalone microbenchmark: 4 GiB random Bloom probes (NonTemporal) vs
    /// bucketed Infinity-Cache-resident probing across 64/128/256 slices.
    /// `cargo test --release bench_bucketed_bloom -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_bucketed_bloom() {
        let gpu = Gpu::open().expect("no GPU");
        let device = &gpu.device;
        let queue = &gpu.queue;
        let half_bytes: u64 = (1u64 << 31) - 4; // ~2 GiB each -> ~4 GiB total (fits max_binding)
        let buf0 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom0"),
            size: half_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let buf1 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom1"),
            size: half_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let max_n: usize = 256 << 20; // 256M probes
        let max_cap_total: u64 = (max_n as u64 * 11 / 10) * 4; // 1.1x headroom, ~1.12 GiB per SoA array
        let p_w = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_w"),
            size: max_cap_total,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let p_mask = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_mask"),
            size: max_cap_total,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let p_ref = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_ref"),
            size: max_cap_total,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("counts"),
            size: 1024 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ring_nodes: u32 = 8 << 20; // 8M parents * 40 B = 320 MB, larger than the 64 MB cache
        let ring = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parent_ring"),
            size: ring_nodes as u64 * 40,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 256 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let wgsl = r#"
@group(0) @binding(0) var<storage, read> buf0: array<u32>;
@group(0) @binding(1) var<storage, read> buf1: array<u32>;
@group(0) @binding(2) var<storage, read_write> p_w: array<u32>;
@group(0) @binding(3) var<storage, read_write> p_mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> p_ref: array<u32>;
@group(0) @binding(5) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(6) var<uniform> params: vec4<u32>; // x=N, y=b_shift, z=bucket_cap, w=bucket_idx

fn fmix32(h0: u32) -> u32 {
    var h = h0;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

@compute @workgroup_size(64)
fn baseline(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let idx = gid.y * ng.x * 64u + gid.x;
    if idx >= params.x { return; }
    let w = fmix32(idx ^ 0x9e3779b9u) & 0x3fffffffu;
    let mask = 1u << (fmix32(idx ^ 0xa54ff53au) & 31u);
    var word: u32;
    if (w >> 29u) == 0u {
        word = buf0[w & 0x1fffffffu];
    } else {
        word = buf1[w & 0x1fffffffu];
    }
    if (word & mask) == mask {
        atomicAdd(&counts[0], 1u);
    }
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let idx = gid.y * ng.x * 64u + gid.x;
    if idx >= params.x { return; }
    let w = fmix32(idx ^ 0x9e3779b9u) & 0x3fffffffu;
    let mask = 1u << (fmix32(idx ^ 0xa54ff53au) & 31u);
    let b = w >> params.y;
    let slot = atomicAdd(&counts[b], 1u);
    if slot < params.z {
        let at = b * params.z + slot;
        p_w[at] = w;
        p_mask[at] = mask;
        p_ref[at] = idx;
    }
}

@compute @workgroup_size(64)
fn probe_bucket(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 64u + gid.x;
    let b = params.w;
    let n = atomicLoad(&counts[b]);
    if i >= n { return; }
    let at = b * params.z + i;
    let w = p_w[at];
    let mask = p_mask[at];
    var word: u32;
    if (w >> 29u) == 0u {
        word = buf0[w & 0x1fffffffu];
    } else {
        word = buf1[w & 0x1fffffffu];
    }
    if (word & mask) == mask {
        atomicAdd(&counts[512], 1u);
    }
}

@group(0) @binding(7) var<storage, read_write> ring: array<u32>;

// After every bucket has been probed: 1 in 32 keys (about the depth-54
// survivor rate) pulls its 40-byte parent from a ring bigger than the
// Infinity Cache. The probe pass does not touch this ring.
@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * ng.x * 64u + gid.x;
    let cap = params.x;
    if cap == 0u { return; }
    let b = i / cap;
    let slot = i % cap;
    if b >= 128u || slot >= atomicLoad(&counts[b]) { return; }
    let r = p_ref[b * cap + slot];
    if (r & 31u) != 0u { return; }
    let base = (r % params.y) * 10u;
    var acc = 0u;
    for (var k = 0u; k < 10u; k++) {
        acc += ring[base + k];
    }
    ring[base] = acc;
}

var<workgroup> wg_cnt: array<atomic<u32>, 128>;
var<workgroup> wg_off: array<u32, 128>;
var<workgroup> wg_gbase: array<u32, 128>;
var<workgroup> lds_w: array<u32, 2048>;
var<workgroup> lds_m: array<u32, 2048>;
var<workgroup> lds_r: array<u32, 2048>;

@compute @workgroup_size(256)
fn scatter_lds(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wid_v: vec3<u32>,
    @builtin(num_workgroups) ng: vec3<u32>,
) {
    let lid = lid_v.x;
    let wg_id = wid_v.y * ng.x + wid_v.x;
    let base_idx = wg_id * 2048u;
    if lid < 128u {
        atomicStore(&wg_cnt[lid], 0u);
    }
    workgroupBarrier();

    var ws: array<u32, 8>;
    var ms: array<u32, 8>;
    var rs: array<u32, 8>;
    var bs: array<u32, 8>;
    var loff: array<u32, 8>;
    for (var k = 0u; k < 8u; k++) {
        let idx = base_idx + k * 256u + lid;
        if idx < params.x {
            let w = fmix32(idx ^ 0x9e3779b9u) & 0x3fffffffu;
            let mask = 1u << (fmix32(idx ^ 0xa54ff53au) & 31u);
            let b = w >> 23u; // 128 buckets
            ws[k] = w;
            ms[k] = mask;
            rs[k] = idx;
            bs[k] = b;
            loff[k] = atomicAdd(&wg_cnt[b], 1u);
        } else {
            bs[k] = 255u;
        }
    }
    workgroupBarrier();

    // Exclusive prefix sum over 128 buckets + single global atomicAdd per bucket
    if lid == 0u {
        var sum = 0u;
        for (var b = 0u; b < 128u; b++) {
            let c = atomicLoad(&wg_cnt[b]);
            wg_off[b] = sum;
            sum += c;
        }
    }
    if lid < 128u {
        let c = atomicLoad(&wg_cnt[lid]);
        if c > 0u {
            wg_gbase[lid] = atomicAdd(&counts[lid], c);
        }
    }
    workgroupBarrier();

    // Stage into LDS grouped by bucket
    for (var k = 0u; k < 8u; k++) {
        let b = bs[k];
        if b < 128u {
            let pos = wg_off[b] + loff[k];
            lds_w[pos] = ws[k];
            lds_m[pos] = ms[k];
            lds_r[pos] = rs[k];
        }
    }
    workgroupBarrier();

    // Coalesced write out to global memory
    let total = min(2048u, params.x - min(params.x, base_idx));
    for (var k = 0u; k < 8u; k++) {
        let pos = k * 256u + lid;
        if pos < total {
            // Find bucket via binary search on wg_off (7 steps)
            var lo = 0u;
            var hi = 128u;
            for (var s = 0u; s < 7u; s++) {
                let mid = (lo + hi) >> 1u;
                if wg_off[mid] <= pos {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let b = lo;
            let slot = wg_gbase[b] + (pos - wg_off[b]);
            if slot < params.z {
                let at = b * params.z + slot;
                p_w[at] = lds_w[pos];
                p_mask[at] = lds_m[pos];
                p_ref[at] = lds_r[pos];
            }
        }
    }
}
"#;

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bench_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: std::num::NonZeroU64::new(16) }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bench_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: p_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: p_mask.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: p_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: counts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &params_buf, offset: 0, size: std::num::NonZeroU64::new(16) }) },
                wgpu::BindGroupEntry { binding: 7, resource: ring.as_entire_binding() },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bench_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let temporal_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bench_temporal"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let make_pipe = |module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p_base = make_pipe(&temporal_mod, "baseline");
        let p_scatter = make_pipe(&temporal_mod, "scatter");
        let p_scatter_lds = make_pipe(&temporal_mod, "scatter_lds");
        let p_probe = make_pipe(&temporal_mod, "probe_bucket");
        let p_gather = make_pipe(&temporal_mod, "gather");

        let sync = || {
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(30)) });
        };
        let dispatch_1d = |pass: &mut wgpu::ComputePass<'_>, n: u32| {
            let needed = n.div_ceil(64).max(1);
            let rows = needed.div_ceil(65535);
            let cols = needed.div_ceil(rows);
            pass.dispatch_workgroups(cols, rows, 1);
        };

        let zeros = vec![0u8; 1024 * 4];
        for &n_m in &[64usize, 128, 256] {
            let n = (n_m << 20) as u32;
            // Baseline (random probes into 4 GiB)
            queue.write_buffer(&counts, 0, &zeros);
            queue.write_buffer(&params_buf, 0, words_as_bytes(&[n, 0, 0, 0]));
            sync();
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&p_base);
                pass.set_bind_group(0, &bg, &[0]);
                dispatch_1d(&mut pass, n);
            }
            queue.submit([enc.finish()]);
            sync();
            let base_ms = t0.elapsed().as_secs_f64() * 1e3;
            println!("N={n_m}M  baseline(4GB random): {base_ms:.2} ms ({:.2} B probes/s)", n as f64 / (base_ms * 1e6));

            for &(buckets, log2_b) in &[(64u32, 6u32), (128, 7), (256, 8)] {
                let b_shift = 30 - log2_b;
                let bucket_cap = ((n as u64 * 11 / 10) / buckets as u64) as u32;
                queue.write_buffer(&counts, 0, &zeros);
                queue.write_buffer(&params_buf, 0, words_as_bytes(&[n, b_shift, bucket_cap, 0]));
                sync();
                let ts = Instant::now();
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&p_scatter);
                    pass.set_bind_group(0, &bg, &[0]);
                    dispatch_1d(&mut pass, n);
                }
                queue.submit([enc.finish()]);
                sync();
                let scatter_ms = ts.elapsed().as_secs_f64() * 1e3;

                let mut pdata = vec![0u32; (buckets as usize) * 64];
                for b in 0..buckets {
                    let off = b as usize * 64;
                    pdata[off] = n;
                    pdata[off + 1] = b_shift;
                    pdata[off + 2] = bucket_cap;
                    pdata[off + 3] = b;
                }
                queue.write_buffer(&params_buf, 0, words_as_bytes(&pdata));
                sync();
                let tp = Instant::now();
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&p_probe);
                    let needed = bucket_cap.div_ceil(64).max(1);
                    let rows = needed.div_ceil(65535);
                    let cols = needed.div_ceil(rows);
                    for b in 0..buckets {
                        pass.set_bind_group(0, &bg, &[b * 256]);
                        pass.dispatch_workgroups(cols, rows, 1);
                    }
                }
                queue.submit([enc.finish()]);
                sync();
                let probe_ms = tp.elapsed().as_secs_f64() * 1e3;
                let total_ms = scatter_ms + probe_ms;
                println!(
                    "  B={buckets:>3} ({:>2} MB/slice): scatter {scatter_ms:.2} ms + probe {probe_ms:.2} ms = {total_ms:.2} ms  (speedup {:.2}x)",
                    4096 / buckets,
                    base_ms / total_ms
                );
                if buckets == 128 {
                    queue.write_buffer(&counts, 0, &zeros);
                    queue.write_buffer(&params_buf, 0, words_as_bytes(&[n, b_shift, bucket_cap, 0]));
                    sync();
                    let tsl = Instant::now();
                    let mut enc = device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&p_scatter_lds);
                        pass.set_bind_group(0, &bg, &[0]);
                        let needed = n.div_ceil(2048).max(1);
                        let rows = needed.div_ceil(65535);
                        let cols = needed.div_ceil(rows);
                        pass.dispatch_workgroups(cols, rows, 1);
                    }
                    queue.submit([enc.finish()]);
                    sync();
                    let lds_ms = tsl.elapsed().as_secs_f64() * 1e3;
                    let total_lds = lds_ms + probe_ms;
                    queue.write_buffer(&params_buf, 0, words_as_bytes(&[bucket_cap, ring_nodes, 0, 0]));
                    sync();
                    let tg = Instant::now();
                    let mut enc = device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&p_gather);
                        pass.set_bind_group(0, &bg, &[0]);
                        dispatch_1d(&mut pass, buckets * bucket_cap);
                    }
                    queue.submit([enc.finish()]);
                    sync();
                    let gather_ms = tg.elapsed().as_secs_f64() * 1e3;
                    let with_gather = lds_ms + probe_ms + gather_ms;
                    println!(
                        "  B=128 (LDS radix): scatter {lds_ms:.2} ms + probe {probe_ms:.2} ms = {total_lds:.2} ms  (speedup {:.2}x)",
                        base_ms / total_lds
                    );
                    println!(
                        "  B=128 (LDS + gather 1/32 from 320 MB ring): + gather {gather_ms:.2} ms = {with_gather:.2} ms  (speedup {:.2}x)",
                        base_ms / with_gather
                    );
                }
            }
        }
    }
}

