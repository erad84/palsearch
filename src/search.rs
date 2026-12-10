//! Jobs, the work queue, checkpoints and the order the dense search goes in.
//!
//! Every positive integer that is a palindrome in both base 2 and base 16
//! belongs to one of six families. Families 5, 7, 9 and F (`Family::sparse`
//! false) are the jobs here: one family at one hex length, or one part of a
//! length, searched by the pruning tree in `prune` on the CPU and the GPU.
//! Families 1 and 3 are not in that queue. `sparse` runs every one of their
//! lengths through `long`, on its own CPU threads.

use crate::prune::{self, Tree, Visit};
use crate::sha256;
use crate::sparse::{BlockTally, SparseState, SPARSE_FAMILIES};
use std::collections::VecDeque;
use std::sync::Arc;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

pub static STOP: AtomicBool = AtomicBool::new(false);

const MODULUS: u16 = 110;
const CHECKPOINT_HEADER: &str = "palsearch-checkpoint-v5";
const CHECKSUM_KEY: &str = "sha256 ";

#[derive(Clone, Copy)]
pub struct Family {
    pub digit: u8,
    pub name: &'static str,
    pub alphabet: &'static [u8],
    /// Families 1 and 3. Searched by `long` on their own CPU threads, not by
    /// this module's jobs, the residue tables, or the GPU.
    pub sparse: bool,
}

pub static FAMILIES: [Family; 6] = [
    Family {
        digit: 0x1,
        name: "1",
        alphabet: &[0, 1],
        sparse: true,
    },
    Family {
        digit: 0x3,
        name: "3",
        alphabet: &[0, 3],
        sparse: true,
    },
    Family {
        digit: 0x5,
        name: "5",
        alphabet: &[0, 2, 5, 7],
        sparse: false,
    },
    Family {
        digit: 0x7,
        name: "7",
        alphabet: &[0, 2, 5, 7],
        sparse: false,
    },
    Family {
        digit: 0x9,
        name: "9",
        alphabet: &[0, 6, 9, 0xF],
        sparse: false,
    },
    Family {
        digit: 0xF,
        name: "F",
        alphabet: &[0, 6, 9, 0xF],
        sparse: false,
    },
];

/// Index of a candidate within its job.
pub type Index = u128;

#[derive(Clone)]
pub struct Job {
    pub family_index: usize,
    pub n: usize,
    /// Which of the length's `parts` this is. A length whose candidates don't
    /// fit one 128-bit index is split by its first free places (see
    /// `prune::part_count`); up to 128 hex digits every length is one part.
    pub part: u128,
    pub parts: u128,
    pub count: Index,
    /// The job is ruled out without a search: by the first-digit filter, or
    /// because `dead`.
    pub skip: bool,
    /// The part's fixed leading places already fail the suffix test.
    pub dead: bool,
    pub filter_desc: String,
}

#[derive(Clone)]
pub struct Hit {
    pub index: Index,
    /// Uppercase hex digits.
    pub hex: String,
    pub decimal: String,
}

impl Hit {
    pub fn binary(&self) -> String {
        let mut out = String::with_capacity(self.hex.len() * 4);
        for c in self.hex.chars() {
            write!(out, "{:04b}", c.to_digit(16).unwrap_or(0)).unwrap();
        }
        out.trim_start_matches('0').to_string()
    }
}

/// The last startup sweep, kept so the next launch can skip it.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchChoice {
    /// A sweep has been stored. Old saves leave this false and are benched once.
    pub saved: bool,
    /// Threads for a families 1 and 3 burst, or for the parallel search when `sparse_parallel`.
    pub sparse_threads: usize,
    /// The GPU rate stayed flat with this many CPU threads, so families 1 and 3 run beside it.
    /// When false, those families run only in bursts and the GPU searches alone.
    pub sparse_parallel: bool,
    /// Levels each GPU searches below a subtree, in startup order.
    pub gpu_levels: Vec<usize>,
    /// Whether that GPU's saved shader width is 64-bit.
    pub gpu_width64: Vec<bool>,
    /// Helper threads per GPU. `0` on a save from before the helper sweep, which
    /// starts at the default instead.
    pub helpers: usize,
}

impl Default for BenchChoice {
    fn default() -> Self {
        Self {
            saved: false,
            sparse_threads: 0,
            sparse_parallel: false,
            gpu_levels: Vec::new(),
            gpu_width64: Vec::new(),
            helpers: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    pub threads: usize,
    pub thread_note: String,
    pub job_index: usize,
    pub n: usize,
    pub family: String,
    /// The part of length `n` being searched (see `Job::part`).
    pub part: u128,
    pub count: Index,
    pub filter_desc: String,
    /// Time spent searching across every session, in seconds.
    pub searched_secs: u64,
    /// Hits found across every session.
    pub hits: u64,
    /// `(start, end, next_index)` rows covering `[0, count)`.
    pub ranges: Vec<Row>,
    /// Proof accounting for the current job, one entry per segment.
    pub segments: Vec<SegmentTally>,
    /// Indices of hits already reported in the current job.
    pub hit_at: Vec<Index>,
    /// Hash of the last proof-log line this save agrees with.
    pub proof_head: String,
    pub proof_lines: u64,
    /// Which fingerprint `segments` hold (see `FINGERPRINT`).
    pub fingerprint: String,
    /// How far every family has got. The current job is family `family` at
    /// `n`, which is also that family's `next`. `family` is `-` (with `n` 0
    /// and no ranges) once families 5, 7, 9 and F have all reached their limit.
    pub schedule: Schedule,
    /// Seconds spent on the current job so far, across sessions.
    pub job_secs: f64,
    /// Families 1 and 3: the totals of each one's unfinished block of lengths
    /// and the hits already reported past its cleared length. Their cleared
    /// length is in `schedule`.
    pub sparse: Vec<SparseState>,
    /// Startup sweep kept from the last bench, if this save has one.
    pub bench: BenchChoice,
}

/// The `family` of a checkpoint with no current job.
pub const NO_JOB: &str = "-";

/// A checkpoint row: `[start, cursor)` is done and `[cursor, end)` is pending.
pub type Row = (Index, Index, Index);

/// One segment's proof accounting: how many of its indices were searched in a
/// session that counted them, and the fingerprint of those indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentTally {
    pub covered: Index,
    /// Numbers that reached the fingerprint test (see `FINGERPRINT`).
    pub ends: u64,
    /// Wrapping sum of `mix_index(index)` over those numbers.
    pub digest: u64,
}

impl SegmentTally {
    pub fn merge(&mut self, other: &SegmentTally) {
        self.covered += other.covered;
        self.ends += other.ends;
        self.digest = self.digest.wrapping_add(other.digest);
    }
}

pub fn merge_tallies(prior: &[SegmentTally], session: &[SegmentTally]) -> Vec<SegmentTally> {
    let mut out = prior.to_vec();
    out.resize(out.len().max(session.len()), SegmentTally::default());
    for (slot, add) in out.iter_mut().zip(session) {
        slot.merge(add);
    }
    out
}

/// Segments are a fixed split of each job, the same for every mode and thread
/// count. Each holds at least `SEGMENT_MIN` indices, which is at least as many as
/// any lookup or scan chunk, and both are powers of two, so no such chunk
/// straddles two segments. Pruning units may span several; their work is split.
const SEGMENT_MIN: Index = 1 << 32;
const SEGMENTS_MAX: Index = 16;

pub fn segment_size(count: Index) -> Index {
    if count <= SEGMENT_MIN {
        count.max(1)
    } else {
        (count / SEGMENTS_MAX).max(SEGMENT_MIN)
    }
}

pub fn segment_count(count: Index) -> usize {
    count.div_ceil(segment_size(count)) as usize
}

/// `[start, end)` of segment `i`.
pub fn segment_bounds(count: Index, i: usize) -> (Index, Index) {
    let size = segment_size(count);
    let start = size * i as Index;
    (start, (start + size).min(count))
}

/// Add `[start, end)` to the segments it overlaps.
fn add_covered(tallies: &mut [SegmentTally], segment_size: Index, start: Index, end: Index) {
    let mut pos = start;
    while pos < end {
        let segment = (pos / segment_size) as usize;
        let stop = end.min((segment as Index + 1) * segment_size);
        tallies[segment].covered += stop - pos;
        pos = stop;
    }
}

#[inline(always)]
pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline(always)]
pub fn mix_index(index: Index) -> u64 {
    mix64(index as u64 ^ mix64((index >> 64) as u64))
}

pub struct Tick {
    /// Hits found since the previous tick.
    pub hits: Vec<Hit>,
    pub ranges: Vec<Row>,
    /// Proof accounting for the work finished in this call, one entry per segment.
    pub tallies: Vec<SegmentTally>,
    /// Candidates searched in this call, including whole ranges ruled out by pruning.
    pub checked: Index,
    /// Pruning-tree nodes tested in this call.
    pub nodes: u64,
    pub elapsed: Duration,
    /// Share of the job's search work done, counting earlier sessions, from 0
    /// to 1. `None` for the first second of a run and for jobs with no live nodes.
    pub work: Option<f64>,
}

/// Nodes of the work map: enough that each is a small share of a job, few
/// enough to find in milliseconds and to tally every second.
const WORK_MAP_NODES: usize = 1 << 16;

/// A job's live nodes at the deepest level with at most `WORK_MAP_NODES` of
/// them, each taken as an equal share of the job's work. Candidates are a poor
/// measure of progress: a range pruned near the top is covered at once, while a
/// live one as wide can take minutes.
struct WorkMap {
    ranges: Vec<(Index, Index)>,
}

impl WorkMap {
    fn new(tree: &Tree) -> Option<Self> {
        let mut deepest = None;
        for depth in tree.start..tree.f {
            match tree.live_ranges(depth, WORK_MAP_NODES) {
                Some(ranges) if ranges.is_empty() => break,
                Some(ranges) => deepest = Some(ranges),
                None => break,
            }
        }
        deepest.map(|ranges| Self { ranges })
    }

    /// Share of the work in the done parts of `rows`, which cover the job in order.
    fn done(&self, rows: &[Row]) -> f64 {
        let mut pending = 0.0;
        let mut i = 0;
        for &(_, end, cursor) in rows {
            if cursor >= end {
                continue;
            }
            while i < self.ranges.len() && self.ranges[i].1 <= cursor {
                i += 1;
            }
            let mut j = i;
            while j < self.ranges.len() && self.ranges[j].0 < end {
                let (a, b) = self.ranges[j];
                pending += (b.min(end) - a.max(cursor)) as f64 / (b - a) as f64;
                j += 1;
            }
        }
        (1.0 - pending / self.ranges.len() as f64).clamp(0.0, 1.0)
    }
}

pub struct JobOutcome {
    pub stopped: bool,
    pub ranges: Vec<Row>,
    pub tallies: Vec<SegmentTally>,
    pub checked: Index,
    pub nodes: u64,
}

/// One family's place in the search.
#[derive(Clone, Debug, PartialEq)]
pub struct FamilyProgress {
    /// The next hex length to search. Every shorter length is finished.
    pub next: usize,
    /// The next part of that length; earlier parts are finished.
    pub part: u128,
    /// Search time of the finished parts of `next`, `None` if all were skipped.
    pub part_secs: Option<f64>,
    /// How many parts of `next` have been searched, and their total time.
    /// Skips are not counted. `0` until one has been searched under a version
    /// that records this; an older save leaves it at 0 and the forecast keeps
    /// the earlier average.
    pub sample_n: u128,
    pub sample_secs: Option<f64>,
    /// `(hex length, seconds)` of the family's last two searched jobs, oldest
    /// first. Jobs ruled out by the first-digit filter take no time and aren't kept.
    pub recent: Vec<(usize, f64)>,
}

/// Where every family has got to, and which job comes next.
///
/// Families 1 and 3 are searched on their own threads (see `sparse`); their
/// entries here only record how far they have got. Families 5, 7, 9 and F
/// each go up one length at a time, and stay level with each other: the next
/// job is always from a family that is furthest behind in hex length. Among
/// those at the same length, a part ruled out without a search is free, then
/// the cheapest remaining length (from recent timings) wins.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    pub families: Vec<FamilyProgress>,
}

/// Assumed cost growth per hex digit, used until a family's jobs are long
/// enough to measure their own.
const DEFAULT_GROWTH: f64 = 1.5;
/// Timings below this are mostly overhead; they are rounded up to it.
const MIN_JOB_SECS: f64 = 0.001;
/// Jobs shorter than this are dominated by one-off costs, such as a residue
/// table first being built at some length, so their ratio says little about
/// how the search itself grows.
const MEASURED_GROWTH_SECS: f64 = 1.0;

impl Default for Schedule {
    fn default() -> Self {
        Self::new()
    }
}

impl Schedule {
    pub fn new() -> Self {
        Self {
            families: vec![
                FamilyProgress {
                    next: 1,
                    part: 0,
                    part_secs: None,
                    sample_n: 0,
                    sample_secs: None,
                    recent: Vec::new(),
                };
                FAMILIES.len()
            ],
        }
    }

    /// A schedule whose current job is `(family, n)`, with nothing else done.
    #[cfg(test)]
    pub fn at(family: usize, n: usize) -> Self {
        let mut schedule = Self::new();
        schedule.families[family].next = n;
        schedule
    }

    /// The longest length this version can search for a family. Families 1
    /// and 3 have no limit. For families 5, 7, 9 and F it is where the part
    /// count stops fitting in 128 bits.
    pub fn max_len(family: usize) -> usize {
        if FAMILIES[family].sparse {
            return usize::MAX;
        }
        let base = FAMILIES[family].alphabet.len();
        (1..=MAX_HEX_DIGITS)
            .rev()
            .find(|&n| prune::part_count(base, n).is_some())
            .unwrap_or(0)
    }

    /// Hex lengths finished for a family, from 1 up.
    pub fn cleared(&self, family: usize) -> usize {
        self.families[family].next - 1
    }

    pub fn family_done(&self, family: usize) -> bool {
        self.families[family].next > Self::max_len(family)
    }

    /// Expected seconds for what is left of a family's next length.
    pub fn estimate(&self, family: usize) -> f64 {
        let progress = &self.families[family];
        let whole = self.length_estimate(family);
        if progress.part == 0 {
            return whole;
        }
        let parts = job_parts(family, progress.next) as f64;
        whole * (parts - progress.part as f64) / parts
    }

    /// Expected seconds for the parts of a family's next length after the one
    /// running. Searched parts are timed on their own; parts the suffix test
    /// or the first-digit filter will skip add nothing. Until one part of this
    /// length has been timed that way, the length's expected time is split
    /// evenly over the parts still ahead. `None` until there is one or the other.
    pub fn parts_after(&self, family: usize) -> Option<f64> {
        let progress = &self.families[family];
        let n = progress.next;
        let parts = job_parts(family, n);
        if progress.part + 1 >= parts {
            return Some(0.0);
        }
        if progress.sample_n > 0 {
            let mean = progress.sample_secs.unwrap_or(0.0) / progress.sample_n as f64;
            let ahead = live_parts_after(family, n, progress.part);
            return Some(mean * ahead as f64);
        }
        let after = (parts - progress.part - 1) as f64;
        let per_part = match progress.part_secs {
            Some(secs) if progress.part > 0 => secs / progress.part as f64,
            _ => {
                let whole = self.length_estimate(family);
                if whole <= 0.0 {
                    return None;
                }
                whole / parts as f64
            }
        };
        Some(per_part * after)
    }

    /// Expected seconds for a family's whole next length, from its recent timings.
    fn length_estimate(&self, family: usize) -> f64 {
        let progress = &self.families[family];
        let steps = |from: usize| progress.next.saturating_sub(from) as i32;
        let default = DEFAULT_GROWTH;
        match progress.recent.as_slice() {
            [] => 0.0,
            [(n, secs)] => secs.max(MIN_JOB_SECS) * default.powi(steps(*n)),
            [.., (n1, t1), (n2, t2)] => {
                let (t1, t2) = (t1.max(MIN_JOB_SECS), t2.max(MIN_JOB_SECS));
                let growth = if n2 > n1 && t1 >= MEASURED_GROWTH_SECS {
                    (t2 / t1).powf(1.0 / (n2 - n1) as f64).clamp(1.0, 3.0)
                } else {
                    default
                };
                t2 * growth.powi(steps(*n2))
            }
        }
    }

    /// The next job for families 5, 7, 9 and F, as `(family_index,
    /// hex_digits, part)`: always a family at the shortest unfinished length,
    /// so the four stay level. Among those, a job ruled out without a search
    /// is free, then the cheapest expected remaining length wins, then the
    /// family listed first. `None` once all four have reached their longest length.
    pub fn next_job(&self) -> Option<(usize, usize, u128)> {
        let cached = lock(&CUT_CACHE).as_ref().map(|(key, _)| key.0.clone());
        let prefer = |family: usize| cached.as_ref().is_some_and(|alphabet| alphabet.as_slice() == FAMILIES[family].alphabet);
        (0..FAMILIES.len())
            .filter(|&family| !FAMILIES[family].sparse && !self.family_done(family))
            .map(|family| {
                let FamilyProgress { next: n, part, .. } = self.families[family];
                let cost = if job_skipped(family, n, part) { 0.0 } else { self.estimate(family) };
                (n, cost, family, part)
            })
            .min_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.total_cmp(&b.1))
                    .then_with(|| prefer(b.2).cmp(&prefer(a.2)))
                    .then(a.2.cmp(&b.2))
            })
            .map(|(n, _, family, part)| (family, n, part))
    }

    /// Mark parts `from..to` of `(family, n)` ruled out together. Returns
    /// whether that cleared the whole length.
    pub fn skip_parts(&mut self, family: usize, n: usize, from: u128, to: u128) -> bool {
        debug_assert!(from < to && to <= job_parts(family, n));
        debug_assert_eq!((self.families[family].next, self.families[family].part), (n, from));
        self.families[family].part = to - 1;
        self.finish(family, n, to - 1, None)
    }

    /// Mark `(family, n, part)` finished. `secs` is its search time, `None`
    /// if it was ruled out without a search. Returns whether that was the
    /// length's last part, so the whole length is now cleared.
    pub fn finish(&mut self, family: usize, n: usize, part: u128, secs: Option<f64>) -> bool {
        let parts = job_parts(family, n);
        let progress = &mut self.families[family];
        debug_assert_eq!((progress.next, progress.part), (n, part), "family {} finished out of order", FAMILIES[family].name);
        if let Some(secs) = secs {
            *progress.part_secs.get_or_insert(0.0) += secs;
            *progress.sample_secs.get_or_insert(0.0) += secs;
            progress.sample_n += 1;
        }
        if part + 1 < parts {
            progress.part = part + 1;
            return false;
        }
        progress.next = n + 1;
        progress.part = 0;
        progress.sample_n = 0;
        progress.sample_secs = None;
        if let Some(secs) = progress.part_secs.take() {
            progress.recent.push((n, secs));
            if progress.recent.len() > 2 {
                progress.recent.remove(0);
            }
        }
        true
    }

    /// One line per family for the console: how far each has been cleared.
    pub fn report(&self) -> Vec<String> {
        (0..FAMILIES.len())
            .map(|family| {
                let cleared = self.cleared(family);
                let max = Self::max_len(family);
                let state = if FAMILIES[family].sparse {
                    "no length limit".to_string()
                } else if self.family_done(family) {
                    format!("finished (this version's limit is {max} hex digits)")
                } else {
                    let FamilyProgress { next, part, .. } = self.families[family];
                    let parts = job_parts(family, next);
                    if parts > 1 {
                        format!("next {next} (part {} of {parts}) of {max}", part + 1)
                    } else {
                        format!("next {next} of {max}")
                    }
                };
                format!("  family {}: cleared through {cleared} hex digits, {state}", FAMILIES[family].name)
            })
            .collect()
    }
}

pub fn family_index(name: &str) -> Option<usize> {
    FAMILIES.iter().position(|family| family.name == name)
}

/// Longest hex length the main pruning tree holds in fixed decimal limbs:
/// 256 hex digits (families 5, 7, 9 and F split into parts past 128).
/// In a live run, families 1 and 3 use `long::search_length` at every length.
pub const MAX_HEX_DIGITS: usize = 256;

/// The whole of length `n`, or its first part when it is split.
pub fn build_job(family_index: usize, n: usize) -> Job {
    build_part(family_index, n, 0)
}

/// How many parts length `n` of a family is searched in.
pub fn job_parts(family_index: usize, n: usize) -> u128 {
    prune::part_count(FAMILIES[family_index].alphabet.len(), n)
        .unwrap_or_else(|| panic!("family {} at {n} hex digits has too many parts", FAMILIES[family_index].name))
}

/// Parts of `(family, n)` after `part` that a search will actually run.
/// The suffix test and the first-digit filter are both applied. One walk of
/// the length's fixed places.
fn live_parts_after(family_index: usize, n: usize, part: u128) -> u128 {
    let parts = job_parts(family_index, n);
    if part + 1 >= parts {
        return 0;
    }
    let family = &FAMILIES[family_index];
    let tree = Tree::new_part(family, n, 0);
    tree.count_parts(part + 1, parts, |st| !part_lead_skipped(family.digit, &tree, st))
}

/// The first-digit filter, for a part whose prefix state is `st`.
fn part_lead_skipped(bookend: u8, tree: &Tree, st: &prune::State) -> bool {
    let ((min_len, min_first), (max_len, max_first)) = tree.part_bounds(st);
    let pairs = possible_first_digits(min_len, min_first, max_len, max_first);
    let second = if crate::ab::cull_lead() { tree.part_second_digit(st) } else { None };
    let (lo, hi) = accept_masks(bookend, &pairs, second);
    mask_count(lo, hi) == 0
}

pub fn build_part(family_index: usize, n: usize, part: u128) -> Job {
    let family = &FAMILIES[family_index];
    let parts = job_parts(family_index, n);
    let tree = Tree::new_part(family, n, part);
    let ((min_len, min_first), (max_len, max_first)) = tree.extremes();
    let pairs = possible_first_digits(min_len, min_first, max_len, max_first);
    let second = if crate::ab::cull_lead() { tree.shared_second_digit() } else { None };
    let (accept_lo, accept_hi) = accept_masks(family.digit, &pairs, second);
    let ruled_out = mask_count(accept_lo, accept_hi) == 0;
    // A few free levels under the fixed prefix can lock another leading digit
    // and fail the suffix test. That skips the part before any bitmap or GPU
    // setup. The bitmaps are already shared by every part of the length.
    let early = tree.dies_before_search();
    let filter_desc = if ruled_out {
        format!("skip: {}", describe_skip_lead(&pairs, second))
    } else if tree.dead || early {
        "skip: fixed leading places fail the suffix test".to_string()
    } else {
        describe_accept(accept_lo, accept_hi)
    };
    Job {
        family_index,
        n,
        part,
        parts,
        count: tree.count,
        skip: ruled_out || tree.dead || early,
        dead: tree.dead || early,
        filter_desc,
    }
}

/// The end (exclusive) of the run of dead parts that starts at `part`, a
/// dead part: the next part whose fixed places pass, or the length's last part
/// plus one. Long lengths are mostly dead parts, so they are skipped a run at
/// a time rather than one by one.
pub fn dead_run_end(family_index: usize, n: usize, part: u128) -> u128 {
    let probe = Tree::new_part(&FAMILIES[family_index], n, part);
    debug_assert!(probe.dead || probe.dies_before_search(), "part {part} is not dead");
    probe.next_live_part(part).unwrap_or_else(|| job_parts(family_index, n))
}

/// Whether `(family, n, part)` is ruled out without a search, remembered so
/// the scheduler can ask about every family's next job on every pick.
fn job_skipped(family: usize, n: usize, part: u128) -> bool {
    type Key = (usize, usize, u128);
    static KNOWN: Mutex<Vec<(Key, bool)>> = Mutex::new(Vec::new());
    let key = (family, n, part);
    if let Some(&(_, skip)) = lock(&KNOWN).iter().find(|(known, _)| *known == key) {
        return skip;
    }
    let skip = build_part(family, n, part).skip;
    let mut known = lock(&KNOWN);
    // Only each family's next job is ever asked about; drop older answers.
    known.retain(|((f, len, p), _)| *f != family || (*len, *p) > (n, part));
    known.push((key, skip));
    skip
}

/// Search one job. `ranges` are checkpoint rows: `[start, cursor)` of each row is
/// done and `[cursor, end)` is still to search. They are split across `threads`
/// workers through a shared queue, so any thread count can resume any save.
/// Hits at `known_hits` were reported before and are not reported again.
pub fn execute_job(job: &Job, ranges: &[Row], known_hits: &[Index], threads: usize, on_tick: impl FnMut(&Tick)) -> JobOutcome {
    if job.skip {
        // The first-digit filter rules the whole job out: every pending range is done.
        let mut tallies = vec![SegmentTally::default(); segment_count(job.count)];
        let mut checked = 0;
        for &(_, end, cursor) in ranges {
            add_covered(&mut tallies, segment_size(job.count), cursor, end);
            checked += end.saturating_sub(cursor);
        }
        return JobOutcome {
            stopped: false,
            ranges: ranges.iter().map(|&(start, end, _)| (start, end, end)).collect(),
            tallies,
            checked,
            nodes: 0,
        };
    }
    let mut shared = JobShared::new(job);
    shared.known_hits = known_hits.to_vec();
    run_job(job, &shared, ranges, threads, &STOP, on_tick)
}

/// The proof log's name for the per-segment fingerprint: the numbers that
/// agree with their own decimal reverse mod 2^min(digits, 128) and 5^min(digits, 27).
pub const FINGERPRINT: &str = "prune-2adic";

fn run_job(
    job: &Job,
    shared: &JobShared,
    ranges: &[Row],
    threads: usize,
    halt: &AtomicBool,
    on_tick: impl FnMut(&Tick),
) -> JobOutcome {
    run_job_with(job, shared, ranges, threads, halt, None, on_tick)
}

/// `run_job`, with `gate` (for the startup benchmark) able to hold back CPU
/// workers and GPUs and keeping a running count of the nodes tested.
fn run_job_with(
    job: &Job,
    shared: &JobShared,
    ranges: &[Row],
    threads: usize,
    halt: &AtomicBool,
    gate: Option<&Gate>,
    mut on_tick: impl FnMut(&Tick),
) -> JobOutcome {
    // Each GPU chosen at startup gets one extra worker and its slots: the
    // region it cuts units from, and unit slots sized to that GPU's helpers.
    // A GPU joins only jobs still running after `GPU_JOIN_AFTER`, and gets
    // ready while the CPU searches. One that failed earlier is reopened by
    // its worker when its retry is due. The slots are the CPU workers', then
    // every GPU's region, then every GPU's units, so that each region comes
    // before its units in the order a snapshot locks them.
    let gpus = if crate::gpu::Gpu::suits(&shared.tree) { gpu_count() } else { 0 };
    // Zero searching CPU workers is allowed when a GPU is feeding the job.
    // One parked worker still drains the edge slivers the GPU hands back.
    let edge_only = gpus > 0 && threads == 0;
    let cpu_slots = if edge_only { 1 } else if gpus > 0 { threads } else { threads.max(1) };
    // One carve region per helper, so a sweep that picks dozens of helpers on a
    // large CPU gives each of them its own slot instead of sharing 16.
    let (region_counts, unit_slots_per): (Vec<usize>, Vec<usize>) = {
        let entries = lock(&GPUS);
        (0..gpus)
            .map(|i| {
                let helpers = entries.get(i).map(|e| e.helpers.max(1)).unwrap_or(crate::gpu::HELPERS);
                (helpers, (crate::gpu::LANES + 2) * crate::gpu::MAX_MERGED_PIECES + helpers)
            })
            .unzip()
    };
    let gpu_region_slots: usize = region_counts.iter().sum();
    let queue = WorkQueue::new(shared, ranges, (cpu_slots + gpu_region_slots).max(1));
    let unit_slots_total: usize = unit_slots_per.iter().sum();
    let slots: Vec<Slot> =
        (0..cpu_slots + gpu_region_slots + unit_slots_total).map(|_| Slot::new(shared.segments)).collect();
    let hits: Mutex<Vec<Hit>> = Mutex::new(Vec::new());

    let started = Instant::now();
    let pending_hits = || !lock(&hits).is_empty();
    let work_map: std::cell::OnceCell<Option<WorkMap>> = std::cell::OnceCell::new();
    let tick_now = || {
        // Snapshot before draining hits: a hit is published before its chunk is
        // finished, so every hit inside a saved done range is in this tick. Hits
        // in chunks still pending are re-found on resume and dropped by `known_hits`.
        let (rows, tallies) = snapshot_rows(&queue, &slots, job.count, shared.segments);
        let found = std::mem::take(&mut *lock(&hits));
        let checked = tallies.iter().map(|tally| tally.covered).sum();
        let elapsed = started.elapsed();
        let map = if elapsed >= Duration::from_secs(1) {
            work_map.get_or_init(|| WorkMap::new(&shared.tree)).as_ref()
        } else {
            None
        };
        Tick {
            hits: found,
            work: map.map(|map| map.done(&rows)),
            ranges: rows,
            tallies,
            checked,
            nodes: slots.iter().map(|slot| slot.nodes.load(Ordering::Relaxed)).sum::<u64>(),
            elapsed,
        }
    };

    on_tick(&tick_now());

    // `halt` ends the run; a bench `gate.restart` also ends it so the next
    // timing can start clean. Either flag must stop workers and the GPU stream.
    let stopping = || {
        halt.load(Ordering::Relaxed)
            || STOP.load(Ordering::Relaxed)
            || gate.is_some_and(|g| g.restart.load(Ordering::Relaxed))
    };
    thread::scope(|scope| {
        // The slots work may be taken from: every CPU worker's, then every GPU's regions.
        let victims = &slots[..cpu_slots + gpu_region_slots];
        let mut handles = spawn_workers(scope, shared, &queue, victims, cpu_slots, edge_only, gate, &hits, halt);
        let mut units_at = cpu_slots + gpu_region_slots;
        let mut regions_at = cpu_slots;
        for index in 0..gpus {
            let unit_slots = unit_slots_per[index];
            let (queue, units, hits) = (&queue, &slots[units_at..units_at + unit_slots], &hits);
            units_at += unit_slots;
            let regions_len = region_counts[index];
            let place = GpuPlace {
                index,
                victims,
                regions_start: regions_at,
                regions_len,
                units,
            };
            regions_at += regions_len;
            handles.push(scope.spawn(move || join_with_gpu(shared, queue, place, gate, hits, halt, started)));
        }
        let mut last_draw = Instant::now();
        // A bench reads `gate.nodes` (updated below, no locks). Snapshotting
        // every slot for `on_tick` stays at 1 Hz: doing it every 20 ms holds
        // every slot lock and starves the GPU, so the combined rate collapses.
        let tick_every = Duration::from_secs(1);
        loop {
            // Most early jobs finish in microseconds: poll fast at first. A
            // benchmark polls often so that its node count is up to date.
            let pause = if gate.is_some() || started.elapsed() < Duration::from_millis(200) {
                2
            } else {
                50
            };
            thread::sleep(Duration::from_millis(pause));
            if let Some(gate) = gate {
                let nodes: u64 = slots.iter().map(|slot| slot.nodes.load(Ordering::Relaxed)).sum();
                gate.nodes.store(gate.base.load(Ordering::Relaxed) + nodes, Ordering::Relaxed);
            }
            let stopping = stopping();
            let all_done = handles.iter().all(|handle| handle.is_finished());
            // The bench throws ticks away. Snapshotting every slot locks them
            // all and stalls this counter, so a 2s window can miss the GPU.
            if gate.is_none() && (stopping || all_done || pending_hits() || last_draw.elapsed() >= tick_every) {
                on_tick(&tick_now());
                last_draw = Instant::now();
            }
            if stopping || all_done {
                break;
            }
        }
    });

    let final_tick = tick_now();
    on_tick(&final_tick);
    JobOutcome {
        stopped: stopping(),
        ranges: final_tick.ranges,
        tallies: final_tick.tallies,
        checked: final_tick.checked,
        nodes: final_tick.nodes,
    }
}

/// The large job every startup benchmark runs, a dense length far too big to
/// finish in the window. Its results are thrown away.
pub fn bench_job() -> Job {
    // Billions of nodes, so no trial runs out of work: a job that ends inside
    // the window makes more threads look no faster, or slower.
    for n in [104, 103, 102, 101] {
        for family in 2..FAMILIES.len() {
            let job = build_job(family, n);
            if !job.skip {
                return job;
            }
        }
    }
    build_job(2, 104)
}

/// The startup benchmark's job when GPUs search too. The CPU-only one is
/// done in a couple of seconds at a GPU's pace, and a job that keeps
/// restarting inside the timings makes every thread count look the same:
/// this one is tens of billions of nodes, half a minute or more of work, with
/// the Bloom filter tables long jobs use (built on the GPU in a second or two).
pub fn gpu_bench_job() -> Job {
    for n in [116, 117, 115, 118] {
        for family in 2..FAMILIES.len() {
            let job = build_job(family, n);
            if !job.skip {
                return job;
            }
        }
    }
    build_job(2, 116)
}

/// Tree nodes per second over `window`, after `warmup`. `None` if Ctrl+C was pressed.
pub fn measure_rate(job: &Job, threads: usize, warmup: Duration, window: Duration) -> Option<f64> {
    let shared = JobShared::new(job);
    let queue = WorkQueue::new(&shared, &[(0, job.count, 0)], threads);
    let slots: Vec<Slot> = (0..threads.max(1)).map(|_| Slot::new(shared.segments)).collect();
    let hits: Mutex<Vec<Hit>> = Mutex::new(Vec::new());
    let halt = AtomicBool::new(false);
    let checked = || -> u64 { slots.iter().map(|slot| slot.nodes.load(Ordering::Relaxed)).sum::<u64>() };
    let mut rate = None;
    thread::scope(|scope| {
        spawn_workers(scope, &shared, &queue, &slots, slots.len(), false, None, &hits, &halt);
        if sleep_unless_stopped(warmup) {
            let before = checked();
            let started = Instant::now();
            if sleep_unless_stopped(window) {
                let done = checked() - before;
                rate = Some(done as f64 / started.elapsed().as_secs_f64().max(1e-9));
            }
        }
        halt.store(true, Ordering::Relaxed);
    });
    rate
}

/// The startup benchmark's controls over a job it keeps running: how many CPU
/// workers may search (the rest wait, holding no work), which GPUs may take
/// new units, and the tree nodes tested so far.
struct Gate {
    cpu_active: AtomicUsize,
    gpu_on: Vec<AtomicBool>,
    /// GPU workers searching right now.
    gpus_running: AtomicUsize,
    /// Nodes tested, counting earlier runs of the job.
    nodes: AtomicU64,
    /// Nodes tested by the runs that have finished.
    base: AtomicU64,
    /// Runs of the job started so far.
    runs: AtomicU64,
    /// Set to end the current run early, so the next starts afresh.
    restart: AtomicBool,
}

/// The startup benchmark running CPU workers and every GPU chosen so far on
/// one job, for `Bench::rate` to time with different numbers of each. The
/// job starts again whenever it finishes.
pub struct Bench<'a> {
    gate: &'a Gate,
}

/// Time the benchmark takes to settle after the thread count or the GPUs change.
const BENCH_SETTLE: Duration = Duration::from_millis(300);

impl Bench<'_> {
    /// Wait until every GPU is searching, or `limit` passes. Returns how many are.
    pub fn wait_for_gpus(&self, limit: Duration) -> usize {
        let wanted = self.gate.gpu_on.len();
        let until = Instant::now() + limit;
        while self.gate.gpus_running.load(Ordering::Relaxed) < wanted && Instant::now() < until {
            if STOP.load(Ordering::Relaxed) {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        self.gate.gpus_running.load(Ordering::Relaxed)
    }

    /// End the current run and wait until the next has every GPU searching
    /// again, so a GPU's new level count takes effect. `false` if Ctrl+C was
    /// pressed or a GPU did not come back within `limit`.
    pub fn restart(&self, limit: Duration) -> bool {
        let runs = self.gate.runs.load(Ordering::Relaxed);
        self.gate.restart.store(true, Ordering::Relaxed);
        let until = Instant::now() + limit;
        while self.gate.runs.load(Ordering::Relaxed) == runs {
            if STOP.load(Ordering::Relaxed) || Instant::now() >= until {
                return false;
            }
            thread::sleep(Duration::from_millis(5));
        }
        self.wait_for_gpus(until.saturating_duration_since(Instant::now())) == self.gate.gpu_on.len()
    }

    /// Tree nodes a second over `window`, CPU and GPUs together, with
    /// `threads` CPU workers searching and the GPUs `on` allows. A window the
    /// job restarted in is timed again, as the GPUs sit out the start of each
    /// run. `None` if Ctrl+C was pressed.
    pub fn rate(&self, threads: usize, on: &[bool], window: Duration) -> Option<f64> {
        self.gate.cpu_active.store(threads, Ordering::Relaxed);
        for (gpu, &allowed) in self.gate.gpu_on.iter().zip(on) {
            gpu.store(allowed, Ordering::Relaxed);
        }
        // Each sample starts a fresh run. Changing the thread count on the
        // live job was leaving the GPU with no batches (the next count then
        // read ~1e6/s and the level restart never came back).
        if !self.restart(Duration::from_secs(30)) {
            return None;
        }
        let mut rate = 0.0;
        for _ in 0..3 {
            let runs = self.gate.runs.load(Ordering::Relaxed);
            if !sleep_unless_stopped(BENCH_SETTLE) {
                return None;
            }
            let before = self.gate.nodes.load(Ordering::Relaxed);
            let started = Instant::now();
            if !sleep_unless_stopped(window) {
                return None;
            }
            let done = self.gate.nodes.load(Ordering::Relaxed).saturating_sub(before);
            rate = done as f64 / started.elapsed().as_secs_f64().max(1e-9);
            if self.gate.runs.load(Ordering::Relaxed) == runs {
                break;
            }
        }
        Some(rate)
    }
}

/// Run `job` again and again on up to `max_threads` CPU workers and every
/// GPU set with `set_gpus`, while `drive` times it through a `Bench`. The
/// results are thrown away.
pub fn bench_together<R>(job: &Job, max_threads: usize, drive: impl FnOnce(&Bench) -> R) -> R {
    // `thread::scope` so GpuTree / VRAM always drop when the bench ends. Do not
    // abandon this thread: a leaked GpuTree keeps ~10+ GB of buffers alive and
    // the live search then OOMs on the next prepare.
    let shared = JobShared::new(job);
    let gate = Gate {
        cpu_active: AtomicUsize::new(1),
        gpu_on: (0..gpu_count()).map(|_| AtomicBool::new(true)).collect(),
        gpus_running: AtomicUsize::new(0),
        nodes: AtomicU64::new(0),
        base: AtomicU64::new(0),
        runs: AtomicU64::new(0),
        restart: AtomicBool::new(false),
    };
    let halt = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            let all = [(0, job.count, 0)];
            while !halt.load(Ordering::Relaxed) && !STOP.load(Ordering::Relaxed) {
                gate.restart.store(false, Ordering::Relaxed);
                gate.runs.fetch_add(1, Ordering::Relaxed);
                let outcome = run_job_with(job, &shared, &all, max_threads.max(1), &halt, Some(&gate), |_| {});
                gate.base.fetch_add(outcome.nodes, Ordering::Relaxed);
            }
        });
        let result = drive(&Bench { gate: &gate });
        halt.store(true, Ordering::Relaxed);
        gate.restart.store(true, Ordering::Relaxed);
        // Leave GPUs off: turning them back on here re-enters prepare into a
        // full card and wedges the job thread so this scope never returns.
        for on in &gate.gpu_on {
            on.store(false, Ordering::Relaxed);
        }
        for i in 0..gpu_count() {
            if let Some((gpu, _)) = current_gpu(i) {
                gpu.force_free_lanes();
            }
        }
        result
    })
}

/// Where one GPU works in a job: which of the GPUs it is, the slots work may
/// be taken from with its per-helper region slots among them at
/// `regions_start..regions_start + regions_len`, and its unit slots.
#[derive(Clone, Copy)]
struct GpuPlace<'a> {
    index: usize,
    victims: &'a [Slot],
    regions_start: usize,
    regions_len: usize,
    units: &'a [Slot],
}

/// Tree nodes per second the GPU searches alone on the pruning benchmark job,
/// including the CPU's share of building its frontier. `Ok(None)` if Ctrl+C.
pub fn measure_gpu_rate(
    job: &Job,
    gpu: &Arc<crate::gpu::Gpu>,
    width: crate::gpu::IntWidth,
    window: Duration,
) -> Result<Option<f64>, String> {
    Ok(measure_gpu_stream(job, gpu, width, window)?.map(|(rate, _)| rate))
}

/// `measure_gpu_rate`, with where the GPU stream's time went.
pub fn measure_gpu_stream(
    job: &Job,
    gpu: &Arc<crate::gpu::Gpu>,
    width: crate::gpu::IntWidth,
    window: Duration,
) -> Result<Option<(f64, crate::gpu::StreamStats)>, String> {
    Ok(gpu_alone(job, gpu, width, window, false)?.map(|(rate, stats, _)| (rate, stats)))
}

/// The GPU alone on `job` for `window`: its rate, its stream's time split,
/// and with `profile`, its level-by-level report.
fn gpu_alone(
    job: &Job,
    gpu: &Arc<crate::gpu::Gpu>,
    width: crate::gpu::IntWidth,
    window: Duration,
    profile: bool,
) -> Result<Option<(f64, crate::gpu::StreamStats, Vec<String>)>, String> {
    let shared = JobShared::new(job);
    let tree = &shared.tree;
    let mut gpu_tree = gpu.prepare(tree).map_err(|e| e.to_string())?;
    if profile && !gpu_tree.profile(true) {
        return Err("this GPU can't time levels inside a pass".to_string());
    }
    let depth = gpu_tree.unit_depth();
    let d0 = gpu_tree.d0;
    let packer = gpu_tree.packer();
    let halted = || STOP.load(Ordering::Relaxed);
    let started = Instant::now();
    // A test can ask for a fixed slice of the job instead of a time window,
    // `PALSEARCH_GPU_SLICE=n` for the 1/n of it starting halfway: the same
    // work whatever the settings, so their times compare and their node
    // counts must agree.
    let slice = if cfg!(test) {
        std::env::var("PALSEARCH_GPU_SLICE").ok().and_then(|text| text.parse::<Index>().ok()).filter(|&n| n > 0)
    } else {
        None
    };
    // `PALSEARCH_GPU_SLICE_AT=p` starts the slice p% of the way in instead.
    let at = if cfg!(test) {
        std::env::var("PALSEARCH_GPU_SLICE_AT").ok().and_then(|text| text.parse::<Index>().ok()).unwrap_or(50).min(99)
    } else {
        50
    };
    let (from, end) = match slice {
        Some(n) => (tree.count / 100 * at, tree.count / 100 * at + tree.count / n),
        None => (0, tree.count),
    };
    // Parallel per-helper cursors with work-stealing aligned to `size[d0]` so
    // all helpers walk `first_unit` + `frontier` concurrently without
    // serializing behind a single mutex or splitting a `d0` subtree.
    let region_n = crate::gpu::clamp_helpers(gpu.helpers()).max(1);
    let align = tree.size[d0].max(1);
    let total_span = end.saturating_sub(from);
    let regions: Vec<Mutex<(Index, Index)>> = (0..region_n)
        .map(|i| {
            let raw_a = if i == 0 {
                from
            } else {
                let raw = from + total_span / region_n as Index * i as Index;
                let snapped = from + ((raw - from) / align) * align;
                snapped.clamp(from, end)
            };
            let raw_b = if i + 1 == region_n {
                end
            } else {
                let raw = from + total_span / region_n as Index * (i + 1) as Index;
                let snapped = from + ((raw - from) / align) * align;
                snapped.clamp(from, end)
            };
            Mutex::new(if raw_a < raw_b { (raw_a, raw_b) } else { (0, 0) })
        })
        .collect();
    let free_regions: Mutex<Vec<usize>> = Mutex::new((0..region_n).rev().collect());
    let walked_total = AtomicU64::new(0);
    let steal_half = |into_idx: usize| -> bool {
        let mut best: Option<(Index, usize)> = None;
        for (i, reg) in regions.iter().enumerate() {
            if i == into_idx {
                continue;
            }
            let (a, b) = *lock(reg);
            let w = b.saturating_sub(a);
            if w >= 2 && best.is_none_or(|(bw, _)| w > bw) {
                best = Some((w, i));
            }
        }
        let Some((_, victim_idx)) = best else {
            return false;
        };
        let stolen = {
            let mut v = lock(&regions[victim_idx]);
            let (va, vb) = *v;
            if vb <= va + 1 {
                None
            } else {
                let raw_mid = va + (vb - va) / 2;
                let snapped = va + ((raw_mid - va) / align) * align;
                let mid = if snapped > va && snapped < vb { snapped } else { raw_mid };
                v.1 = mid;
                Some((mid, vb))
            }
        };
        if let Some(range) = stolen {
            *lock(&regions[into_idx]) = range;
            true
        } else {
            false
        }
    };
    let next = |tag: usize| {
        if halted() || (slice.is_none() && started.elapsed() >= window) {
            return None;
        }
        let r = lock(&free_regions).pop().unwrap_or(0);
        let carved = loop {
            if halted() || (slice.is_none() && started.elapsed() >= window) {
                break None;
            }
            let (lo, hi) = *lock(&regions[r]);
            if lo >= hi {
                if !steal_half(r) {
                    break None;
                }
                continue;
            }
            let mut walked = 0u64;
            let found = tree.first_unit(lo, hi, depth, &mut walked);
            walked_total.fetch_add(walked, Ordering::Relaxed);
            let mut state = lock(&regions[r]);
            let end_now = state.1;
            match found {
                Some((ua, ub)) if ua < end_now => {
                    let ub = ub.min(end_now);
                    state.0 = ub;
                    if state.0 >= state.1 {
                        *state = (0, 0);
                    }
                    break Some((ua, ub));
                }
                _ => {
                    *state = (0, 0);
                }
            }
        };
        lock(&free_regions).push(r);
        let (ua, ub) = carved?;
        let (unit, _partials) = crate::gpu::prepare_stream_unit(tree, d0, &packer, tag, ua, ub, &halted)?;
        Some(unit)
    };
    let mut nodes = 0u64;
    let mut leaves = 0u64;
    let mut leaf_digest = 0u64;
    let mut done = |unit: crate::gpu::StreamUnit| {
        nodes += unit.nodes;
        leaves += unit.leaves.len() as u64;
        for &leaf in &unit.leaves {
            leaf_digest = leaf_digest.wrapping_add(mix_index(leaf));
        }
    };
    let tags = gpu.unit_slots();
    match crate::gpu::stream(&mut gpu_tree, width, tags, &next, &mut done, &|_, _| {}, &halted) {
        Ok(true) => {}
        Ok(false) => return Ok(None),
        Err(error) => return Err(error.to_string()),
    }
    let nodes = nodes + walked_total.load(Ordering::Relaxed);
    gpu_tree.stats.leaves = leaves;
    gpu_tree.stats.leaf_digest = leaf_digest;
    let report = if profile { gpu_tree.profile_report() } else { Vec::new() };
    Ok(Some((nodes as f64 / started.elapsed().as_secs_f64().max(1e-9), gpu_tree.stats, report)))
}

fn sleep_unless_stopped(duration: Duration) -> bool {
    let until = Instant::now() + duration;
    while Instant::now() < until {
        if STOP.load(Ordering::Relaxed) {
            return false;
        }
        thread::sleep(Duration::from_millis(10).min(until.saturating_duration_since(Instant::now())));
    }
    !STOP.load(Ordering::Relaxed)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// A worker's claimed work and the proof accounting of what it finished.
/// Both change together under one lock, so a snapshot never sees a range as
/// both pending and counted, or as neither.
struct SlotState {
    /// Claimed and not yet counted: a CPU worker's region, or one GPU unit.
    range: (Index, Index),
    /// The end of the unit being searched, from `range.0`; other workers may
    /// take only what lies past it.
    busy: Index,
    tallies: Vec<SegmentTally>,
}

/// One worker's progress, on its own cache line.
#[repr(C, align(64))]
struct Slot {
    state: Mutex<SlotState>,
    nodes: AtomicU64,
}

impl Slot {
    fn new(segments: usize) -> Self {
        Self {
            state: Mutex::new(SlotState {
                range: (0, 0),
                busy: 0,
                tallies: vec![SegmentTally::default(); segments.max(1)],
            }),
            nodes: AtomicU64::new(0),
        }
    }

    /// The unit `[start, end)` at the front of the slot's range is done: all of
    /// it is covered, and `leaves` are the numbers in it that reached the leaf test.
    fn finish_unit(&self, start: Index, end: Index, leaves: &[Index], segment_size: Index) {
        let mut state = lock(&self.state);
        debug_assert_eq!(state.range.0, start, "units are counted in order");
        add_covered(&mut state.tallies, segment_size, start, end);
        for &leaf in leaves {
            let entry = &mut state.tallies[(leaf / segment_size) as usize];
            entry.ends += 1;
            entry.digest = entry.digest.wrapping_add(mix_index(leaf));
        }
        state.range.0 = end;
        state.busy = end;
        if state.range.0 >= state.range.1 {
            state.range = (0, 0);
            state.busy = 0;
        }
    }

    /// The next live unit at `depth` in this CPU worker's range: the ground
    /// before it is counted as ruled out and the unit is marked busy. `None`
    /// once the range is used up, all of it counted.
    ///
    /// The tree walk happens outside every lock. Meanwhile another worker may
    /// take the far end of the range, so the unit is cut to what is still ours.
    fn next_unit(&self, tree: &Tree, depth: usize, segment_size: Index) -> Option<(Index, Index)> {
        let (lo, hi) = lock(&self.state).range;
        if lo >= hi {
            return None;
        }
        let mut walked = 0u64;
        let found = tree.first_unit(lo, hi, depth, &mut walked);
        self.nodes.fetch_add(walked, Ordering::Relaxed);
        let mut state = lock(&self.state);
        let end = state.range.1;
        match found {
            Some((from, stop)) if from < end => {
                add_covered(&mut state.tallies, segment_size, lo, from);
                let stop = stop.min(end);
                state.range.0 = from;
                state.busy = stop;
                Some((from, stop))
            }
            _ => {
                add_covered(&mut state.tallies, segment_size, lo, end);
                state.range = (0, 0);
                state.busy = 0;
                None
            }
        }
    }
}

/// Memory for a pruning job's residue bitmaps: a quarter of the machine's RAM,
/// up to 7 GB. On 32 GB that holds the 3.8 GB 5^15 layer, the three 763 MB
/// 5^14 layers and the small ones; with 16 GB the 5^15 layer is left out.
pub fn cut_memory() -> usize {
    const MAX: u64 = 7 << 30;
    if cfg!(test) {
        if let Some(gb) = std::env::var("PALSEARCH_CUT_GB").ok().and_then(|text| text.parse::<usize>().ok()) {
            return gb << 30;
        }
    }
    let ram = crate::cpu::total_memory().unwrap_or(16 << 30);
    (ram / 4).min(MAX) as usize
}

/// A job with at most this many nodes left just above its first bitmap is
/// searched without bitmaps. Each such node has a subtree of about 16 levels,
/// a few thousand nodes without the bitmaps' cuts.
const FEW_SURVIVORS: u64 = 2000;

type CutKey = (Vec<u8>, usize, Vec<(u32, usize)>);

/// The last job's bitmaps, keyed by alphabet, length and layers.
static CUT_CACHE: Mutex<Option<(CutKey, Vec<Option<Arc<Vec<u64>>>>)>> = Mutex::new(None);

struct Pending {
    /// Live regions not yet claimed, in index order.
    rows: VecDeque<(Index, Index)>,
    /// Edge slivers the GPU handed back. CPU workers drain these; the GPU does not.
    edges: VecDeque<(Index, Index)>,
    /// Ranges the pruning tree proved empty when the regions were found.
    tallies: Vec<SegmentTally>,
}

/// Live regions per CPU worker the queue starts with: enough that workers
/// rarely need to take work from each other before the end of a job.
const REGIONS_PER_WORKER: usize = 64;
const MIN_REGIONS: usize = 1024;

/// Unclaimed work, as live regions of the tree. A claim moves a region from
/// here into a worker's slot while holding both locks, and a snapshot holds
/// this lock and every slot's at once, so no range is ever missing from a
/// saved checkpoint or in it twice.
///
/// Claims and the work-sharing between workers are a few hundred nanoseconds
/// under the lock; each worker walks its region to its units on its own.
struct WorkQueue {
    pending: Mutex<Pending>,
    tree: Arc<Tree>,
    /// The depth of the subtrees CPU workers search as units. Workers move it
    /// between `deepest` and a shallowest depth that allows for the thread
    /// count, to keep units a few milliseconds long.
    unit_depth: AtomicUsize,
    /// The depth units start at, `prune::unit_levels` above the leaves.
    base_depth: usize,
    deepest: usize,
    adapt: bool,
    /// CPU workers sharing the queue.
    workers: usize,
    /// Nanoseconds a claim holds the lock, smoothed.
    hold_nanos: AtomicU64,
    segment_size: Index,
    /// GPU workers running. While any is, CPU workers wait for work instead
    /// of finishing, in case a GPU fails and hands its units back.
    gpu_active: AtomicUsize,
    /// Set once no unclaimed region is left; a GPU still getting ready then gives up.
    drained: AtomicBool,
    /// Wakes a parked CPU worker when the GPU hands back an edge sliver.
    edge_wake: Condvar,
}

/// The live nodes at the shallowest depth with at least `target` of them (or
/// the leaves, for a tree that never has that many), as index ranges in order.
fn live_regions(tree: &Tree, target: usize) -> Vec<(Index, Index)> {
    #[cfg(test)]
    let target = match TEST_REGIONS.with(|forced| forced.get()) {
        0 => target,
        forced => forced,
    };
    let mut regions = Vec::new();
    for depth in tree.start..=tree.f {
        // Each level has at most `base` times the last, so this cap is never hit
        // before the target is reached.
        match tree.live_ranges(depth, target * tree.base) {
            Some(found) => {
                let done = found.len() >= target || found.is_empty();
                regions = found;
                if done {
                    break;
                }
            }
            None => break,
        }
    }
    regions
}

impl WorkQueue {
    fn new(shared: &JobShared, rows: &[Row], workers: usize) -> Self {
        let mut pending: Vec<(Index, Index)> = rows
            .iter()
            .filter(|(_, end, cursor)| cursor < end)
            .map(|&(_, end, cursor)| (cursor, end))
            .collect();
        pending.sort_unstable();
        let tree = &shared.tree;
        let segment_size = shared.segment_size;
        let mut tallies = vec![SegmentTally::default(); shared.segments.max(1)];
        // The pending rows cut into the live regions; the dead ground between
        // regions is ruled out already.
        let regions = live_regions(tree, (workers.max(1) * REGIONS_PER_WORKER).max(MIN_REGIONS));
        let mut queued = VecDeque::with_capacity(regions.len());
        let mut first = 0;
        for (start, end) in pending {
            while first < regions.len() && regions[first].1 <= start {
                first += 1;
            }
            let mut cursor = start;
            for &(a, b) in regions[first..].iter().take_while(|&&(a, _)| a < end) {
                let (a, b) = (a.max(start), b.min(end));
                add_covered(&mut tallies, segment_size, cursor, a);
                queued.push_back((a, b));
                cursor = b;
            }
            add_covered(&mut tallies, segment_size, cursor, end);
        }
        let depth = tree.f - prune::unit_levels(tree);
        let adapt = prune::units_adapt();
        Self {
            pending: Mutex::new(Pending { rows: queued, edges: VecDeque::new(), tallies }),
            tree: tree.clone(),
            unit_depth: AtomicUsize::new(depth),
            base_depth: depth,
            deepest: if adapt { tree.f } else { depth },
            adapt,
            workers: workers.max(1),
            hold_nanos: AtomicU64::new(0),
            segment_size,
            gpu_active: AtomicUsize::new(0),
            drained: AtomicBool::new(false),
            edge_wake: Condvar::new(),
        }
    }

    /// Time a claim held the lock, for `unit_secs`.
    fn record_hold(&self, held: Duration) {
        let nanos = held.as_nanos() as u64;
        let old = self.hold_nanos.load(Ordering::Relaxed);
        let new = if old == 0 { nanos } else { (old * 7 + nanos) / 8 };
        self.hold_nanos.store(new, Ordering::Relaxed);
    }

    /// The range of average unit times workers aim for: at least
    /// `UNIT_SECS_LOW`, and long enough that every worker's claims together
    /// keep the lock busy at most 1/`LOCK_SHARE` of the time.
    fn unit_secs(&self) -> (f64, f64) {
        let hold = self.hold_nanos.load(Ordering::Relaxed) as f64 * 1e-9;
        let low = UNIT_SECS_LOW.max(self.workers as f64 * hold * LOCK_SHARE);
        (low, low * UNIT_SECS_SPREAD)
    }

    /// The shallowest (biggest) unit depth allowed: `UNIT_GROWTH_LEVELS` above
    /// the starting depth, and a level more for each 4 times the lowest unit
    /// time has had to grow for the thread count.
    fn shallowest(&self) -> usize {
        if !self.adapt {
            return self.base_depth;
        }
        let (low, _) = self.unit_secs();
        let extra = (low / UNIT_SECS_LOW).log(self.tree.base as f64).ceil().max(0.0) as usize;
        self.base_depth.saturating_sub(UNIT_GROWTH_LEVELS + extra).max(self.tree.start)
    }

    /// Give `into` the next region, or failing that the far half of the
    /// biggest range left in `victims` (every CPU worker's slot, and the GPU's
    /// region slot). `false` if there is neither.
    fn refill(&self, victims: &[Slot], into: &Slot, edges: bool) -> bool {
        #[cfg(test)]
        let asked = Instant::now();
        let mut pending = lock(&self.pending);
        let held = Instant::now();
        #[cfg(test)]
        let timer = ClaimTimer::start(asked);
        let got = if let Some(region) = pending.rows.pop_front() {
            let mut state = lock(&into.state);
            state.range = region;
            state.busy = region.0;
            true
        } else if edges {
            if let Some(region) = pending.edges.pop_front() {
                let mut state = lock(&into.state);
                state.range = region;
                state.busy = region.0;
                true
            } else {
                let shared = Self::share(victims, into);
                if !shared {
                    self.drained.store(true, Ordering::Relaxed);
                }
                shared
            }
        } else {
            let shared = Self::share(victims, into);
            if !shared && pending.edges.is_empty() {
                self.drained.store(true, Ordering::Relaxed);
            }
            shared
        };
        #[cfg(test)]
        drop(timer);
        self.record_hold(held.elapsed());
        got
    }

    /// Park until the GPU hands back an edge, `resume` becomes true, or the job is done.
    fn wait_edge(&self, slot: &Slot, halted: &dyn Fn() -> bool, resume: &dyn Fn() -> bool) -> bool {
        let mut pending = lock(&self.pending);
        loop {
            if halted() {
                return false;
            }
            if resume() {
                return false;
            }
            if let Some(region) = pending.edges.pop_front() {
                let mut state = lock(&slot.state);
                state.range = region;
                state.busy = region.0;
                return true;
            }
            if self.gpu_active.load(Ordering::SeqCst) == 0 && self.drained.load(Ordering::Relaxed) {
                return false;
            }
            let (guard, _) = self
                .edge_wake
                .wait_timeout(pending, Duration::from_millis(50))
                .unwrap_or_else(|poison| poison.into_inner());
            pending = guard;
        }
    }

    /// Move the far half of the biggest unsearched range in `victims` into the
    /// empty slot `into`. Only called with the queue's lock held, so no
    /// snapshot sees the range in both slots or in neither.
    fn share(victims: &[Slot], into: &Slot) -> bool {
        let spare = |state: &SlotState| {
            let from = state.range.0.max(state.busy);
            (from, state.range.1)
        };
        let biggest = victims
            .iter()
            .enumerate()
            .filter(|(_, slot)| !std::ptr::eq(*slot, into))
            .map(|(i, slot)| {
                let (from, to) = spare(&lock(&slot.state));
                (to.saturating_sub(from), i)
            })
            .max();
        let Some((width, victim)) = biggest else {
            return false;
        };
        if width < 2 {
            return false;
        }
        let mut state = lock(&victims[victim].state);
        let (from, to) = spare(&state);
        if to <= from + 1 {
            return false;
        }
        let mid = from + (to - from) / 2;
        state.range.1 = mid;
        drop(state);
        let mut mine = lock(&into.state);
        mine.range = (mid, to);
        mine.busy = mid;
        #[cfg(test)]
        SHARES.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// The next live GPU unit at `depth`, cut from the front of `region` into
    /// the empty `unit` slot; `region` is refilled from the queue, or from
    /// the CPU workers' `victims`, as needed. `region` must come before
    /// `unit` in the job's slots, the order a snapshot locks them in. `None`
    /// once there is nothing left to take.
    ///
    /// The range may be a clipped edge of a unit: `prepare` then hands its
    /// partial frontier pieces to the CPU search threads and keeps only the
    /// whole subtrees for the GPU.
    fn carve_gpu(
        &self,
        victims: &[Slot],
        region: &Slot,
        unit: &Slot,
        depth: usize,
        halted: &dyn Fn() -> bool,
    ) -> Option<(Index, Index)> {
        loop {
            if halted() {
                return None;
            }
            let (lo, hi) = lock(&region.state).range;
            if lo >= hi {
                if !self.refill(victims, region, false) {
                    return None;
                }
                continue;
            }
            let mut walked = 0u64;
            let found = self.tree.first_unit(lo, hi, depth, &mut walked);
            region.nodes.fetch_add(walked, Ordering::Relaxed);
            let mut state = lock(&region.state);
            let mut target = lock(&unit.state);
            // A CPU worker may have taken the far end of the region meanwhile.
            let end = state.range.1;
            match found {
                Some((from, stop)) if from < end => {
                    let stop = stop.min(end);
                    add_covered(&mut state.tallies, self.segment_size, lo, from);
                    state.range.0 = stop;
                    state.busy = stop;
                    if state.range.0 >= state.range.1 {
                        state.range = (0, 0);
                        state.busy = 0;
                    }
                    target.range = (from, stop);
                    target.busy = stop;
                    return Some((from, stop));
                }
                _ => {
                    add_covered(&mut state.tallies, self.segment_size, lo, end);
                    state.range = (0, 0);
                    state.busy = 0;
                }
            }
        }
    }

    /// Give the GPU unit's edge slivers back to the CPU search threads, and
    /// shrink the unit slot to the whole subtrees only. Pending then the slot,
    /// matching `release` and snapshots.
    fn park_gpu_edges(&self, unit: &Slot, partials: &[(Index, Index)]) -> (Index, Index) {
        if partials.is_empty() {
            let state = lock(&unit.state);
            return state.range;
        }
        let mut pending = lock(&self.pending);
        let mut state = lock(&unit.state);
        let (mut lo, mut hi) = state.range;
        for &(a, b) in partials {
            if a >= b || b <= lo || a >= hi {
                continue;
            }
            let a = a.max(lo);
            let b = b.min(hi);
            pending.edges.push_back((a, b));
            self.drained.store(false, Ordering::Relaxed);
            self.edge_wake.notify_all();
            if a <= lo && b > lo {
                lo = b;
            }
            if b >= hi && a < hi {
                hi = a;
            }
        }
        if lo >= hi {
            state.range = (0, 0);
            state.busy = 0;
            (0, 0)
        } else {
            state.range = (lo, hi);
            state.busy = hi;
            (lo, hi)
        }
    }

    /// Give a claimed, unfinished range back so another worker searches it.
    fn release(&self, slot: &Slot) {
        let mut pending = lock(&self.pending);
        let mut state = lock(&slot.state);
        let (start, end) = state.range;
        if start < end {
            let at = pending.rows.partition_point(|&(s, _)| s < start);
            pending.rows.insert(at, (start, end));
            self.drained.store(false, Ordering::Relaxed);
        }
        state.range = (0, 0);
        state.busy = 0;
    }
}

#[cfg(test)]
thread_local! {
    /// Regions a test wants queues built on this thread to start with, 0 for the usual.
    static TEST_REGIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Times a worker took half of another's range.
#[cfg(test)]
static SHARES: AtomicU64 = AtomicU64::new(0);

/// Units each of the first GPUs searched.
#[cfg(test)]
static GPU_UNITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Nanoseconds workers spent waiting for the work queue's lock, and holding it.
#[cfg(test)]
static CLAIM_WAIT: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static CLAIM_HELD: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static CLAIMS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
struct ClaimTimer(Instant);

#[cfg(test)]
impl ClaimTimer {
    fn start(asked: Instant) -> Self {
        let now = Instant::now();
        CLAIM_WAIT.fetch_add((now - asked).as_nanos() as u64, Ordering::Relaxed);
        CLAIMS.fetch_add(1, Ordering::Relaxed);
        Self(now)
    }
}

#[cfg(test)]
impl Drop for ClaimTimer {
    fn drop(&mut self) {
        CLAIM_HELD.fetch_add(self.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// One of the GPUs chosen at startup: the card while it works, which card it
/// is and its shader width, and, after a failure, when to try opening it again.
struct GpuEntry {
    gpu: Option<Arc<crate::gpu::Gpu>>,
    key: crate::gpu::GpuKey,
    name: String,
    width: crate::gpu::IntWidth,
    retry: Option<GpuRetry>,
    /// Its level count when it failed, for the card once it is reopened.
    levels: Option<crate::gpu::Levels>,
    /// Helper count for this GPU (kept across reopen).
    helpers: usize,
}

/// When to try reopening a failed GPU, and how long the wait after that one will be.
struct GpuRetry {
    at: Instant,
    wait: Duration,
}

/// The GPUs chosen at startup, each with its own worker in every job. Set once by `main`.
static GPUS: Mutex<Vec<GpuEntry>> = Mutex::new(Vec::new());

pub type ChosenGpu = (Arc<crate::gpu::Gpu>, crate::gpu::IntWidth);

pub fn set_gpus(gpus: Vec<ChosenGpu>) {
    *lock(&GPUS) = gpus
        .into_iter()
        .map(|(gpu, width)| {
            let helpers = gpu.helpers();
            GpuEntry {
                key: gpu.key,
                name: gpu.name.clone(),
                gpu: Some(gpu),
                width,
                retry: None,
                levels: None,
                helpers,
            }
        })
        .collect();
}

/// Apply helper counts from each live `Gpu` onto the matching `GPUS` entry (after a sweep).
pub fn sync_gpu_helpers() {
    for entry in lock(&GPUS).iter_mut() {
        if let Some(gpu) = &entry.gpu {
            entry.helpers = gpu.helpers();
        }
    }
}

/// Dense workers to release because a GPU added helpers after a starved job.
/// Taken once, at the start of the next job.
static DENSE_GIVEBACK: AtomicUsize = AtomicUsize::new(0);

/// A GPU added `added` helpers. Remember that many dense workers to drop, and
/// copy the new count onto the GPU entry so the next job gives each helper a slot.
pub fn note_helper_increase(added: usize) {
    if added > 0 {
        DENSE_GIVEBACK.fetch_add(added, Ordering::Relaxed);
        sync_gpu_helpers();
    }
}

/// How many dense workers the last helper increase should free. Zero after it is read.
pub fn take_dense_giveback() -> usize {
    DENSE_GIVEBACK.swap(0, Ordering::Relaxed)
}

/// Set helpers on every chosen GPU (and remember them on the entry).
pub fn set_all_helpers(n: usize) {
    let n = crate::gpu::clamp_helpers(n);
    for entry in lock(&GPUS).iter_mut() {
        entry.helpers = n;
        if let Some(gpu) = &entry.gpu {
            gpu.set_helpers(n);
        }
    }
}

/// One GPU, or none.
#[cfg(test)]
pub fn set_gpu(gpu: Option<ChosenGpu>) {
    set_gpus(gpu.into_iter().collect());
}

/// GPUs chosen at startup, working or waiting to be reopened.
pub fn gpu_count() -> usize {
    lock(&GPUS).len()
}

fn current_gpu(index: usize) -> Option<ChosenGpu> {
    let gpus = lock(&GPUS);
    let entry = gpus.get(index)?;
    entry.gpu.clone().map(|gpu| (gpu, entry.width))
}

/// How messages name GPU `index`: "The GPU" when there is just one.
fn gpu_label(index: usize) -> String {
    let gpus = lock(&GPUS);
    match gpus.get(index) {
        Some(entry) if gpus.len() > 1 => format!("GPU {} ({})", index + 1, entry.name),
        _ => "The GPU".to_string(),
    }
}

/// First wait before reopening a failed GPU; each failed attempt doubles it,
/// up to `GPU_RETRY_MAX`. A driver reset or update is usually over in seconds.
fn gpu_retry_first() -> Duration {
    if cfg!(test) {
        Duration::from_millis(500)
    } else {
        Duration::from_secs(60)
    }
}
const GPU_RETRY_MAX: Duration = Duration::from_secs(30 * 60);

/// Switch GPU `index` off after a failure, and plan to reopen it. The other
/// GPUs carry on.
fn gpu_failed(index: usize) {
    let label = gpu_label(index);
    let wait = gpu_retry_first();
    if let Some(entry) = lock(&GPUS).get_mut(index) {
        if let Some(gpu) = entry.gpu.take() {
            entry.helpers = gpu.helpers();
            entry.levels = Some(gpu.level_state());
            // Drop cached VRAM now so a reopen is not fighting this card's
            // leftover bitmaps/nodes (an abandoned startup bench can keep an
            // Arc alive; freeing the cache still helps the driver reclaim).
            gpu.release_cached_buffers();
        }
        entry.retry = Some(GpuRetry { at: Instant::now() + wait, wait });
    }
    crate::note(format!("{label} will be tried again in {}.", crate::format_duration(wait.as_secs_f64())));
}

/// What the GPUs are doing, for the live stats: each one's name and shaders,
/// or how long until it is tried again. `None` without a GPU.
/// Threads working for the GPUs that are running: for each, the one that
/// streams its batches and the helpers that make its units ready.
pub fn gpu_threads() -> usize {
    lock(&GPUS)
        .iter()
        .filter(|entry| entry.gpu.is_some())
        .map(|entry| 1 + entry.helpers)
        .sum()
}

/// Levels each running GPU searches below each subtree, in startup order.
pub fn gpu_levels() -> Vec<usize> {
    lock(&GPUS).iter().filter_map(|entry| entry.gpu.as_ref().map(|gpu| gpu.levels())).collect()
}

pub fn gpu_status() -> Option<String> {
    let gpus = lock(&GPUS);
    let one = gpus.len() == 1;
    let status = |entry: &GpuEntry| match (&entry.gpu, &entry.retry) {
        (Some(_), _) if one => format!("{} ({} shaders)", entry.name, entry.width.name()),
        (Some(_), _) => format!("{} ({})", entry.name, entry.width.name()),
        (None, retry) => {
            let left = retry.as_ref().map_or(0.0, |retry| retry.at.saturating_duration_since(Instant::now()).as_secs_f64());
            let again = format!("trying again in {}", crate::format_duration(left));
            if one { format!("failed; {again}") } else { format!("{} failed, {again}", entry.name) }
        }
    };
    match gpus.len() {
        0 => None,
        1 => Some(status(&gpus[0])),
        count => Some(format!("{count} GPUs: {}", gpus.iter().map(status).collect::<Vec<_>>().join(", "))),
    }
}

/// GPU `index`, once it is usable. If it failed earlier in the run, try to
/// open the same card again whenever a retry is due. `None` if there is no
/// such GPU or `finished` turns true first.
fn wait_for_gpu(index: usize, finished: &dyn Fn() -> bool) -> Option<ChosenGpu> {
    loop {
        if finished() {
            return None;
        }
        if let Some(gpu) = current_gpu(index) {
            return Some(gpu);
        }
        let due = {
            let gpus = lock(&GPUS);
            let entry = gpus.get(index)?;
            let retry = entry.retry.as_ref()?;
            (retry.at <= Instant::now()).then_some((entry.key, entry.width, retry.wait))
        };
        let Some((key, width, wait)) = due else {
            thread::sleep(Duration::from_millis(100));
            continue;
        };
        let label = gpu_label(index);
        match crate::gpu::Gpu::open_key(&key) {
            Ok(gpu) => {
                let widths = gpu.widths();
                let width = if widths.contains(&width) { width } else { *widths.last().unwrap() };
                crate::note(format!("{label} is back ({} shaders).", width.name()));
                if let Some(entry) = lock(&GPUS).get_mut(index) {
                    if let Some(levels) = entry.levels {
                        gpu.set_level_state(levels);
                    }
                    gpu.set_helpers(entry.helpers);
                    entry.gpu = Some(Arc::new(gpu));
                    entry.width = width;
                    entry.retry = None;
                }
            }
            Err(error) => {
                let wait = (wait * 2).min(GPU_RETRY_MAX);
                crate::note(format!(
                    "{label} still can't be opened; next try in {} ({error}).",
                    crate::format_duration(wait.as_secs_f64())
                ));
                if let Some(entry) = lock(&GPUS).get_mut(index) {
                    entry.retry = Some(GpuRetry { at: Instant::now() + wait, wait });
                }
            }
        }
    }
}

/// Jobs that end sooner than this never use the GPU: the CPU finishes them
/// before the GPU could be ready, and most early jobs take milliseconds.
/// Jobs whose bitmaps must first be uploaded wait at least as long as that
/// upload is expected to take.
const GPU_JOIN_AFTER: Duration = Duration::from_millis(250);

/// The GPU's part of a job: wait until the job has run long enough to be
/// worth it, get the job onto the GPU while the CPU keeps searching, then take
/// units until none are left. If the job runs out of work first, the setup is
/// abandoned. If the GPU fails, its work goes back to the CPU, and it rejoins
/// the job once it can be opened again.
///
/// `place` says which GPU this is and where it works in the job.
fn join_with_gpu(
    shared: &JobShared,
    queue: &WorkQueue,
    place: GpuPlace<'_>,
    gate: Option<&Gate>,
    hits: &Mutex<Vec<Hit>>,
    halt: &AtomicBool,
    started: Instant,
) {
    let index = place.index;
    let tree = &shared.tree;
    let finished = || {
        halt.load(Ordering::Relaxed)
            || STOP.load(Ordering::Relaxed)
            || queue.drained.load(Ordering::Relaxed)
            || gate.is_some_and(|gate| gate.restart.load(Ordering::Relaxed))
    };
    while let Some((gpu, width)) = wait_for_gpu(index, &finished) {
        // Lengths past every shader variant this GPU could build stay on the
        // CPU; that is not a GPU failure.
        if !gpu.takes(tree, width) {
            return;
        }
        // A job that has already run as long as the GPU's setup would take is
        // likely to run at least that much longer, so the setup is worth
        // paying. When the bitmaps are already in VRAM, join immediately so
        // split parts at n >= 129 do not stall 250 ms between parts.
        let setup = gpu.setup_time(tree);
        let wait = if setup.is_zero() || gate.is_some() {
            Duration::ZERO
        } else {
            GPU_JOIN_AFTER.max(setup)
        };
        while started.elapsed() < wait {
            if finished() {
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
        if finished() {
            return;
        }
        let mut gpu_tree = match gpu.prepare_unless(tree, &finished) {
            Ok(gpu_tree) => gpu_tree,
            Err(_) if finished() => return,
            Err(error) => {
                crate::note(format!("{} can't take this job ({error}).", gpu_label(index)));
                gpu_failed(index);
                continue;
            }
        };
        // From here CPU workers wait rather than exit when the queue is empty,
        // so a unit the GPU hands back after a failure is still searched.
        queue.gpu_active.fetch_add(1, Ordering::SeqCst);
        if let Some(gate) = gate {
            gate.gpus_running.fetch_add(1, Ordering::Relaxed);
        }
        let failed = gpu_worker(shared, &mut gpu_tree, width, queue, place, gate, hits, halt);
        if let Some(gate) = gate {
            gate.gpus_running.fetch_sub(1, Ordering::Relaxed);
        }
        queue.gpu_active.fetch_sub(1, Ordering::SeqCst);
        if !failed {
            // A real job's balance tunes the level count for the next; the
            // startup benchmark sets it itself.
            if gate.is_none() && !halt.load(Ordering::Relaxed) && !STOP.load(Ordering::Relaxed) {
                if let Some((levels, why)) = gpu.finish_job(&gpu_tree.stats, tree.dl * 2) {
                    crate::note(format!("{}: {levels} levels per subtree from the next job, as {why}.", gpu_label(index)));
                }
            }
            return;
        }
        gpu_failed(index);
    }
}

/// Searches units with the GPU until there is no work, the search stops, or
/// the GPU fails; on failure it hands its units back to the CPU workers and
/// returns `true`.
///
/// `gpu::stream` keeps both of the GPU's lanes busy, with a helper thread
/// cutting the next unit and walking its frontier meanwhile. Each unit open
/// has its own slot in `units`, so a checkpoint saves every one as pending.
/// They are cut from the GPU's region slot, which is refilled from the queue
/// or from the other workers' slots. A benchmark's `gate` can hold the GPU
/// back from taking new units.
#[allow(clippy::too_many_arguments)]
fn gpu_worker(
    shared: &JobShared,
    gpu_tree: &mut crate::gpu::GpuTree,
    width: crate::gpu::IntWidth,
    queue: &WorkQueue,
    place: GpuPlace<'_>,
    gate: Option<&Gate>,
    hits: &Mutex<Vec<Hit>>,
    halt: &AtomicBool,
) -> bool {
    // The GPU is worth far more than one CPU thread, so the threads that feed
    // it run ahead of the CPU workers whenever they are ready.
    crate::cpu::raise_this_thread();
    let GpuPlace {
        index,
        victims,
        regions_start,
        regions_len,
        units,
    } = place;
    let tree = &shared.tree;
    let halted = || {
        halt.load(Ordering::Relaxed)
            || STOP.load(Ordering::Relaxed)
            || gate.is_some_and(|gate| gate.restart.load(Ordering::Relaxed))
    };
    let depth = gpu_tree.unit_depth();
    let d0 = gpu_tree.d0;
    let packer = gpu_tree.packer();
    // Each helper thread claims its own region slot from `regions_start..`, so
    // `first_unit`, `frontier`, and packing all run side by side without
    // serializing behind a single carving lock.
    let free_regions: Mutex<Vec<usize>> =
        Mutex::new((regions_start..regions_start + regions_len).rev().collect());
    let next = |tag: usize| {
        while gate.is_some_and(|gate| !gate.gpu_on[index].load(Ordering::Relaxed)) {
            if halted() {
                return None;
            }
            thread::sleep(Duration::from_millis(2));
        }
        if halted() {
            return None;
        }
        loop {
            if halted() {
                return None;
            }
            let r = lock(&free_regions).pop().unwrap_or(regions_start);
            let carved = queue.carve_gpu(victims, &victims[r], &units[tag], depth, &halted);
            lock(&free_regions).push(r);
            let (start, end) = carved?;
            let (mut unit, partials) =
                crate::gpu::prepare_stream_unit(tree, d0, &packer, tag, start, end, &halted)?;
            if !unit.has_gpu_work() {
                units[tag].nodes.fetch_add(unit.nodes, Ordering::Relaxed);
                let (lo, hi) = queue.park_gpu_edges(&units[tag], &partials);
                if lo < hi {
                    units[tag].finish_unit(lo, hi, &[], shared.segment_size);
                }
                continue;
            }
            if !partials.is_empty() {
                let (lo, hi) = queue.park_gpu_edges(&units[tag], &partials);
                unit.start = lo;
                unit.end = hi;
                unit.pieces[0] = (tag, lo, hi);
            }
            return Some(unit);
        }
    };
    let mut done = |unit: crate::gpu::StreamUnit| {
        // Batch nodes were already added as each one came back, so the startup
        // bench sees the GPU inside a short window. Close each merged piece on
        // its own slot so gaps between units are never double-counted.
        report_tree_hits(&shared.known_hits, tree, &unit.hits, hits);
        for &(ptag, pstart, pend) in &unit.pieces {
            if pstart >= pend {
                continue;
            }
            let lo_idx = unit.leaves.partition_point(|&leaf| leaf < pstart);
            let hi_idx = unit.leaves[lo_idx..].partition_point(|&leaf| leaf < pend) + lo_idx;
            units[ptag].finish_unit(pstart, pend, &unit.leaves[lo_idx..hi_idx], shared.segment_size);
        }
        #[cfg(test)]
        if let Some(count) = GPU_UNITS.get(index) {
            count.fetch_add(unit.pieces.len() as u64, Ordering::Relaxed);
        }
    };
    let on_nodes = |tag: usize, nodes: u64| {
        if let Some(slot) = units.get(tag) {
            slot.nodes.fetch_add(nodes, Ordering::Relaxed);
        }
    };
    match crate::gpu::stream(gpu_tree, width, units.len(), &next, &mut done, &on_nodes, &halted) {
        Ok(_) => false,
        Err(error) => {
            crate::note(format!("{} failed; its work went back to the other workers ({error}).", gpu_label(index)));
            for slot in victims[regions_start..regions_start + regions_len].iter().chain(units) {
                queue.release(slot);
            }
            true
        }
    }
}

/// Checkpoint rows and the proof accounting that matches them exactly. A chunk a
/// worker is still searching is saved as wholly pending; redoing it after a
/// crash costs a few milliseconds per thread at most.
fn snapshot_rows(queue: &WorkQueue, slots: &[Slot], count: Index, segments: usize) -> (Vec<Row>, Vec<SegmentTally>) {
    // Every lock at once, the queue's then the slots' in order: work moves
    // between two slots (a GPU unit cut from its region) holding just those
    // two, so reading the slots one at a time could see it in both.
    let pending = lock(&queue.pending);
    let states: Vec<MutexGuard<'_, SlotState>> = slots.iter().map(|slot| lock(&slot.state)).collect();
    let mut live: Vec<Row> = pending
        .rows
        .iter()
        .chain(pending.edges.iter())
        .filter(|(start, end)| start < end)
        .map(|&(start, end)| (start, end, start))
        .collect();
    let mut tallies = vec![SegmentTally::default(); segments.max(1)];
    for (total, add) in tallies.iter_mut().zip(&pending.tallies) {
        total.merge(add);
    }
    for state in &states {
        let (start, end) = state.range;
        if start < end {
            live.push((start, end, start));
        }
        for (total, add) in tallies.iter_mut().zip(&state.tallies) {
            total.merge(add);
        }
    }
    drop(states);
    drop(pending);
    (cover(count, live), tallies)
}

/// Rows covering `[0, count)`: the live rows, plus done rows for every gap.
fn cover(count: Index, mut live: Vec<Row>) -> Vec<Row> {
    live.sort_unstable_by_key(|row| row.0);
    let mut rows = Vec::with_capacity(live.len() * 2 + 1);
    let mut pos: Index = 0;
    for (start, end, cursor) in live {
        if start > pos {
            rows.push((pos, start, start));
        }
        rows.push((start, end, cursor));
        pos = pos.max(end);
    }
    if pos < count {
        rows.push((pos, count, count));
    }
    rows
}

/// Everything about a job that every worker shares.
struct JobShared {
    tree: Arc<Tree>,
    segment_size: Index,
    segments: usize,
    /// Hits reported in an earlier session of this job.
    known_hits: Vec<Index>,
}

impl JobShared {
    fn new(job: &Job) -> Self {
        let family = &FAMILIES[job.family_index];
        let mut tree = Tree::new_part(family, job.n, job.part);
        let mut layers = prune::default_cut_layers(&tree, cut_memory());
        // Many trees die out before the bitmaps' depth. With only a few nodes
        // left there, searching their subtrees without bitmaps is far cheaper
        // than the second or so it takes to build them.
        if let Some(most_free) = layers.iter().map(|&(_, u)| u).max() {
            let above_cuts = tree.f.saturating_sub(most_free + 1);
            if tree.survivors_at(above_cuts, FEW_SURVIVORS).is_some() {
                layers.clear();
            }
        }
        // Families 5 and 7, and 9 and F, share an alphabet and run back to
        // back at each length, so the second of each pair reuses the bitmaps.
        // The bitmaps only cover the last places, so every part of a split
        // length shares them too.
        if !layers.is_empty() {
            let key = (family.alphabet.to_vec(), job.n, layers.clone());
            let mut cache = lock(&CUT_CACHE);
            let reuse = !(cfg!(test) && std::env::var("PALSEARCH_NO_REUSE").is_ok());
            match cache.as_ref() {
                Some((cached, bits)) if *cached == key && reuse => tree.set_cuts(&layers, bits.clone()),
                _ => {
                    // Handing a few GB back to the OS takes a noticeable
                    // moment; the search need not wait for it.
                    if let Some(old) = cache.take() {
                        thread::spawn(move || drop(old));
                    }
                    let threads = thread::available_parallelism().map_or(1, |n| n.get());
                    tree.build_cuts_with(&layers, threads, &gpu_bloom_bits);
                    *cache = Some((key, tree.cut_bits(&layers)));
                }
            }
        }
        Self {
            tree: Arc::new(tree),
            segment_size: segment_size(job.count),
            segments: segment_count(job.count),
            known_hits: Vec::new(),
        }
    }
}

/// A Bloom filter layer built on the first working GPU, many times faster than
/// on the CPU; `None` (the CPU builds it) without one or if it fails. The
/// GPU's tables from the last job are let go first to make room.
fn gpu_bloom_bits(tree: &Tree, j: u32, u: usize, shape: prune::BloomShape) -> Option<Vec<u64>> {
    if cfg!(test) && std::env::var_os("PALSEARCH_CPU_TABLES").is_some() {
        return None;
    }
    let (gpu, _) = (0..gpu_count()).find_map(current_gpu)?;
    gpu.release_bitmaps();
    let (a, b) = tree.half_sums(j, u);
    match gpu.bloom_bits(&a, &b, 5u64.pow(j), shape) {
        Ok(bits) => Some(bits),
        Err(error) => {
            crate::note(format!("{}: could not build the tables ({error}); building them on the CPU.", gpu.name));
            None
        }
    }
}

/// Report the decimal palindromes a pruning search found, skipping any reported
/// in an earlier session.
pub(crate) fn report_tree_hits(known: &[Index], tree: &Tree, found: &[Index], hits: &Mutex<Vec<Hit>>) {
    for &index in found {
        if known.contains(&index) {
            continue;
        }
        let (hex, decimal) = tree.strings(index);
        lock(hits).push(Hit { index, hex, decimal });
    }
}

/// How far bigger than `prune::unit_levels` gives CPU units may grow, in levels,
/// before allowing for the thread count. Each level is 4 times the candidates;
/// the bound keeps one unusually dense unit from holding up the end of a job.
const UNIT_GROWTH_LEVELS: usize = 6;
/// The shortest average unit time workers aim for. Each unit costs a walk of
/// a few microseconds to find, so much shorter units would spend a noticeable
/// share of the time walking.
const UNIT_SECS_LOW: f64 = 0.001;
/// The longest aimed for is this many times the shortest.
const UNIT_SECS_SPREAD: f64 = 8.0;
/// Units are kept long enough that all the workers' claims together hold the
/// queue's lock at most 1/`LOCK_SHARE` of the time, however many there are.
const LOCK_SHARE: f64 = 20.0;
/// Search time a worker averages its units over before moving the depth.
const UNIT_WINDOW_SECS: f64 = 0.05;

/// One worker's timing of its recent units, all claimed at one depth.
struct UnitTuner {
    depth: usize,
    units: u32,
    secs: f64,
}

impl UnitTuner {
    fn new() -> Self {
        Self { depth: usize::MAX, units: 0, secs: 0.0 }
    }

    /// Count a unit claimed at `depth` that took `secs`, and once there is a
    /// window of them, move the queue's depth if they ran short or long.
    fn record(&mut self, queue: &WorkQueue, depth: usize, secs: f64) {
        if depth != self.depth {
            *self = Self { depth, units: 0, secs: 0.0 };
        }
        self.units += 1;
        self.secs += secs;
        if self.secs < UNIT_WINDOW_SECS {
            return;
        }
        let average = self.secs / self.units as f64;
        let (low, high) = queue.unit_secs();
        let to = if average < low && depth > queue.shallowest() {
            depth - 1
        } else if average > high && depth < queue.deepest {
            depth + 1
        } else {
            depth
        };
        if to != depth {
            // Another worker may have moved it already; then this window is stale.
            let _ = queue.unit_depth.compare_exchange(depth, to, Ordering::Relaxed, Ordering::Relaxed);
        }
        *self = Self { depth, units: 0, secs: 0.0 };
    }
}

/// One CPU worker: `slots[me]` is its own, and it may take work from any of
/// the others (the other CPU workers, and the GPUs' regions) once the queue
/// is empty. A benchmark's `gate` can hold it back between units; it then
/// hands its region back and waits.
#[allow(clippy::too_many_arguments)]
fn prune_worker(
    shared: &JobShared,
    tree: &Tree,
    queue: &WorkQueue,
    slots: &[Slot],
    me: usize,
    edge_only: bool,
    gate: Option<&Gate>,
    hits: &Mutex<Vec<Hit>>,
    halt: &AtomicBool,
) {
    let halted = || {
        halt.load(Ordering::Relaxed)
            || STOP.load(Ordering::Relaxed)
            || gate.is_some_and(|gate| gate.restart.load(Ordering::Relaxed))
    };
    let slot = &slots[me];
    let mut tuner = UnitTuner::new();
    let parked = |me: usize| {
        edge_only || gate.is_some_and(|gate| me >= gate.cpu_active.load(Ordering::Relaxed))
    };
    while !halted() {
        if parked(me) {
            queue.release(slot);
            let resume = || !parked(me);
            if queue.wait_edge(slot, &halted, &resume) {
                continue;
            }
            if resume() {
                continue;
            }
            break;
        }
        let depth = queue.unit_depth.load(Ordering::Relaxed);
        let Some((start, end)) = slot.next_unit(tree, depth, shared.segment_size) else {
            if queue.refill(slots, slot, true) {
                continue;
            }
            if queue.gpu_active.load(Ordering::SeqCst) > 0 {
                if halted() {
                    break;
                }
                thread::sleep(Duration::from_millis(20));
                continue;
            }
            break;
        };
        let began = Instant::now();
        let mut visit = Visit::new(&halted);
        let finished = tree.search_range(start, end, &mut visit);
        slot.nodes.fetch_add(visit.nodes, Ordering::Relaxed);
        report_tree_hits(&shared.known_hits, tree, &visit.hits, hits);
        if finished {
            slot.finish_unit(start, end, &visit.leaves, shared.segment_size);
            tuner.record(queue, depth, began.elapsed().as_secs_f64());
        }
    }
}

/// One CPU worker for each of the first `workers` slots of `slots`; the rest
/// of `slots` is other work they may take from.
#[allow(clippy::too_many_arguments)]
fn spawn_workers<'scope>(
    scope: &'scope thread::Scope<'scope, '_>,
    shared: &'scope JobShared,
    queue: &'scope WorkQueue,
    slots: &'scope [Slot],
    workers: usize,
    edge_only: bool,
    gate: Option<&'scope Gate>,
    hits: &'scope Mutex<Vec<Hit>>,
    halt: &'scope AtomicBool,
) -> Vec<thread::ScopedJoinHandle<'scope, ()>> {
    let tree = &*shared.tree;
    (0..workers)
        .map(|me| scope.spawn(move || prune_worker(shared, tree, queue, slots, me, edge_only, gate, hits, halt)))
        .collect()
}

#[cfg(test)]
pub fn split_ranges(start: Index, end: Index, threads: usize) -> Vec<Row> {
    if start >= end {
        return Vec::new();
    }
    let len = end - start;
    let workers = (threads.max(1) as Index).min(len) as usize;
    let chunk = len / workers as Index;
    let extra = len % workers as Index;
    let mut ranges = Vec::with_capacity(workers);
    let mut cursor = start;
    for worker in 0..workers {
        let add = chunk + Index::from((worker as Index) < extra);
        let next = cursor + add;
        ranges.push((cursor, next, cursor));
        cursor = next;
    }
    ranges
}

/// The v5 checkpoint text, ending in a SHA-256 of every byte above its last line.
pub fn checkpoint_text(checkpoint: &Checkpoint) -> String {
    let mut text = String::new();
    writeln!(text, "{CHECKPOINT_HEADER}").unwrap();
    writeln!(text, "threads {}", checkpoint.threads).unwrap();
    writeln!(text, "thread_note {}", one_line(&checkpoint.thread_note)).unwrap();
    writeln!(text, "bench_saved {}", usize::from(checkpoint.bench.saved)).unwrap();
    writeln!(text, "bench_sparse_threads {}", checkpoint.bench.sparse_threads).unwrap();
    writeln!(text, "bench_sparse_parallel {}", usize::from(checkpoint.bench.sparse_parallel)).unwrap();
    let levels = if checkpoint.bench.gpu_levels.is_empty() {
        "-".to_string()
    } else {
        checkpoint.bench.gpu_levels.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",")
    };
    let widths = if checkpoint.bench.gpu_width64.is_empty() {
        "-".to_string()
    } else {
        checkpoint
            .bench
            .gpu_width64
            .iter()
            .map(|wide| if *wide { "64" } else { "32" })
            .collect::<Vec<_>>()
            .join(",")
    };
    writeln!(text, "bench_gpu_levels {levels}").unwrap();
    writeln!(text, "bench_gpu_widths {widths}").unwrap();
    writeln!(text, "bench_helpers {}", checkpoint.bench.helpers).unwrap();
    writeln!(text, "job_index {}", checkpoint.job_index).unwrap();
    writeln!(text, "n {}", checkpoint.n).unwrap();
    writeln!(text, "family {}", checkpoint.family).unwrap();
    writeln!(text, "part {}", checkpoint.part).unwrap();
    writeln!(text, "count {}", checkpoint.count).unwrap();
    writeln!(text, "filter {}", one_line(&checkpoint.filter_desc)).unwrap();
    writeln!(text, "searched_secs {}", checkpoint.searched_secs).unwrap();
    writeln!(text, "hits {}", checkpoint.hits).unwrap();
    writeln!(text, "proof_head {}", checkpoint.proof_head).unwrap();
    writeln!(text, "proof_lines {}", checkpoint.proof_lines).unwrap();
    writeln!(text, "fingerprint {}", checkpoint.fingerprint).unwrap();
    writeln!(text, "job_secs {:.3}", checkpoint.job_secs).unwrap();
    // Every family, with the hex lengths it has cleared from 1 up.
    writeln!(text, "progress {}", checkpoint.schedule.families.len()).unwrap();
    for (family, progress) in checkpoint.schedule.families.iter().enumerate() {
        let recent: Vec<String> = progress.recent.iter().map(|(n, secs)| format!("{n}={secs:.4}")).collect();
        writeln!(
            text,
            "fam {} cleared {} next {} recent {} part {} part_secs {} sampled {} sample_secs {}",
            FAMILIES[family].name,
            progress.next - 1,
            progress.next,
            if recent.is_empty() { "-".to_string() } else { recent.join(",") },
            progress.part,
            progress.part_secs.map_or("-".to_string(), |secs| format!("{secs:.4}")),
            progress.sample_n,
            progress.sample_secs.map_or("-".to_string(), |secs| format!("{secs:.4}"))
        )
        .unwrap();
    }
    for (lane, state) in checkpoint.sparse.iter().enumerate() {
        let block = &state.block;
        writeln!(
            text,
            "sparse_block fam {} from {} lengths {} nodes {} leaves {} digest {:016x} secs {:.3}",
            FAMILIES[SPARSE_FAMILIES[lane]].name,
            block.from,
            block.lengths,
            block.nodes,
            block.leaves,
            block.digest,
            block.secs
        )
        .unwrap();
        for (n, index) in &state.reported {
            writeln!(text, "sparse_hit fam {} n {n} index {index}", FAMILIES[SPARSE_FAMILIES[lane]].name).unwrap();
        }
    }
    writeln!(text, "ranges {}", checkpoint.ranges.len()).unwrap();
    for (start, end, cursor) in &checkpoint.ranges {
        writeln!(text, "{start} {end} {cursor}").unwrap();
    }
    writeln!(text, "segments {}", checkpoint.segments.len()).unwrap();
    for segment in &checkpoint.segments {
        writeln!(text, "{} {} {:016x}", segment.covered, segment.ends, segment.digest).unwrap();
    }
    for index in &checkpoint.hit_at {
        writeln!(text, "hit_at {index}").unwrap();
    }
    let checksum = sha256::hex_digest(text.as_bytes());
    writeln!(text, "{CHECKSUM_KEY}{checksum}").unwrap();
    text
}

fn one_line(text: &str) -> String {
    text.replace(['\r', '\n'], " ")
}

/// Write a checkpoint so that a crash at any moment leaves a readable save:
/// see `write_durable`. The save it replaces becomes `checkpoint.prev.txt`.
pub fn save_checkpoint(path: &Path, checkpoint: &Checkpoint) -> io::Result<()> {
    write_durable(path, checkpoint_text(checkpoint).as_bytes(), Some(&prev_path(path)))
}

/// Write `bytes` to `path` without ever leaving it missing or half written.
///
/// The bytes go to `path.tmp`, are flushed to the disk and read back, and only
/// then replace `path` in one step. With `backup`, the replaced file is kept
/// under that name. On any failure the old file is left as it was.
pub fn write_durable(path: &Path, bytes: &[u8], backup: Option<&Path>) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = temp_path(path);
    {
        let mut file = fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    if fs::read(&tmp)? != bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the new save did not read back the same as it was written",
        ));
    }
    replace_file(path, &tmp, backup)
}

#[cfg(windows)]
fn replace_file(path: &Path, replacement: &Path, backup: Option<&Path>) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    const REPLACEFILE_IGNORE_MERGE_ERRORS: u32 = 0x2;
    const REPLACEFILE_IGNORE_ACL_ERRORS: u32 = 0x4;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    /// The replaced file was moved to the backup name, but the new file could not
    /// take its place.
    const ERROR_UNABLE_TO_MOVE_REPLACEMENT_2: i32 = 1177;
    extern "system" {
        fn ReplaceFileW(
            replaced: *const u16,
            replacement: *const u16,
            backup: *const u16,
            flags: u32,
            exclude: *mut std::ffi::c_void,
            reserved: *mut std::ffi::c_void,
        ) -> i32;
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
    fn wide(path: &Path) -> Vec<u16> {
        path.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
    }
    let move_over = || -> io::Result<()> {
        let (from, to) = (wide(replacement), wide(path));
        // Both are NUL-terminated UTF-16 paths that outlive the call.
        let ok = unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) };
        if ok != 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    };
    if !path.exists() {
        return move_over();
    }
    let (target, source) = (wide(path), wide(replacement));
    let backup_name = backup.map(wide);
    let backup_ptr = backup_name.as_ref().map_or(std::ptr::null(), |name| name.as_ptr());
    // Every pointer is a NUL-terminated UTF-16 path (or null for no backup) that
    // outlives the call; the two reserved arguments must be null.
    let ok = unsafe {
        ReplaceFileW(
            target.as_ptr(),
            source.as_ptr(),
            backup_ptr,
            REPLACEFILE_IGNORE_MERGE_ERRORS | REPLACEFILE_IGNORE_ACL_ERRORS,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if ok != 0 {
        return Ok(());
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(ERROR_UNABLE_TO_MOVE_REPLACEMENT_2) {
        return move_over();
    }
    Err(err)
}

#[cfg(not(windows))]
fn replace_file(path: &Path, replacement: &Path, backup: Option<&Path>) -> io::Result<()> {
    if let Some(backup) = backup {
        if path.exists() {
            fs::copy(path, backup)?;
        }
    }
    fs::rename(replacement, path)
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub fn load_checkpoint(path: &Path) -> io::Result<Checkpoint> {
    let bytes = fs::read(path)?;
    let text = String::from_utf8(bytes).map_err(|_| invalid("it is not text (damaged)"))?;
    parse_checkpoint(&text)
}

pub fn parse_checkpoint(text: &str) -> io::Result<Checkpoint> {
    let header = text.lines().next().unwrap_or("");
    match header {
        CHECKPOINT_HEADER => parse_body(verified_body(text)?),
        _ if header.starts_with("palsearch-checkpoint-") => {
            Err(invalid("it is from an older version of palsearch, whose saves this version doesn't read"))
        }
        _ => Err(invalid("unrecognised checkpoint header (damaged, or not a palsearch save)")),
    }
}

/// The text above the closing checksum line, once the checksum matches it.
fn verified_body(text: &str) -> io::Result<&str> {
    let Some(without_newline) = text.strip_suffix('\n') else {
        return Err(invalid("it is cut short (no checksum line at the end)"));
    };
    let last_start = without_newline.rfind('\n').map_or(0, |pos| pos + 1);
    let last = &without_newline[last_start..];
    let Some(stored) = last.strip_prefix(CHECKSUM_KEY) else {
        return Err(invalid("it is cut short (no checksum line at the end)"));
    };
    let body = &text[..last_start];
    if !sha256::is_hex_digest(stored) || sha256::hex_digest(body.as_bytes()) != stored {
        return Err(invalid("its checksum does not match (damaged or edited)"));
    }
    Ok(body)
}

fn parse_body(body: &str) -> io::Result<Checkpoint> {
    let mut lines = body.lines().skip(1);
    let mut schedule = None;
    let mut job_secs = 0.0f64;
    let mut sparse_blocks: Vec<Option<BlockTally>> = vec![None; SPARSE_FAMILIES.len()];
    let mut sparse_hits: Vec<Vec<(usize, u128)>> = vec![Vec::new(); SPARSE_FAMILIES.len()];
    let sparse_lane = |name: &str| SPARSE_FAMILIES.iter().position(|&family| FAMILIES[family].name == name);
    let mut threads = None;
    let mut thread_note = None;
    let mut bench = BenchChoice::default();
    let mut job_index = None;
    let mut n = None;
    let mut family = None;
    let mut part: Index = 0;
    let mut count = None;
    let mut filter_desc = None;
    let mut searched_secs = None;
    let mut hits = None;
    let mut proof_head = String::new();
    let mut proof_lines = 0u64;
    let mut fingerprint = String::new();
    let mut ranges = None;
    let mut segments = None;
    let mut hit_at = Vec::new();
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let (key, value) = line.split_once(' ').unwrap_or((line, ""));
        match key {
            "threads" => threads = Some(parse_usize(value)?),
            "thread_note" => thread_note = Some(value.to_string()),
            "bench_saved" => bench.saved = value != "0",
            "bench_sparse_threads" => bench.sparse_threads = parse_usize(value)?,
            "bench_sparse_parallel" => bench.sparse_parallel = value != "0",
            "bench_gpu_levels" => {
                bench.gpu_levels = if value == "-" || value.is_empty() {
                    Vec::new()
                } else {
                    value.split(',').map(parse_usize).collect::<io::Result<Vec<_>>>()?
                };
            }
            "bench_helpers" => bench.helpers = parse_usize(value)?,
            "bench_gpu_widths" => {
                bench.gpu_width64 = if value == "-" || value.is_empty() {
                    Vec::new()
                } else {
                    value
                        .split(',')
                        .map(|width| match width {
                            "64" => Ok(true),
                            "32" => Ok(false),
                            _ => Err(invalid(format!("bad shader width: {width}"))),
                        })
                        .collect::<io::Result<Vec<_>>>()?
                };
            }
            "job_index" => job_index = Some(parse_usize(value)?),
            "n" => n = Some(parse_usize(value)?),
            "family" => family = Some(value.to_string()),
            "part" => part = parse_index(value)?,
            "count" => count = Some(parse_index(value)?),
            "filter" => filter_desc = Some(value.to_string()),
            "searched_secs" => searched_secs = Some(parse_u64(value)?),
            "hits" => hits = Some(parse_u64(value)?),
            "proof_head" => proof_head = value.to_string(),
            "proof_lines" => proof_lines = parse_u64(value)?,
            "fingerprint" => fingerprint = value.to_string(),
            "hit_at" => hit_at.push(parse_index(value)?),
            "job_secs" => {
                job_secs = value
                    .parse::<f64>()
                    .ok()
                    .filter(|secs| secs.is_finite() && *secs >= 0.0)
                    .ok_or_else(|| invalid(format!("bad job_secs: {value}")))?;
            }
            "sparse_block" => {
                let bad = || invalid(format!("bad sparse_block line: {line}"));
                let parts: Vec<&str> = value.split_whitespace().collect();
                let [fam_key, name, from_key, from, lengths_key, lengths, nodes_key, nodes, leaves_key, leaves, digest_key, digest, secs_key, secs] =
                    parts.as_slice()
                else {
                    return Err(bad());
                };
                let keys = [*fam_key, *from_key, *lengths_key, *nodes_key, *leaves_key, *digest_key, *secs_key];
                if keys != ["fam", "from", "lengths", "nodes", "leaves", "digest", "secs"] {
                    return Err(bad());
                }
                let lane = sparse_lane(name).ok_or_else(bad)?;
                let secs: f64 = secs.parse().map_err(|_| bad())?;
                if !secs.is_finite() || secs < 0.0 || sparse_blocks[lane].is_some() {
                    return Err(bad());
                }
                sparse_blocks[lane] = Some(BlockTally {
                    from: parse_usize(from)?,
                    lengths: parse_u64(lengths)?,
                    nodes: parse_u64(nodes)?,
                    leaves: parse_u64(leaves)?,
                    digest: u64::from_str_radix(digest, 16).map_err(|_| bad())?,
                    secs,
                });
            }
            "sparse_hit" => {
                let bad = || invalid(format!("bad sparse_hit line: {line}"));
                let parts: Vec<&str> = value.split_whitespace().collect();
                let ["fam", name, "n", n, "index", index] = parts.as_slice() else {
                    return Err(bad());
                };
                let lane = sparse_lane(name).ok_or_else(bad)?;
                sparse_hits[lane].push((parse_usize(n)?, parse_index(index)?));
            }
            "progress" => {
                let rows = parse_usize(value)?;
                if rows != FAMILIES.len() {
                    return Err(invalid("its family progress doesn't list every family"));
                }
                let mut out = Schedule::new();
                let mut seen = vec![false; FAMILIES.len()];
                for _ in 0..rows {
                    let row = lines.next().ok_or_else(|| invalid("it has fewer family rows than it says"))?;
                    let (family, progress) = parse_progress_row(row)?;
                    if std::mem::replace(&mut seen[family], true) {
                        return Err(invalid(format!("family {} is listed twice", FAMILIES[family].name)));
                    }
                    out.families[family] = progress;
                }
                schedule = Some(out);
            }
            "ranges" => {
                let rows = parse_usize(value)?;
                let mut out = Vec::with_capacity(rows);
                for _ in 0..rows {
                    let row = lines.next().ok_or_else(|| invalid("it has fewer range rows than it says"))?;
                    let parts: Vec<&str> = row.split_whitespace().collect();
                    if parts.len() != 3 {
                        return Err(invalid(format!("bad range row: {row}")));
                    }
                    out.push((parse_index(parts[0])?, parse_index(parts[1])?, parse_index(parts[2])?));
                }
                ranges = Some(out);
            }
            "segments" => {
                let rows = parse_usize(value)?;
                let mut out = Vec::with_capacity(rows);
                for _ in 0..rows {
                    let row = lines.next().ok_or_else(|| invalid("it has fewer segment rows than it says"))?;
                    let parts: Vec<&str> = row.split_whitespace().collect();
                    if parts.len() != 3 {
                        return Err(invalid(format!("bad segment row: {row}")));
                    }
                    out.push(SegmentTally {
                        covered: parse_index(parts[0])?,
                        ends: parse_u64(parts[1])?,
                        digest: u64::from_str_radix(parts[2], 16)
                            .map_err(|_| invalid(format!("bad segment row: {row}")))?,
                    });
                }
                segments = Some(out);
            }
            // Later versions may add keys; the checksum already vouches for them.
            _ => {}
        }
    }
    Ok(Checkpoint {
        threads: threads.ok_or_else(|| missing("threads"))?,
        thread_note: thread_note.unwrap_or_default(),
        job_index: job_index.ok_or_else(|| missing("job_index"))?,
        n: n.ok_or_else(|| missing("n"))?,
        family: family.ok_or_else(|| missing("family"))?,
        part,
        count: count.ok_or_else(|| missing("count"))?,
        filter_desc: filter_desc.unwrap_or_default(),
        searched_secs: searched_secs.ok_or_else(|| missing("searched_secs"))?,
        hits: hits.ok_or_else(|| missing("hits"))?,
        ranges: ranges.ok_or_else(|| missing("ranges"))?,
        segments: segments.ok_or_else(|| missing("segments"))?,
        hit_at,
        proof_head,
        proof_lines,
        fingerprint,
        schedule: schedule.ok_or_else(|| missing("progress"))?,
        job_secs,
        sparse: sparse_blocks
            .into_iter()
            .zip(sparse_hits)
            .map(|(block, reported)| {
                Ok(SparseState {
                    cleared: 0,
                    block: block.ok_or_else(|| missing("sparse_block"))?,
                    reported,
                })
            })
            .collect::<io::Result<Vec<_>>>()?,
        bench,
    })
    .map(|mut checkpoint: Checkpoint| {
        for (lane, &family) in SPARSE_FAMILIES.iter().enumerate() {
            checkpoint.sparse[lane].cleared = checkpoint.schedule.families[family].next - 1;
        }
        checkpoint
    })
}

/// `fam <name> cleared <c> next <n> recent <n>=<secs>,...` (or `recent -`),
/// then `part <p> part_secs <secs>` (or `part_secs -`), and when this version
/// wrote it, `sampled <n> sample_secs <secs>`. Saves from before lengths were
/// split have no part fields and are at part 0. Saves from before sampled
/// parts were counted leave that count at 0.
fn parse_progress_row(row: &str) -> io::Result<(usize, FamilyProgress)> {
    let bad = || invalid(format!("bad family row: {row}"));
    let parts: Vec<&str> = row.split_whitespace().collect();
    let (head, tail) = parts.split_at(parts.len().min(8));
    let [fam_key, name, cleared_key, cleared, next_key, next, recent_key, recent] = head else {
        return Err(bad());
    };
    if *fam_key != "fam" || *cleared_key != "cleared" || *next_key != "next" || *recent_key != "recent" {
        return Err(bad());
    }
    let secs_of = |text: &str| match text {
        "-" => Ok(None),
        text => text
            .parse::<f64>()
            .ok()
            .filter(|s| s.is_finite() && *s >= 0.0)
            .map(Some)
            .ok_or_else(bad),
    };
    let (part, part_secs, sample_n, sample_secs) = match tail {
        [] => (0, None, 0, None),
        ["part", part, "part_secs", secs] => (parse_index(part)?, secs_of(secs)?, 0, None),
        ["part", part, "part_secs", secs, "sampled", n, "sample_secs", sample] => {
            (parse_index(part)?, secs_of(secs)?, parse_index(n)?, secs_of(sample)?)
        }
        _ => return Err(bad()),
    };
    let family = family_index(name).ok_or_else(bad)?;
    let cleared = parse_usize(cleared)?;
    let next = parse_usize(next)?;
    if next == 0 || cleared != next - 1 {
        return Err(bad());
    }
    let mut times = Vec::new();
    if *recent != "-" {
        for item in recent.split(',') {
            let (len, secs) = item.split_once('=').ok_or_else(bad)?;
            let secs: f64 = secs.parse().map_err(|_| bad())?;
            if !secs.is_finite() || secs < 0.0 {
                return Err(bad());
            }
            times.push((parse_usize(len)?, secs));
        }
    }
    if times.len() > 2 || times.iter().any(|&(len, _)| len >= next) {
        return Err(bad());
    }
    Ok((
        family,
        FamilyProgress {
            next,
            part,
            part_secs,
            sample_n,
            sample_secs,
            recent: times,
        },
    ))
}

/// Every check a save must pass before a search resumes from it.
pub fn validate_checkpoint(checkpoint: &Checkpoint) -> io::Result<()> {
    if checkpoint.schedule.families.len() != FAMILIES.len() {
        return Err(invalid("its family progress doesn't list every family"));
    }
    for (f, progress) in checkpoint.schedule.families.iter().enumerate() {
        if progress.next == 0 || progress.next > Schedule::max_len(f).saturating_add(1) {
            return Err(invalid(format!("family {}'s progress is out of range", FAMILIES[f].name)));
        }
        let parts = if FAMILIES[f].sparse || checkpoint.schedule.family_done(f) { 1 } else { job_parts(f, progress.next) };
        if progress.part >= parts {
            return Err(invalid(format!("family {}'s part is past the parts of its length", FAMILIES[f].name)));
        }
    }
    if checkpoint.sparse.len() != SPARSE_FAMILIES.len() {
        return Err(invalid("it doesn't list both of families 1 and 3"));
    }
    for (lane, state) in checkpoint.sparse.iter().enumerate() {
        let name = FAMILIES[SPARSE_FAMILIES[lane]].name;
        if state.cleared != checkpoint.schedule.cleared(SPARSE_FAMILIES[lane]) {
            return Err(invalid(format!("family {name}'s cleared length is listed two different ways")));
        }
        let block = &state.block;
        if block.from as u64 + block.lengths != state.cleared as u64 + 1 || block.lengths >= crate::sparse::BLOCK as u64 {
            return Err(invalid(format!("family {name}'s unfinished block doesn't match its progress")));
        }
        if state.reported.iter().any(|&(n, _)| n <= state.cleared) {
            return Err(invalid(format!("family {name} lists a reported hit it has already passed")));
        }
    }
    if checkpoint.family == NO_JOB {
        if (0..FAMILIES.len()).any(|f| !FAMILIES[f].sparse && !checkpoint.schedule.family_done(f)) {
            return Err(invalid("it has no current job, but families 5, 7, 9 and F aren't finished"));
        }
        if checkpoint.n != 0 || checkpoint.count != 0 || !checkpoint.ranges.is_empty() || !checkpoint.segments.is_empty() {
            return Err(invalid("it has no current job but lists work for one"));
        }
        return Ok(());
    }
    let family = family_index(&checkpoint.family).ok_or_else(|| invalid("its family isn't one of the six"))?;
    let n = checkpoint.n;
    if FAMILIES[family].sparse {
        return Err(invalid("its current job is in family 1 or 3, which are searched separately"));
    }
    let progress = &checkpoint.schedule.families[family];
    if progress.next != n || progress.part != checkpoint.part {
        return Err(invalid("its current job isn't the next part of its family"));
    }
    if n == 0 || n > Schedule::max_len(family) {
        return Err(invalid("its hex length is beyond what this version can search"));
    }
    let count = build_part(family, n, checkpoint.part).count;
    if checkpoint.count != count {
        return Err(invalid("its candidate count doesn't match its job"));
    }
    let mut rows = checkpoint.ranges.clone();
    rows.sort_unstable();
    let mut pos: Index = 0;
    for &(start, end, cursor) in &rows {
        if start != pos || start > end || cursor < start || cursor > end {
            return Err(invalid("its ranges overlap, leave a gap or are out of order"));
        }
        pos = end;
    }
    if pos != count {
        return Err(invalid("its ranges don't cover the whole job"));
    }
    if checkpoint.segments.len() != segment_count(count) {
        return Err(invalid("its proof segments don't match its job"));
    }
    for (i, segment) in checkpoint.segments.iter().enumerate() {
        let (start, end) = segment_bounds(count, i);
        if segment.covered > end - start {
            return Err(invalid("a proof segment covers more than its size"));
        }
    }
    if checkpoint.hit_at.iter().any(|index| *index >= count) {
        return Err(invalid("a saved hit is outside its job"));
    }
    Ok(())
}

pub fn progress_in(ranges: &[Row]) -> (Index, Index) {
    let mut done: Index = 0;
    let mut total: Index = 0;
    for (start, end, cursor) in ranges {
        total = total.saturating_add(end.saturating_sub(*start));
        done = done.saturating_add(cursor.saturating_sub(*start));
    }
    (done, total)
}

#[inline(always)]
fn allows(lo: u64, hi: u64, residue: u16) -> bool {
    if residue < 64 {
        ((lo >> residue) & 1) == 1
    } else {
        ((hi >> (residue - 64)) & 1) == 1
    }
}

fn possible_first_digits(min_len: u32, min_first: u8, max_len: u32, max_first: u8) -> Vec<(u32, u8)> {
    let mut pairs = Vec::new();
    if max_len < min_len {
        return pairs;
    }
    if max_len == min_len {
        let (lo, hi) = if min_first <= max_first {
            (min_first, max_first)
        } else {
            (max_first, min_first)
        };
        for first in lo..=hi {
            pairs.push((min_len, first));
        }
    } else if max_len == min_len + 1 {
        for first in min_first..=9 {
            pairs.push((min_len, first));
        }
        for first in 1..=max_first {
            pairs.push((max_len, first));
        }
    } else {
        for len in min_len..=max_len {
            for first in [1, 3, 5, 7, 9] {
                pairs.push((len, first));
            }
        }
    }
    pairs
}

fn accept_masks(bookend: u8, pairs: &[(u32, u8)], second: Option<u8>) -> (u64, u64) {
    let mut lo = 0u64;
    let mut hi = 0u64;
    for &(len, first) in pairs {
        if first % 2 == 0 {
            continue;
        }
        for residue in 0..MODULUS {
            if residue % 10 != u16::from(first) {
                continue;
            }
            if let Some(second) = second {
                // Decimal palindrome: second digit equals second-to-last ⇒ N mod 100.
                if residue % 100 != u16::from(first) + 10 * u16::from(second) {
                    continue;
                }
            }
            if len % 2 == 0 && residue % 11 != 0 {
                continue;
            }
            if residue % 2 != u16::from(bookend % 2) {
                continue;
            }
            if residue < 64 {
                lo |= 1u64 << residue;
            } else {
                hi |= 1u64 << (residue - 64);
            }
        }
    }
    (lo, hi)
}

fn mask_count(lo: u64, hi: u64) -> u32 {
    (0..MODULUS).filter(|&residue| allows(lo, hi, residue)).count() as u32
}

fn describe_skip_lead(pairs: &[(u32, u8)], second: Option<u8>) -> String {
    let mut digits: Vec<u8> = pairs.iter().map(|(_, first)| *first).collect();
    digits.sort_unstable();
    digits.dedup();
    if !digits.is_empty() && digits.iter().all(|digit| digit % 2 == 0) {
        let list = digits
            .iter()
            .map(|digit| digit.to_string())
            .collect::<Vec<_>>()
            .join(",");
        format!("even first digit {list}")
    } else if let Some(second) = second {
        format!("leading digits incompatible with second digit {second}")
    } else if pairs.is_empty() {
        "empty window".to_string()
    } else {
        "no residue is compatible with the odd bookend".to_string()
    }
}

fn describe_accept(lo: u64, hi: u64) -> String {
    let residues: Vec<u16> = (0..MODULUS).filter(|&residue| allows(lo, hi, residue)).collect();
    if residues.len() == 1 {
        format!("mod 110 == {}", residues[0])
    } else if residues.len() == 11 && residues.iter().all(|residue| residue % 10 == residues[0] % 10)
    {
        format!("last digit {}", residues[0] % 10)
    } else {
        format!("{} residues mod 110", residues.len())
    }
}

fn parse_usize(text: &str) -> io::Result<usize> {
    text.parse::<usize>()
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
}

fn parse_u64(text: &str) -> io::Result<u64> {
    text.parse::<u64>()
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
}

fn parse_index(text: &str) -> io::Result<Index> {
    text.parse::<Index>()
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
}

fn missing(field: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("checkpoint missing {field}"))
}

pub fn temp_path(path: &Path) -> PathBuf {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    PathBuf::from(tmp)
}

/// `checkpoint.txt` with a tag before the extension, such as `checkpoint.prev.txt`.
pub fn tagged_path(path: &Path, tag: &str) -> PathBuf {
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "checkpoint".to_string());
    let extension = path
        .extension()
        .map(|ext| format!(".{}", ext.to_string_lossy()))
        .unwrap_or_default();
    path.with_file_name(format!("{stem}{tag}{extension}"))
}

/// The save that the latest one replaced.
pub fn prev_path(path: &Path) -> PathBuf {
    tagged_path(path, ".prev")
}

/// A copy refreshed about once an hour.
pub fn hourly_path(path: &Path) -> PathBuf {
    tagged_path(path, ".hourly")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every decimal palindrome of a job, by checking each number's decimal.
    fn palindromes(job: &Job) -> Vec<Index> {
        let tree = Tree::new_part(&FAMILIES[job.family_index], job.n, job.part);
        (0..job.count)
            .filter(|&index| {
                let decimal = tree.strings(index).1;
                decimal.chars().eq(decimal.chars().rev())
            })
            .collect()
    }

    #[test]
    fn the_first_digit_filter_never_skips_a_job_with_a_palindrome() {
        let mut skipped = 0;
        for family in 0..FAMILIES.len() {
            for n in 1..=12 {
                let job = build_job(family, n);
                if job.skip {
                    skipped += 1;
                    assert!(palindromes(&job).is_empty(), "family {} n={n} was skipped", FAMILIES[family].name);
                }
            }
        }
        assert!(skipped > 0);
    }

    #[test]
    fn parts_after_follows_the_finished_parts_then_the_length_estimate() {
        // Family 5 at 129 hex digits has 4 parts.
        let family = 2;
        assert_eq!(job_parts(family, 129), 4);
        let mut schedule = Schedule::at(family, 129);
        // Nothing timed yet: no estimate.
        assert_eq!(schedule.parts_after(family), None);
        // Length 128 took 40 s, so 129 is expected to take 60 s: 15 s a part.
        schedule.families[family].recent = vec![(128, 40.0)];
        assert!((schedule.parts_after(family).unwrap() - 45.0).abs() < 1e-9);
        // Part 0 finished in 10 s; part 1 is running, with parts 2 and 3 to come.
        schedule.families[family].part = 1;
        schedule.families[family].part_secs = Some(10.0);
        assert!((schedule.parts_after(family).unwrap() - 20.0).abs() < 1e-9);
        // The last part has nothing after it.
        schedule.families[family].part = 3;
        assert_eq!(schedule.parts_after(family), Some(0.0));
    }

    #[test]
    fn parts_after_times_only_the_parts_a_search_will_run() {
        let family = 2;
        let n = 129;
        let parts = job_parts(family, n);
        let live: Vec<u128> = (0..parts).filter(|&part| !build_part(family, n, part).skip).collect();
        assert!(live.len() < parts as usize, "the length needs a skip for this check");
        let mut schedule = Schedule::at(family, n);
        // One searched part took 10 s. The forecast is that times the live parts still ahead.
        schedule.families[family].part = live[0];
        schedule.families[family].sample_n = 1;
        schedule.families[family].sample_secs = Some(10.0);
        let ahead = live.iter().filter(|&&part| part > live[0]).count() as f64;
        let expect = 10.0 * ahead;
        let got = schedule.parts_after(family).unwrap();
        assert!((got - expect).abs() < 1e-6, "{got} vs {expect}, live {live:?}");
    }

    fn sample_checkpoint() -> Checkpoint {
        Checkpoint {
            threads: 8,
            thread_note: "thr 8 (bench 8=1.00e8/s 16=9.00e7/s chose 8)".to_string(),
            job_index: 4,
            n: 12,
            family: "5".to_string(),
            part: 0,
            count: 1024,
            filter_desc: "last digit 3".to_string(),
            searched_secs: 1417,
            hits: 5,
            ranges: vec![(0, 512, 10), (512, 1024, 600)],
            segments: vec![SegmentTally {
                covered: 98,
                ends: 3,
                digest: 0xdead_beef_0123_4567,
            }],
            hit_at: vec![7, 600],
            proof_head: "ab".repeat(32),
            proof_lines: 12,
            fingerprint: FINGERPRINT.to_string(),
            schedule: {
                let mut schedule = Schedule::new();
                schedule.families[0].next = 30;
                schedule.families[0].recent = vec![(28, 0.0031), (29, 0.0029)];
                schedule.families[2].next = 12;
                schedule.families[2].recent = vec![(11, 0.75)];
                schedule
            },
            job_secs: 1.25,
            sparse: vec![
                SparseState {
                    cleared: 29,
                    block: BlockTally {
                        from: 1,
                        lengths: 29,
                        nodes: 140,
                        leaves: 3,
                        digest: 0x0123_4567_89ab_cdef,
                        secs: 0.5,
                    },
                    reported: vec![(31, 0)],
                },
                SparseState::fresh(),
            ],
            bench: BenchChoice::default(),
        }
    }

    #[test]
    fn lengths_past_128_hex_digits_are_split_into_parts() {
        assert_eq!(job_parts(2, 128), 1);
        assert_eq!(job_parts(2, 129), 4);
        assert_eq!(job_parts(5, 132), 16);
        assert!(Schedule::max_len(2) >= 250);
        let job = build_part(3, 129, 3);
        assert_eq!((job.part, job.parts, job.count), (3, 4, 1u128 << 126));

        // A split length's parts go in order, and its time is their sum.
        let mut schedule = Schedule::new();
        schedule.families[2].next = 129;
        for part in 0..4 {
            assert_eq!((schedule.families[2].next, schedule.families[2].part), (129, part));
            assert_eq!(schedule.finish(2, 129, part, Some(1.5)), part == 3);
        }
        assert_eq!((schedule.families[2].next, schedule.families[2].part), (130, 0));
        assert_eq!(schedule.families[2].recent.last(), Some(&(129, 6.0)));

        // Every part of family 7 at 131 hex digits is dead: one run covers them.
        let job = build_part(3, 131, 0);
        assert!(job.dead && job.skip);
        assert_eq!(dead_run_end(3, 131, 0), 16);
        let mut schedule = Schedule::new();
        schedule.families[3].next = 131;
        assert!(schedule.skip_parts(3, 131, 0, 16));
        assert_eq!((schedule.families[3].next, schedule.families[3].part), (132, 0));
        // Family 5 at 131 has live parts, so a run from a dead part stops at one.
        let dead = (0..16).find(|&part| build_part(2, 131, part).dead).unwrap();
        let end = dead_run_end(2, 131, dead);
        assert!(end > dead && (end == 16 || !build_part(2, 131, end).dead));
        assert!((dead..end).all(|part| build_part(2, 131, part).dead));

        // A save in the middle of a split length round-trips and validates.
        let job = build_part(2, 129, 2);
        let mut schedule = Schedule::new();
        schedule.families[2].next = 129;
        schedule.families[2].part = 2;
        schedule.families[2].part_secs = Some(3.25);
        let checkpoint = Checkpoint {
            n: 129,
            family: "5".to_string(),
            part: 2,
            count: job.count,
            filter_desc: job.filter_desc.clone(),
            ranges: vec![(0, job.count / 2, job.count / 4), (job.count / 2, job.count, job.count / 2)],
            segments: vec![SegmentTally::default(); segment_count(job.count)],
            hit_at: Vec::new(),
            sparse: sparse_matching(&schedule),
            schedule,
            ..sample_checkpoint()
        };
        let path = temp_file("ckpt-part");
        save_checkpoint(&path, &checkpoint).unwrap();
        let loaded = load_checkpoint(&path).unwrap();
        remove_save(&path);
        assert_eq!(loaded, checkpoint);
        validate_checkpoint(&loaded).unwrap();
        let mut wrong = loaded.clone();
        wrong.part = 1;
        assert!(validate_checkpoint(&wrong).is_err(), "the part must be the family's next part");
    }

    /// Families 1 and 3's state to go with `schedule`: one unfinished block
    /// holding every length they have cleared.
    fn sparse_matching(schedule: &Schedule) -> Vec<SparseState> {
        SPARSE_FAMILIES
            .iter()
            .map(|&family| {
                let cleared = schedule.cleared(family);
                SparseState {
                    cleared,
                    block: BlockTally {
                        lengths: cleared as u64,
                        ..BlockTally::starting(1)
                    },
                    reported: Vec::new(),
                }
            })
            .collect()
    }

    fn temp_file(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("palsearch-{name}-{}.txt", std::process::id()))
    }

    fn remove_save(path: &Path) {
        for file in [path.to_path_buf(), temp_path(path), prev_path(path), hourly_path(path)] {
            let _ = fs::remove_file(file);
        }
    }

    #[test]
    fn checkpoint_lists_every_family_and_how_far_it_is_cleared() {
        let text = checkpoint_text(&sample_checkpoint());
        assert!(text.contains("\nprogress 6\n"), "{text}");
        let tail = " part 0 part_secs - sampled 0 sample_secs -\n";
        assert!(text.contains(&format!("\nfam 1 cleared 29 next 30 recent 28=0.0031,29=0.0029{tail}")), "{text}");
        assert!(text.contains(&format!("\nfam 3 cleared 0 next 1 recent -{tail}")), "{text}");
        assert!(text.contains(&format!("\nfam 5 cleared 11 next 12 recent 11=0.7500{tail}")), "{text}");
        assert!(text.contains(&format!("\nfam F cleared 0 next 1 recent -{tail}")), "{text}");
        // Saves from before lengths were split have no part fields.
        let (_, progress) = parse_progress_row("fam 5 cleared 11 next 12 recent 11=0.7500").unwrap();
        assert_eq!((progress.part, progress.part_secs), (0, None));
        assert!(
            text.contains("\nsparse_block fam 1 from 1 lengths 29 nodes 140 leaves 3 digest 0123456789abcdef secs 0.500\n"),
            "{text}"
        );
        assert!(text.contains("\nbench_helpers 0\n"), "{text}");
        let mut with_helpers = sample_checkpoint();
        with_helpers.bench.helpers = 6;
        let loaded = parse_checkpoint(&checkpoint_text(&with_helpers)).unwrap();
        assert_eq!(loaded.bench.helpers, 6);
        // A save from before the helper sweep has no line; it loads as unset.
        let full = checkpoint_text(&sample_checkpoint());
        let body = full
            .lines()
            .filter(|line| !line.starts_with("bench_helpers") && !line.starts_with("sha256 "))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let old = format!("{body}sha256 {}\n", crate::sha256::hex_digest(body.as_bytes()));
        assert_eq!(parse_checkpoint(&old).unwrap().bench.helpers, 0);
        assert!(text.contains("\nsparse_hit fam 1 n 31 index 0\n"), "{text}");
        assert!(text.contains("\nsparse_block fam 3 from 1 lengths 0 nodes 0 leaves 0 digest 0000000000000000 secs 0.000\n"));
    }

    #[test]
    fn a_save_with_no_current_job_is_only_valid_once_the_four_families_are_done() {
        let mut checkpoint = sample_checkpoint();
        checkpoint.family = NO_JOB.to_string();
        checkpoint.n = 0;
        checkpoint.count = 0;
        checkpoint.ranges.clear();
        checkpoint.segments.clear();
        checkpoint.hit_at.clear();
        assert!(validate_checkpoint(&checkpoint).is_err());
        for family in 2..FAMILIES.len() {
            checkpoint.schedule.families[family].next = Schedule::max_len(family) + 1;
        }
        validate_checkpoint(&checkpoint).unwrap();
        let loaded = parse_checkpoint(&checkpoint_text(&checkpoint)).unwrap();
        assert_eq!(loaded, checkpoint);
    }

    #[test]
    fn older_saves_are_refused() {
        let v3 = checkpoint_text(&sample_checkpoint()).replacen(CHECKPOINT_HEADER, "palsearch-checkpoint-v3", 1);
        let err = parse_checkpoint(&v3).unwrap_err().to_string();
        assert!(err.contains("older version"), "{err}");
        let v2 = "palsearch-checkpoint-v2\nthreads 16\njob_index 3\nn 2\nfamily 7\ncount 1\nranges 1\n0 1 0\n";
        assert!(parse_checkpoint(v2).unwrap_err().to_string().contains("older version"));
    }

    #[test]
    fn a_save_without_family_progress_is_refused() {
        let text = checkpoint_text(&sample_checkpoint());
        let mut body: String = text
            .lines()
            .filter(|line| !(line.starts_with("progress ") || line.starts_with("fam ") || line.starts_with(CHECKSUM_KEY)))
            .map(|line| format!("{line}\n"))
            .collect();
        let checksum = sha256::hex_digest(body.as_bytes());
        body.push_str(&format!("{CHECKSUM_KEY}{checksum}\n"));
        let err = parse_checkpoint(&body).unwrap_err().to_string();
        assert!(err.contains("progress"), "{err}");
    }

    #[test]
    fn schedule_interleaves_the_four_families_and_leaves_1_and_3_alone() {
        // Each length costs 1.5x the one before.
        let cost = |n: usize| 0.001 * 1.5f64.powi(n as i32);
        let mut schedule = Schedule::new();
        while let Some((family, n, part)) = schedule.next_job() {
            assert!(!FAMILIES[family].sparse, "families 1 and 3 run on their own threads");
            assert_eq!((schedule.families[family].next, part), (n, 0));
            // Never start a longer length while another dense family is behind.
            let min_next = (2..6).map(|f| schedule.families[f].next).min().unwrap();
            assert_eq!(n, min_next, "family {} at {n} while a peer is still at {min_next}", FAMILIES[family].name);
            let secs = if build_job(family, n).skip { None } else { Some(cost(n)) };
            assert!(schedule.finish(family, n, part, secs));
            if (2..6).all(|family| schedule.families[family].next > 30) {
                break;
            }
        }
        assert_eq!((schedule.cleared(0), schedule.cleared(1)), (0, 0));
        // At most one length ahead: a free skip can clear a length before its
        // peers finish the same one, then the lagging families catch up first.
        let dense: Vec<usize> = (2..6).map(|family| schedule.families[family].next).collect();
        assert!(dense.iter().max().unwrap() - dense.iter().min().unwrap() <= 1, "{dense:?}");
    }

    #[test]
    fn schedule_catches_up_a_lagging_dense_family_before_anyone_goes_further() {
        let mut schedule = Schedule::new();
        // Family 5 (index 2) is ahead at 139; family 7 (index 3) still at 117.
        schedule.families[2].next = 139;
        schedule.families[3].next = 117;
        schedule.families[4].next = 130;
        schedule.families[5].next = 122;
        let (family, n, _) = schedule.next_job().unwrap();
        assert_eq!((family, n), (3, 117), "the furthest-behind family must run next");
    }

    #[test]
    fn checkpoint_roundtrip() {
        let checkpoint = sample_checkpoint();
        let path = temp_file("ckpt");
        save_checkpoint(&path, &checkpoint).unwrap();
        let loaded = load_checkpoint(&path).unwrap();
        remove_save(&path);
        assert_eq!(loaded, checkpoint);
    }

    #[test]
    fn every_save_keeps_the_one_before_and_leaves_no_temp_file() {
        let path = temp_file("rotate");
        remove_save(&path);
        let mut checkpoint = sample_checkpoint();
        for secs in [1u64, 2, 3] {
            checkpoint.searched_secs = secs;
            save_checkpoint(&path, &checkpoint).unwrap();
        }
        let current = load_checkpoint(&path).unwrap();
        let previous = load_checkpoint(&prev_path(&path)).unwrap();
        let tmp_left = temp_path(&path).exists();
        remove_save(&path);
        assert_eq!(current.searched_secs, 3);
        assert_eq!(previous.searched_secs, 2);
        assert!(!tmp_left);
    }

    #[test]
    fn damaged_or_cut_short_saves_are_rejected() {
        let text = checkpoint_text(&sample_checkpoint());
        assert!(parse_checkpoint(&text).is_ok());

        let flipped = text.replacen("searched_secs 1417", "searched_secs 1418", 1);
        let err = parse_checkpoint(&flipped).unwrap_err().to_string();
        assert!(err.contains("checksum does not match"), "{err}");

        let mut bytes = text.clone().into_bytes();
        bytes[40] ^= 0x01;
        assert!(parse_checkpoint(&String::from_utf8_lossy(&bytes)).is_err());

        let cut = &text[..text.len() / 2];
        assert!(parse_checkpoint(cut).unwrap_err().to_string().contains("cut short"));

        let no_checksum: String = text.lines().filter(|line| !line.starts_with("sha256 ")).map(|line| format!("{line}\n")).collect();
        assert!(parse_checkpoint(&no_checksum).is_err());

        let truncated_rows = text.replace("ranges 2\n", "ranges 3\n");
        assert!(parse_checkpoint(&truncated_rows).is_err());

        assert!(parse_checkpoint("").is_err());
        let path = temp_file("binary");
        fs::write(&path, [0xFFu8, 0xFE, 0x00, 0x41]).unwrap();
        let loaded = load_checkpoint(&path);
        let _ = fs::remove_file(&path);
        assert!(loaded.is_err());
    }

    #[test]
    fn validation_accepts_real_positions_and_rejects_bad_rows() {
        let (family, n) = (2, 40);
        let job = build_job(family, n);
        let mut checkpoint = sample_checkpoint();
        checkpoint.job_index = 300;
        checkpoint.schedule = Schedule::at(family, n);
        checkpoint.sparse = sparse_matching(&checkpoint.schedule);
        checkpoint.n = n;
        checkpoint.family = FAMILIES[family].name.to_string();
        checkpoint.count = job.count;
        checkpoint.ranges = vec![(0, job.count / 2, 5), (job.count / 2, job.count, job.count)];
        checkpoint.segments = vec![SegmentTally::default(); segment_count(job.count)];
        checkpoint.hit_at = vec![];
        assert!(validate_checkpoint(&checkpoint).is_ok());

        let mut gap = checkpoint.clone();
        gap.ranges = vec![(0, 10, 5), (11, job.count, 11)];
        assert!(validate_checkpoint(&gap).is_err());

        let mut short = checkpoint.clone();
        short.ranges = vec![(0, job.count - 1, 0)];
        assert!(validate_checkpoint(&short).is_err());

        let mut cursor = checkpoint.clone();
        cursor.ranges = vec![(0, job.count, job.count + 1)];
        assert!(validate_checkpoint(&cursor).is_err());

        let mut moved = checkpoint.clone();
        moved.schedule.families[family].next = n + 1;
        assert!(validate_checkpoint(&moved).is_err());

        let mut beyond = checkpoint.clone();
        beyond.schedule.families[3].next = Schedule::max_len(3) + 2;
        assert!(validate_checkpoint(&beyond).is_err());

        let mut sparse_disagrees = checkpoint.clone();
        sparse_disagrees.schedule.families[0].next = 5;
        assert!(validate_checkpoint(&sparse_disagrees).is_err());

        let mut sparse_block_off = checkpoint.clone();
        sparse_block_off.sparse[1].block.lengths += 1;
        assert!(validate_checkpoint(&sparse_block_off).is_err());

        let mut segments = checkpoint.clone();
        segments.segments.push(SegmentTally::default());
        assert!(validate_checkpoint(&segments).is_err());
    }

    /// Every `(family, hex length)` this version searches, shortest first.
    fn all_jobs() -> impl Iterator<Item = (usize, usize)> {
        (1..=MAX_HEX_DIGITS)
            .flat_map(|n| (0..FAMILIES.len()).filter(move |&family| n <= Schedule::max_len(family)).map(move |family| (family, n)))
    }

    #[test]
    fn segments_split_every_job_into_power_of_two_parts() {
        assert_eq!(segment_count(1), 1);
        assert_eq!(segment_size(1 << 20), 1 << 20);
        assert_eq!(segment_count(1 << 32), 1);
        assert_eq!(segment_count(1 << 33), 2);
        assert_eq!(segment_count(1 << 36), 16);
        assert_eq!(segment_count(1 << 62), 16);
        for (family, n) in all_jobs().step_by(23) {
            let job = build_job(family, n);
            let count = segment_count(job.count);
            assert_eq!(segment_bounds(job.count, count - 1).1, job.count);
            assert!(segment_size(job.count).is_power_of_two());
        }
    }

    #[test]
    fn fixed_range_checkpoint_is_rejected() {
        let text = "palsearch-checkpoint-v1\nfrom 2\ndense_to 40\nsparse_to 80\nthreads 16\n\
                    job_index 3\nn 2\nfamily 7\ncount 1\nfilter last digit 1\nranges 1\n0 1 0\n";
        let path = std::env::temp_dir().join(format!("palsearch-v1-{}.txt", std::process::id()));
        fs::write(&path, text).unwrap();
        let loaded = load_checkpoint(&path);
        let _ = fs::remove_file(&path);
        assert!(loaded.is_err());
    }

    #[test]
    fn families_end_at_the_size_limits() {
        for family in 0..FAMILIES.len() {
            if FAMILIES[family].sparse {
                assert_eq!(Schedule::max_len(family), usize::MAX, "family {}", FAMILIES[family].name);
                continue;
            }
            // Past 128 hex digits a length is split into parts, up to where
            // the part count itself stops fitting in 128 bits.
            let max = Schedule::max_len(family);
            assert_eq!(max, 254, "family {}", FAMILIES[family].name);
            assert_eq!(build_job(family, 128).parts, 1);
            assert_eq!(job_parts(family, max), 1u128 << 126);
            assert!(prune::part_count(4, max + 1).is_none());
        }
        for (family, n) in all_jobs().step_by(7) {
            assert!(build_job(family, n).count >= 1);
        }
    }

    fn hit_value(hit: &Hit) -> u64 {
        hit.decimal.parse().unwrap()
    }

    #[test]
    fn single_digit_hits_are_found_and_the_search_continues() {
        let mut found = Vec::new();
        for (family, n) in all_jobs().filter(|&(_, n)| n == 1) {
            let job = build_job(family, n);
            let ranges = split_ranges(0, job.count, 4);
            let outcome = execute_job(&job, &ranges, &[], 4, |tick| {
                found.extend(tick.hits.iter().map(hit_value));
            });
            assert!(!outcome.stopped);
            assert_eq!(progress_in(&outcome.ranges), (job.count, job.count));
        }
        found.sort_unstable();
        assert_eq!(found, vec![1, 3, 5, 7, 9]);
    }

    #[test]
    fn every_hit_in_a_job_is_reported_once() {
        for family in 0..FAMILIES.len() {
            for n in 1..=9 {
                let job = build_job(family, n);
                let mut reported = Vec::new();
                let ranges = split_ranges(0, job.count, 3);
                execute_job(&job, &ranges, &[], 3, |tick| {
                    reported.extend(tick.hits.iter().map(|hit| hit.index));
                });
                reported.sort_unstable();
                assert_eq!(reported, palindromes(&job), "family {} n={n}", FAMILIES[family].name);
            }
        }
    }

    fn rng(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 11
    }

    fn assert_covers(rows: &[Row], count: Index) {
        let mut sorted = rows.to_vec();
        sorted.sort_unstable();
        let mut pos = 0;
        for (start, end, cursor) in sorted {
            assert_eq!(start, pos, "rows leave a gap or overlap at {pos}");
            assert!(start <= cursor && cursor <= end);
            pos = end;
        }
        assert_eq!(pos, count);
    }

    fn run_for(job: &Job, rows: &[Row], threads: usize, millis: u64) -> JobOutcome {
        let shared = JobShared::new(job);
        let halt = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(millis));
                halt.store(true, Ordering::Relaxed);
            });
            run_job(job, &shared, rows, threads, &halt, |_| {})
        })
    }

    /// Not a check: the startup benchmark's rate at each thread count, with
    /// its own window and longer ones, twice each.
    /// `cargo test --release thread_rates -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn thread_rates() {
        let job = bench_job();
        for window in [1000u64, 4000] {
            for round in 0..2 {
                let rates: Vec<String> = [8usize, 10, 12, 14, 16, 20, 24]
                    .iter()
                    .map(|&threads| {
                        let rate =
                            measure_rate(&job, threads, Duration::from_millis(250), Duration::from_millis(window)).unwrap();
                        format!("{threads}={rate:.3e}")
                    })
                    .collect();
                println!("window {window} ms, round {round}: {}", rates.join(" "));
            }
        }
    }

    #[test]
    fn startup_benchmark_measures_a_positive_rate() {
        let job = bench_job();
        assert!(!job.skip);
        let rate = measure_rate(&job, 2, Duration::from_millis(50), Duration::from_millis(200));
        assert!(rate.is_some_and(|rate| rate > 0.0));
    }

    /// The pruning fingerprint by definition: every index that passes the leaf test.
    fn brute_prune_tallies(job: &Job) -> Vec<SegmentTally> {
        let tree = Tree::new_part(&FAMILIES[job.family_index], job.n, job.part);
        let mut tallies = vec![SegmentTally::default(); segment_count(job.count)];
        let size = segment_size(job.count);
        for index in 0..job.count {
            let segment = &mut tallies[(index / size) as usize];
            segment.covered += 1;
            if !job.skip && tree.is_leaf_survivor(index) {
                segment.ends += 1;
                segment.digest = segment.digest.wrapping_add(mix_index(index));
            }
        }
        tallies
    }

    #[test]
    fn prune_tallies_match_their_definition_for_every_thread_count() {
        for (family, n) in [(2usize, 20usize), (5, 21), (0, 37), (1, 40), (4, 13), (3, 9), (2, 1), (0, 2)] {
            let job = build_job(family, n);
            let expected = brute_prune_tallies(&job);
            for threads in [1usize, 4, 16] {
                let outcome = execute_job(&job, &[(0, job.count, 0)], &[], threads, |_| {});
                assert_eq!(outcome.tallies, expected, "family {} n={n} {threads} threads", FAMILIES[family].name);
                assert_eq!(progress_in(&outcome.ranges), (job.count, job.count));
            }
        }
    }

    /// Run `job` to the end in short bursts with random thread counts, checking
    /// after every stop that the saved rows and the tallies agree exactly.
    fn run_in_bursts(job: &Job, max_millis: u64) -> (Vec<SegmentTally>, usize) {
        let mut rows = vec![(0, job.count, 0)];
        let mut tallies = vec![SegmentTally::default(); segment_count(job.count)];
        let mut stops = 0;
        let mut state = 99u64;
        while progress_in(&rows).0 < job.count {
            assert!(stops < 5000, "no progress after {stops} bursts");
            let threads = 1 + (rng(&mut state) % 12) as usize;
            let millis = max_millis / 6 + rng(&mut state) % max_millis;
            let outcome = run_for(job, &rows, threads, millis);
            stops += usize::from(outcome.stopped);
            assert_covers(&outcome.ranges, job.count);
            tallies = merge_tallies(&tallies, &outcome.tallies);
            for (i, tally) in tallies.iter().enumerate() {
                let (start, end) = segment_bounds(job.count, i);
                let done_here: Index = outcome
                    .ranges
                    .iter()
                    .map(|&(s, _, c)| c.min(end).saturating_sub(s.max(start)))
                    .sum();
                assert_eq!(tally.covered, done_here, "segment {i} covered vs saved rows");
            }
            rows = outcome.ranges;
        }
        (tallies, stops)
    }

    /// Not a check: whole jobs of families 5, 7, 9 and F timed on 20 CPU threads.
    /// `cargo test --release bench_jobs -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_jobs() {
        for (family, n) in [(4usize, 55usize), (2, 60), (5, 64), (3, 72), (2, 80), (3, 86), (4, 92), (5, 98), (3, 104), (2, 110)] {
            let job = build_job(family, n);
            let label = format!("family {} n={n}", FAMILIES[family].name);
            if job.skip {
                println!("{label}: ruled out by the first-digit filter");
                continue;
            }
            let built = Instant::now();
            let shared = JobShared::new(&job);
            let build_secs = built.elapsed().as_secs_f64();
            let halt = AtomicBool::new(false);
            let started = Instant::now();
            let outcome = run_job(&job, &shared, &[(0, job.count, 0)], 20, &halt, |_| {});
            let secs = started.elapsed().as_secs_f64();
            println!(
                "{label}: {:.3e} candidates in {secs:.4}s (+{build_secs:.2}s building bitmaps), {} nodes",
                job.count as f64, outcome.nodes
            );
        }
    }

    /// Not a check: whole long jobs the way a real run does them, 30 CPU
    /// threads plus the GPU (64-bit shaders when the card has them).
    /// `PALSEARCH_BENCH` picks the jobs: `dense` (default), `sparse` or `all`.
    /// `cargo test --release bench_jobs_with_gpu -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_jobs_with_gpu() {
        let gpu = match crate::gpu::Gpu::open() {
            Ok(gpu) => Arc::new(gpu),
            Err(error) => {
                println!("no GPU ({error}); CPU only");
                set_gpu(None);
                return;
            }
        };
        let width = *gpu.widths().last().unwrap();
        println!("GPU: {} with {} shaders", gpu.name, width.name());
        let which = std::env::var("PALSEARCH_BENCH").unwrap_or_else(|_| "dense".into());
        let in_order: Vec<(usize, usize)> = [92usize, 98, 104].iter().flat_map(|&n| (2..6).map(move |f| (f, n))).collect();
        let dense: &[(usize, usize)] = match which.as_str() {
            "short" => &[(5, 76), (2, 80), (3, 86), (4, 92), (5, 98), (3, 104)],
            "order" => &in_order,
            "long" => &[(2, 114)],
            _ => &[(4, 92), (5, 98), (3, 104), (2, 110)],
        };
        let threads = std::env::var("PALSEARCH_THREADS").ok().and_then(|text| text.parse().ok()).unwrap_or(30);
        let sparse: &[(usize, usize)] = &[(0, 160), (1, 200), (0, 230), (1, 256)];
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        if which != "sparse" {
            jobs.extend_from_slice(dense);
        }
        if which == "sparse" || which == "all" {
            jobs.extend_from_slice(sparse);
        }
        for (family, n) in jobs {
            let job = build_job(family, n);
            let label = format!("family {} n={n}", FAMILIES[family].name);
            if job.skip {
                println!("{label}: ruled out by the first-digit filter");
                continue;
            }
            set_gpu(Some((gpu.clone(), width)));
            let built = Instant::now();
            let shared = JobShared::new(&job);
            let build_secs = built.elapsed().as_secs_f64();
            let layers = shared.tree.cuts.len();
            let halt = AtomicBool::new(false);
            let started = Instant::now();
            let rows = vec![(0, job.count, 0)];
            let outcome = run_job(&job, &shared, &rows, threads, &halt, |_| {});
            let secs = started.elapsed().as_secs_f64();
            let gpu_left = current_gpu(0).is_some();
            println!(
                "{label}: {secs:.3}s search + {build_secs:.2}s building {layers} bitmaps = {:.3}s, {} nodes{}",
                secs + build_secs,
                outcome.nodes,
                if gpu_left { "" } else { " (the GPU dropped out)" }
            );
        }
        set_gpu(None);
    }

    #[test]
    fn the_work_map_measures_progress_by_live_nodes() {
        let n = (40..60).find(|&n| !build_job(2, n).skip).unwrap();
        let tree = Tree::new(&FAMILIES[2], n);
        let map = WorkMap::new(&tree).unwrap_or_else(|| panic!("family 5 at {n} hex digits has no live nodes"));
        let ranges = &map.ranges;
        assert!(ranges.len() > 1000 && ranges.len() <= WORK_MAP_NODES, "{} nodes", ranges.len());
        assert!(ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0), "out of order or overlapping");
        let count = tree.count;
        assert_eq!(map.done(&[(0, count, 0)]), 0.0);
        assert_eq!(map.done(&[(0, count, count)]), 1.0);
        // Done up to the start of node k, then up to the middle of node k.
        let k = ranges.len() / 3;
        let (a, b) = ranges[k];
        let expect = k as f64 / ranges.len() as f64;
        assert!((map.done(&[(0, a, a), (a, count, a)]) - expect).abs() < 1e-12);
        let mid = a + (b - a) / 2;
        let expect = (k as f64 + 0.5) / ranges.len() as f64;
        assert!((map.done(&[(0, mid, mid), (mid, count, mid)]) - expect).abs() < 1e-9);
        // A dead gap finished or not makes no difference.
        let gap = (ranges[k].1, ranges[k + 1].0);
        if gap.0 < gap.1 {
            let rows = [(0, gap.0, gap.0), (gap.0, gap.1, gap.0), (gap.1, count, gap.1)];
            assert_eq!(map.done(&rows), map.done(&[(0, gap.0, gap.0), (gap.0, count, gap.0)]));
        }
    }

    /// Not a check: how busy the CPU threads really are on the benchmark job,
    /// and how much of the time the work queue's lock is held.
    /// `cargo test --release claim_contention -- --ignored --nocapture`
    #[cfg(windows)]
    #[test]
    #[ignore]
    fn claim_contention() {
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn GetProcessTimes(process: isize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        }
        let cpu_secs = || {
            let (mut a, mut b, mut kernel, mut user) = (0u64, 0u64, 0u64, 0u64);
            unsafe { GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut kernel, &mut user) };
            (kernel + user) as f64 * 1e-7
        };
        let job = bench_job();
        let _ = JobShared::new(&job);
        println!("family {} n={}", FAMILIES[job.family_index].name, job.n);
        println!("threads   nodes/s   CPUs busy   lock held   waiting per thread   claims/s   µs per claim");
        for threads in [4, 8, 12, 16] {
            for counter in [&CLAIM_WAIT, &CLAIM_HELD, &CLAIMS] {
                counter.store(0, Ordering::Relaxed);
            }
            let (cpu_before, started) = (cpu_secs(), Instant::now());
            let rate = measure_rate(&job, threads, Duration::from_millis(250), Duration::from_secs(3)).unwrap();
            let wall = started.elapsed().as_secs_f64();
            let busy = (cpu_secs() - cpu_before) / wall;
            let held = CLAIM_HELD.load(Ordering::Relaxed) as f64 * 1e-9;
            let wait = CLAIM_WAIT.load(Ordering::Relaxed) as f64 * 1e-9;
            let claims = CLAIMS.load(Ordering::Relaxed) as f64;
            println!(
                "{threads:>7}   {rate:.3e}   {busy:>9.2}   {:>8.1}%   {:>17.1}%   {:>8.0}   {:>12.1}",
                held / wall * 100.0,
                wait / (wall * threads as f64) * 100.0,
                claims / wall,
                held / claims.max(1.0) * 1e6
            );
        }
    }

    /// The combined benchmark's harness with no GPU, on a job short enough to
    /// finish and restart many times: held-back workers really stop, more
    /// workers search faster, and the count carries on across restarts.
    #[test]
    fn the_benchmark_harness_holds_workers_back_and_restarts_the_job() {
        let job = build_job(3, 86);
        let gpus_before = gpu_count();
        assert_eq!(gpus_before, 0, "this test runs without GPUs");
        let (one, eight, runs) = bench_together(&job, 8, |bench| {
            let window = Duration::from_millis(400);
            let one = bench.rate(1, &[], window).unwrap();
            let eight = bench.rate(8, &[], window).unwrap();
            (one, eight, bench.gate.runs.load(Ordering::Relaxed))
        });
        assert!(one > 0.0, "nothing searched");
        assert!(eight > one * 2.0, "8 workers ({eight:.3e}/s) should beat 1 ({one:.3e}/s) by far");
        assert!(runs > 1, "the job never restarted");
    }

    /// Not a check: the GPU alone on the benchmark job for 5 seconds per
    /// shader width, and how much of the time it had a batch in flight.
    /// `cargo test --release gpu_stream_stats -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gpu_stream_stats() {
        let gpu = Arc::new(crate::gpu::Gpu::open().unwrap());
        // `PALSEARCH_JOB=family,n[,part]` for another job than the benchmark's.
        let picked = std::env::var("PALSEARCH_JOB").ok().and_then(|text| {
            let mut parts = text.split(',');
            let family = parts.next()?.parse::<usize>().ok()?;
            let n = parts.next()?.parse::<usize>().ok()?;
            let part = parts.next().and_then(|p| p.parse::<u128>().ok());
            Some((family, n, part))
        });
        let job = picked.map_or_else(bench_job, |(family, n, part)| {
            part.map_or_else(|| build_job(family, n), |p| build_part(family, n, p))
        });
        println!("bench job: family {} n={}", FAMILIES[job.family_index].name, job.n);
        for width in gpu.widths() {
            let (rate, stats) = measure_gpu_stream(&job, &gpu, width, Duration::from_secs(5)).unwrap().unwrap();
            println!(
                "{}: {rate:.3e} nodes/s; a batch in flight {:.0}% of {:.2}s; {} batches over {} units, {:.0} subtrees a batch, {} overflows",
                width.name(),
                stats.busy_secs / stats.wall_secs.max(1e-9) * 100.0,
                stats.wall_secs,
                stats.batches,
                stats.units,
                stats.items as f64 / stats.batches.max(1) as f64,
                stats.overflows
            );
            println!(
                "    stream thread: submitting {:.2}s, waiting on the GPU {:.2}s, re-checking leaves {:.2}s, waiting for the next unit {:.2}s",
                stats.submit_secs, stats.wait_secs, stats.check_secs, stats.starved_secs
            );
            println!(
                "    {} nodes searched on the GPU in {:.2}s: {:.3e} a second",
                stats.gpu_nodes,
                stats.wall_secs,
                stats.gpu_nodes as f64 / stats.wall_secs.max(1e-9)
            );
        }
    }

    /// Not a check: the gap between two jobs at Bloom filter lengths, as the
    /// search sees it: building the next job's tables, then getting them onto
    /// the GPU. The first job only sets up the GPU as a running search has it.
    /// `cargo test --release job_switch_gap -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn job_switch_gap() {
        let gpu = Arc::new(crate::gpu::Gpu::open().unwrap());
        let width = *gpu.widths().last().unwrap();
        set_gpu(Some((gpu.clone(), width)));
        for (i, (family, n)) in [(2usize, 117usize), (4, 120), (3, 118), (5, 121)].into_iter().enumerate() {
            let job = build_job(family, n);
            let started = Instant::now();
            let shared = JobShared::new(&job);
            let tables = started.elapsed().as_secs_f64();
            let started = Instant::now();
            drop(gpu.prepare(&shared.tree).unwrap());
            let upload = started.elapsed().as_secs_f64();
            let label = format!("family {} n={n}", FAMILIES[family].name);
            if i == 0 {
                println!("{label}: setting up");
            } else {
                println!("{label}: tables {tables:.2}s + onto the GPU {upload:.2}s = gap {:.2}s", tables + upload);
            }
        }
        set_gpu(None);
    }

    /// Not a check: CPU node counts on fixed slices of a job (`PALSEARCH_JOB`,
    /// default the benchmark job) with its usual layers, then with the Bloom
    /// layers of each `;`-separated set in `PALSEARCH_BLOOMS`, each layer
    /// `j:u:MB:k`, on every `PALSEARCH_SAMPLE`th (default 16) of 1024
    /// pieces of the 1/`PALSEARCH_SLICE` of the job (default 64) starting
    /// halfway, like the GPU's slice tests. The leaves must not change.
    /// `cargo test --release bloom_trial -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bloom_trial() {
        use crate::prune::{bloom_probe, BloomShape};
        use std::collections::HashMap;
        let env_num = |name: &str, default: u128| std::env::var(name).ok().and_then(|text| text.parse().ok()).unwrap_or(default);
        let picked = std::env::var("PALSEARCH_JOB").ok().and_then(|text| {
            let (family, n) = text.split_once(',')?;
            Some((family.parse::<usize>().ok()?, n.parse::<usize>().ok()?))
        });
        let job = picked.map_or_else(bench_job, |(family, n)| build_job(family, n));
        let family = &FAMILIES[job.family_index];
        let threads = thread::available_parallelism().map_or(1, |n| n.get());
        let mut usual = Tree::new_part(family, job.n, job.part);
        let layers = prune::default_cut_layers(&usual, cut_memory());
        let built = Instant::now();
        usual.build_cuts(&layers, threads);
        println!("family {} n={} f={}: layers {layers:?} built in {:.1}s", family.name, job.n, usual.f, built.elapsed().as_secs_f64());
        for cut in &usual.cuts {
            let set: u64 = cut.bits.iter().map(|word| word.count_ones() as u64).sum();
            println!("  5^{} at depth {} ({} free): {:.2}% of residues reachable", cut.j, cut.depth, usual.f - cut.depth, set as f64 / cut.modulus as f64 * 100.0);
        }
        let count = usual.count;
        let piece = (count / env_num("PALSEARCH_SLICE", 64) / 1024).max(1);
        let sample = env_num("PALSEARCH_SAMPLE", 16).max(1);
        // Each sampled piece in 64 parts, so no few large ones hold up the end.
        let part = (piece / 64).max(1);
        let ranges: Vec<(u128, u128)> = (0..1024u128)
            .filter(|i| i % sample == 0)
            .flat_map(|i| (0..64u128).map(move |p| count / 2 + i * piece + p * part))
            .map(|start| (start, start + part))
            .collect();
        let mut filters: HashMap<String, Arc<Vec<u64>>> = HashMap::new();
        let run = |tree: &Tree| -> (u64, Vec<u128>, f64) {
            let next = AtomicUsize::new(0);
            let nodes = AtomicU64::new(0);
            let leaves = Mutex::new(Vec::new());
            let started = Instant::now();
            thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        let halted = || false;
                        while let Some(&(a, b)) = ranges.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let mut visit = Visit::new(&halted);
                            tree.search_range(a, b, &mut visit);
                            nodes.fetch_add(visit.nodes, Ordering::Relaxed);
                            lock(&leaves).extend(visit.leaves);
                        }
                    });
                }
            });
            let mut leaves = leaves.into_inner().unwrap();
            leaves.sort_unstable();
            (nodes.into_inner(), leaves, started.elapsed().as_secs_f64())
        };
        let (usual_nodes, usual_leaves, usual_secs) = run(&usual);
        println!("usual layers: {usual_nodes} nodes, {} leaves, {usual_secs:.1}s", usual_leaves.len());
        let bits = usual.cut_bits(&layers);
        drop(usual);
        let sets = std::env::var("PALSEARCH_BLOOMS").unwrap_or_default();
        for set in sets.split(';').filter(|set| !set.is_empty()) {
            let mut tree = Tree::new_part(family, job.n, job.part);
            tree.set_cuts(&layers, bits.clone());
            for spec in set.split(',') {
                let v: Vec<u32> = spec.split(':').map(|x| x.parse().unwrap()).collect();
                let (j, u) = (v[0], v[1] as usize);
                let shape = BloomShape::new(5u64.pow(j), (v[2] as u64) << 20, v[3]);
                let started = Instant::now();
                let filter = filters.entry(spec.to_string()).or_insert_with(|| Arc::new(tree.bloom_bits(j, u, shape, threads))).clone();
                let secs = started.elapsed().as_secs_f64();
                let set_bits: u64 = filter.iter().map(|word| word.count_ones() as u64).sum();
                let modulus = 5u64.pow(j);
                let mut state = 0x9e37_79b9_7f4a_7c15u64;
                let trials = 1u32 << 20;
                let pass = (0..trials)
                    .filter(|_| {
                        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        let mut z = state;
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                        let (word, mask) = bloom_probe((z ^ (z >> 31)) % modulus, shape);
                        ((filter[word >> 1] >> ((word & 1) * 32)) as u32) & mask == mask
                    })
                    .count();
                println!(
                    "  Bloom 5^{j} at {u} free places, {} MB, k = {}: built in {secs:.1}s, {:.1}% of bits set, {:.2}% of random residues pass",
                    (filter.len() * 8) >> 20,
                    shape.k,
                    set_bits as f64 / (filter.len() * 64) as f64 * 100.0,
                    pass as f64 / trials as f64 * 100.0
                );
                tree.set_bloom_cut(j, u, shape, filter);
            }
            let (nodes, leaves, secs) = run(&tree);
            assert!(leaves == usual_leaves, "the Bloom layers changed the leaves");
            println!(
                "{set}: {nodes} nodes ({:.1}% of usual), {secs:.1}s ({:.2}x as fast), same {} leaves",
                nodes as f64 / usual_nodes as f64 * 100.0,
                usual_secs / secs,
                leaves.len()
            );
        }
    }

    /// Not a check: the GPU alone on the benchmark job (or `PALSEARCH_JOB`)
    /// for 4 seconds, timed level by level on the GPU itself.
    /// `cargo test --release gpu_level_profile -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gpu_level_profile() {
        let gpu = Arc::new(crate::gpu::Gpu::open().unwrap());
        let picked = std::env::var("PALSEARCH_JOB").ok().and_then(|text| {
            let mut parts = text.split(',');
            let family = parts.next()?.parse::<usize>().ok()?;
            let n = parts.next()?.parse::<usize>().ok()?;
            let part = parts.next().and_then(|p| p.parse::<u128>().ok());
            Some((family, n, part))
        });
        let job = picked.map_or_else(bench_job, |(family, n, part)| {
            part.map_or_else(|| build_job(family, n), |p| build_part(family, n, p))
        });
        let width = *gpu.widths().last().unwrap();
        println!("family {} n={}, {} shaders", FAMILIES[job.family_index].name, job.n, width.name());
        let (rate, _, report) = gpu_alone(&job, &gpu, width, Duration::from_secs(4), true).unwrap().unwrap();
        println!("{rate:.3e} nodes/s while profiling");
        for line in report {
            println!("{line}");
        }
    }

    /// Not a check: where each residue layer of a job applies, against the
    /// GPU's levels. `PALSEARCH_JOB=family,n` (default: the benchmark job).
    /// `cargo test --release job_layers -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn job_layers() {
        let picked = std::env::var("PALSEARCH_JOB").ok().and_then(|text| {
            let mut parts = text.split(',');
            let family = parts.next()?.parse::<usize>().ok()?;
            let n = parts.next()?.parse::<usize>().ok()?;
            let part = parts.next().and_then(|p| p.parse::<u128>().ok());
            Some((family, n, part))
        });
        let job = picked.map_or_else(bench_job, |(family, n, part)| {
            part.map_or_else(|| build_job(family, n), |p| build_part(family, n, p))
        });
        let shared = JobShared::new(&job);
        let tree = &shared.tree;
        println!("family {} n={}: f = {}, the GPU searches depths {} to {}", FAMILIES[job.family_index].name, job.n, tree.f, tree.f.saturating_sub(24), tree.f);
        for cut in &tree.cuts {
            println!("  layer 5^{:<2} at depth {:>3}, {} MB", cut.j, cut.depth, cut.bits.len() * 8 >> 20);
        }
    }

    /// Not a check: how long each candidate benchmark length takes to build.
    /// `cargo test --release bench_build_times -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_build_times() {
        for n in 104..=110 {
            let Some(family) = (2..FAMILIES.len()).find(|&family| !build_job(family, n).skip) else {
                continue;
            };
            let job = build_job(family, n);
            let started = Instant::now();
            let shared = JobShared::new(&job);
            println!(
                "family {} n={n}: {} bitmaps in {:.2}s",
                FAMILIES[family].name,
                shared.tree.cuts.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }

    /// Not a check: the startup GPU speed test, by itself.
    /// `cargo test --release startup_gpu_rate -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn startup_gpu_rate() {
        let gpu = Arc::new(crate::gpu::Gpu::open().unwrap());
        let job = bench_job();
        println!("bench job: family {} n={}", FAMILIES[job.family_index].name, job.n);
        for width in gpu.widths() {
            let started = Instant::now();
            let rate = measure_gpu_rate(&job, &gpu, width, Duration::from_millis(1500));
            println!("{}: {rate:?} in {:.2}s", width.name(), started.elapsed().as_secs_f64());
        }
    }

    #[test]
    fn prune_tallies_survive_any_number_of_stops_and_resumes() {
        // Family 7 at 86 hex digits: about 15 million tree nodes.
        let job = build_job(3, 86);
        let whole = execute_job(&job, &[(0, job.count, 0)], &[], 16, |_| {});
        assert!(!whole.stopped);
        assert!(whole.nodes > 1_000_000, "{} nodes", whole.nodes);
        // Units of 12 levels and bursts of a few milliseconds, so most bursts end mid-job.
        prune::TEST_UNIT_LEVELS.store(12, Ordering::Relaxed);
        let (tallies, stops) = run_in_bursts(&job, 12);
        prune::TEST_UNIT_LEVELS.store(0, Ordering::Relaxed);
        assert!(stops >= 2, "the job finished before it could be interrupted");
        assert_eq!(tallies, whole.tallies);
    }

    /// A job that starts as one region can only spread over the threads by
    /// workers taking half of each other's ranges. It must prove exactly what
    /// the usual queue proves, whole and across stops and resumes.
    #[test]
    fn workers_sharing_one_region_prove_the_same() {
        let job = build_job(3, 86);
        let whole = execute_job(&job, &[(0, job.count, 0)], &[], 16, |_| {});
        assert!(!whole.stopped);
        TEST_REGIONS.with(|forced| forced.set(1));
        let shares = SHARES.load(Ordering::Relaxed);
        let shared = execute_job(&job, &[(0, job.count, 0)], &[], 12, |_| {});
        assert!(SHARES.load(Ordering::Relaxed) > shares + 11, "the threads did not share the region");
        assert!(!shared.stopped);
        assert_eq!(shared.tallies, whole.tallies);
        let (tallies, stops) = run_in_bursts(&job, 12);
        TEST_REGIONS.with(|forced| forced.set(0));
        assert!(stops >= 2, "the job finished before it could be interrupted");
        assert_eq!(tallies, whole.tallies);
    }

    /// Jobs the GPU joins part-way through, including ones stopped while it has
    /// two units in flight, prove exactly what the CPU proves alone. It sets
    /// the GPU for every job in the process, so it runs by itself:
    /// `cargo test --release gpu_joins_jobs -- --ignored --test-threads=1`
    #[test]
    #[ignore]
    fn gpu_joins_jobs_and_proves_the_same() {
        let gpu = match crate::gpu::Gpu::open() {
            Ok(gpu) => Arc::new(gpu),
            Err(error) => {
                eprintln!("no GPU for this test: {error}");
                return;
            }
        };
        let width = *gpu.widths().last().unwrap();
        // Family 5 at 98 hex digits: several seconds on four threads.
        let job = build_job(2, 98);
        let all = vec![(0, job.count, 0)];
        set_gpu(None);
        let cpu = execute_job(&job, &all, &[], 4, |_| {});
        set_gpu(Some((gpu, width)));
        let whole = execute_job(&job, &all, &[], 4, |_| {});
        assert!(current_gpu(0).is_some(), "the GPU dropped out");
        assert_eq!(whole.tallies, cpu.tallies);

        let shared = JobShared::new(&job);
        let mut rows = all;
        let mut tallies = vec![SegmentTally::default(); segment_count(job.count)];
        let mut stops = 0;
        while progress_in(&rows).0 < job.count {
            assert!(stops < 500, "no progress after {stops} bursts");
            let halt = AtomicBool::new(false);
            let outcome = thread::scope(|scope| {
                scope.spawn(|| {
                    thread::sleep(Duration::from_millis(200));
                    halt.store(true, Ordering::Relaxed);
                });
                run_job(&job, &shared, &rows, 4, &halt, |_| {})
            });
            stops += usize::from(outcome.stopped);
            assert_covers(&outcome.ranges, job.count);
            tallies = merge_tallies(&tallies, &outcome.tallies);
            rows = outcome.ranges;
        }
        set_gpu(None);
        assert!(stops >= 2, "the job finished before it could be interrupted");
        assert_eq!(tallies, cpu.tallies);
    }

    /// Not a check: ten seconds of each live part of length 129, through the
    /// whole search, to see split lengths run and save consistently.
    /// `cargo test --release a_split_length_runs -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn a_split_length_runs() {
        for family in 2..6 {
            for part in 0..job_parts(family, 129) {
                let job = build_part(family, 129, part);
                if job.skip {
                    println!("family {} n=129 part {part}: {}", FAMILIES[family].name, job.filter_desc);
                    continue;
                }
                let built = Instant::now();
                let shared = JobShared::new(&job);
                let build_secs = built.elapsed().as_secs_f64();
                let halt = AtomicBool::new(false);
                let rows = vec![(0, job.count, 0)];
                let outcome = thread::scope(|scope| {
                    scope.spawn(|| {
                        thread::sleep(Duration::from_secs(10));
                        halt.store(true, Ordering::Relaxed);
                    });
                    run_job(&job, &shared, &rows, 16, &halt, |_| {})
                });
                assert_covers(&outcome.ranges, job.count);
                let covered: Index = outcome.tallies.iter().map(|tally| tally.covered).sum();
                assert_eq!(covered, progress_in(&outcome.ranges).0);
                println!(
                    "family {} n=129 part {part}: {} bitmaps in {build_secs:.2}s, {} nodes in 10s, {:.3e} of {:.3e} covered, stopped {}",
                    FAMILIES[family].name,
                    shared.tree.cuts.len(),
                    outcome.nodes,
                    covered as f64,
                    job.count as f64,
                    outcome.stopped
                );
                return;
            }
        }
    }

    /// A GPU lost in the middle of a job hands its work back, is opened again
    /// after the retry wait, rejoins the same job, and the job still proves
    /// exactly what the CPU proves alone. Sets the GPU for the whole process:
    /// `cargo test --release a_lost_gpu -- --ignored --test-threads=1`
    #[test]
    #[ignore]
    fn a_lost_gpu_comes_back_and_the_job_proves_the_same() {
        let gpu = match crate::gpu::Gpu::open() {
            Ok(gpu) => Arc::new(gpu),
            Err(error) => {
                eprintln!("no GPU for this test: {error}");
                return;
            }
        };
        let width = *gpu.widths().last().unwrap();
        let job = build_job(2, 98);
        let all = vec![(0, job.count, 0)];
        set_gpu(None);
        let cpu = execute_job(&job, &all, &[], 4, |_| {});
        set_gpu(Some((gpu.clone(), width)));
        let lost = gpu.clone();
        let outcome = thread::scope(|scope| {
            scope.spawn(move || {
                thread::sleep(Duration::from_millis(1500));
                lost.lose();
            });
            execute_job(&job, &all, &[], 4, |_| {})
        });
        let back = current_gpu(0);
        set_gpu(None);
        assert_eq!(outcome.tallies, cpu.tallies);
        let (back, _) = back.expect("the GPU was not reopened");
        assert!(!Arc::ptr_eq(&back, &gpu), "the lost device is still in use");
    }

    /// The card's memory budget drops mid-job: the node buffers shrink between
    /// batches, and the job still proves exactly what the CPU proves alone.
    /// Sets the GPU for the whole process:
    /// `cargo test --release a_budget_drop -- --ignored --test-threads=1`
    #[test]
    #[ignore]
    fn a_budget_drop_mid_job_shrinks_the_buffers_and_proves_the_same() {
        let gpu = match crate::gpu::Gpu::open() {
            Ok(gpu) => Arc::new(gpu),
            Err(error) => {
                eprintln!("no GPU for this test: {error}");
                return;
            }
        };
        let width = *gpu.widths().last().unwrap();
        let job = build_job(2, 98);
        let all = vec![(0, job.count, 0)];
        set_gpu(None);
        let cpu = execute_job(&job, &all, &[], 4, |_| {});
        gpu.test_memory.budget.store(16 << 30, Ordering::Relaxed);
        set_gpu(Some((gpu.clone(), width)));
        let outcome = thread::scope(|scope| {
            let gpu = gpu.clone();
            scope.spawn(move || {
                thread::sleep(Duration::from_millis(1500));
                // Too little for anything but the smallest node buffers.
                gpu.test_memory.budget.store(1 << 30, Ordering::Relaxed);
                gpu.test_memory.budget_changed.store(true, Ordering::Relaxed);
            });
            execute_job(&job, &all, &[], 4, |_| {})
        });
        let still_on = current_gpu(0).is_some();
        set_gpu(None);
        assert_eq!(outcome.tallies, cpu.tallies);
        assert!(still_on, "the GPU dropped out");
        assert_eq!(gpu.held_node_bytes(), Some(512 << 20), "the node buffers did not shrink");
    }

    /// This PC's card opened twice, as two independent devices, stands in for
    /// a machine with two GPUs. `None` without a GPU.
    fn two_gpus() -> Option<Vec<ChosenGpu>> {
        let open = || crate::gpu::Gpu::open().map(Arc::new);
        let (first, second) = match (open(), open()) {
            (Ok(first), Ok(second)) => (first, second),
            (Err(error), _) | (_, Err(error)) => {
                eprintln!("no GPU for this test: {error}");
                return None;
            }
        };
        let width = *first.widths().last().unwrap();
        Some(vec![(first, width), (second, width)])
    }

    /// Two GPUs and the CPU share jobs, including ones stopped while both GPUs
    /// have units in flight, and prove exactly what the CPU proves alone. Both
    /// GPUs must do part of the work. Sets the GPUs for the whole process:
    /// `cargo test --release two_gpus_share -- --ignored --test-threads=1`
    #[test]
    #[ignore]
    fn two_gpus_share_jobs_and_prove_the_same() {
        let Some(gpus) = two_gpus() else {
            return;
        };
        let job = build_job(2, 98);
        let all = vec![(0, job.count, 0)];
        set_gpus(Vec::new());
        let cpu = execute_job(&job, &all, &[], 4, |_| {});
        set_gpus(gpus);
        let before: Vec<u64> = GPU_UNITS.iter().map(|count| count.load(Ordering::Relaxed)).collect();
        let whole = execute_job(&job, &all, &[], 4, |_| {});
        let units: Vec<u64> = GPU_UNITS.iter().zip(&before).map(|(count, b)| count.load(Ordering::Relaxed) - b).collect();
        assert!(current_gpu(0).is_some() && current_gpu(1).is_some(), "a GPU dropped out");
        assert!(units[0] > 0 && units[1] > 0, "both GPUs should search units: {units:?}");
        assert_eq!(whole.tallies, cpu.tallies);
        println!("units searched by GPU 1 and GPU 2: {} and {}", units[0], units[1]);

        let shared = JobShared::new(&job);
        let mut rows = all;
        let mut tallies = vec![SegmentTally::default(); segment_count(job.count)];
        let mut stops = 0;
        while progress_in(&rows).0 < job.count {
            assert!(stops < 500, "no progress after {stops} bursts");
            let halt = AtomicBool::new(false);
            let outcome = thread::scope(|scope| {
                scope.spawn(|| {
                    thread::sleep(Duration::from_millis(700));
                    halt.store(true, Ordering::Relaxed);
                });
                run_job(&job, &shared, &rows, 4, &halt, |_| {})
            });
            stops += usize::from(outcome.stopped);
            assert_covers(&outcome.ranges, job.count);
            tallies = merge_tallies(&tallies, &outcome.tallies);
            rows = outcome.ranges;
        }
        set_gpus(Vec::new());
        assert!(stops >= 2, "the job finished before it could be interrupted");
        assert_eq!(tallies, cpu.tallies);
    }

    /// One of two GPUs lost mid-job: its work goes to the others, the other GPU
    /// keeps going, the lost one is reopened and rejoins, and the job still
    /// proves what the CPU proves alone. Sets the GPUs for the whole process:
    /// `cargo test --release one_of_two_gpus -- --ignored --test-threads=1`
    #[test]
    #[ignore]
    fn one_of_two_gpus_is_lost_and_the_job_proves_the_same() {
        let Some(gpus) = two_gpus() else {
            return;
        };
        let (kept, lost) = (gpus[0].0.clone(), gpus[1].0.clone());
        let job = build_job(2, 98);
        let all = vec![(0, job.count, 0)];
        set_gpus(Vec::new());
        let cpu = execute_job(&job, &all, &[], 4, |_| {});
        set_gpus(gpus);
        let outcome = thread::scope(|scope| {
            let lost = lost.clone();
            scope.spawn(move || {
                thread::sleep(Duration::from_millis(1500));
                lost.lose();
            });
            execute_job(&job, &all, &[], 4, |_| {})
        });
        let (first, second) = (current_gpu(0), current_gpu(1));
        set_gpus(Vec::new());
        assert_eq!(outcome.tallies, cpu.tallies);
        let (first, _) = first.expect("the GPU that was not lost dropped out");
        assert!(Arc::ptr_eq(&first, &kept), "the GPU that was not lost was replaced");
        let (second, _) = second.expect("the lost GPU was not reopened");
        assert!(!Arc::ptr_eq(&second, &lost), "the lost device is still in use");
    }

    /// Not a check: every GPU this PC offers, and each found again by its key.
    /// `cargo test --release every_gpu_opens -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn every_gpu_opens_and_is_found_again() {
        let (gpus, problems) = crate::gpu::Gpu::open_all();
        for problem in &problems {
            println!("could not open: {problem}");
        }
        assert!(!gpus.is_empty(), "no GPU");
        for (i, gpu) in gpus.iter().enumerate() {
            for line in gpu.report_as(&format!("GPU {}", i + 1)) {
                println!("{line}");
            }
            println!("{:?}", gpu.memory());
            println!("{}", gpu.memory_report(&format!("GPU {}", i + 1), cut_memory() as u64));
            let again = crate::gpu::Gpu::open_key(&gpu.key).unwrap();
            assert_eq!((again.key, &again.name), (gpu.key, &gpu.name));
        }
    }

    #[test]
    fn known_hits_are_not_reported_again() {
        let job = build_job(0, 1);
        let mut first = Vec::new();
        execute_job(&job, &[(0, job.count, 0)], &[], 2, |tick| {
            first.extend(tick.hits.iter().map(|hit| hit.index));
        });
        assert_eq!(first, vec![0]);
        let mut again = Vec::new();
        let outcome = execute_job(&job, &[(0, job.count, 0)], &first, 2, |tick| {
            again.extend(tick.hits.iter().map(|hit| hit.index));
        });
        assert!(again.is_empty());
        assert_eq!(outcome.tallies[0].ends, 1, "the hit still counts toward the fingerprint");
    }

    /// CPU slice nodes/s with current env cull flags (for A/B). Leaves digest
    /// is returned for soundness checks against a baseline digest. Uses the
    /// same halfway 1/64 sampling style as `bloom_trial`, with enough pieces
    /// that live regions are hit.
    fn ab_cpu_slice(family: usize, n: usize) -> (u64, u64, f64, u64) {
        let job = build_job(family, n);
        assert!(!job.skip, "A/B slice job family {} n={n} is a skip", FAMILIES[family].name);
        let fam = &FAMILIES[job.family_index];
        let threads = thread::available_parallelism().map_or(1, |n| n.get());
        let mut tree = Tree::new_part(fam, job.n, job.part);
        let layers = prune::default_cut_layers(&tree, cut_memory());
        tree.build_cuts(&layers, threads);
        let count = tree.count;
        // A few live units from the start (halfway is often a dead band).
        let mut ranges = Vec::new();
        let unit_depth = (tree.start + 10).min(tree.f);
        let mut at = 0u128;
        let mut spun = 0u32;
        while ranges.len() < 8 && at < count && spun < 2000 {
            spun += 1;
            let mut walk = 0u64;
            match tree.first_unit(at, count, unit_depth, &mut walk) {
                Some((start, end)) => {
                    ranges.push((start, end));
                    at = end;
                }
                None => break,
            }
        }
        assert!(!ranges.is_empty(), "A/B slice found no live units (count={count})");
        println!(
            "ab_cpu_slice family {} n={} count={count} live_units={} unit_depth={unit_depth}",
            fam.name,
            job.n,
            ranges.len()
        );
        // Timed window so A/B rows finish in seconds, not hours.
        let window = Duration::from_secs(3);
        let stop_at = Instant::now() + window;
        let next = AtomicUsize::new(0);
        let nodes = AtomicU64::new(0);
        let digest = AtomicU64::new(0);
        let leaves = AtomicU64::new(0);
        let started = Instant::now();
        thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let halted = || Instant::now() >= stop_at;
                    while Instant::now() < stop_at {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let &(a, b) = &ranges[i % ranges.len()];
                        let mut visit = Visit::new(&halted);
                        tree.search_range(a, b, &mut visit);
                        nodes.fetch_add(visit.nodes, Ordering::Relaxed);
                        leaves.fetch_add(visit.leaves.len() as u64, Ordering::Relaxed);
                        let mut d = 0u64;
                        for &leaf in &visit.leaves {
                            d = d.wrapping_add(mix_index(leaf));
                        }
                        digest.fetch_xor(d, Ordering::Relaxed);
                        if visit.nodes == 0 {
                            break;
                        }
                    }
                });
            }
        });
        let secs = started.elapsed().as_secs_f64().max(1e-9);
        let n = nodes.into_inner();
        (n, leaves.into_inner(), n as f64 / secs, digest.into_inner())
    }

    /// Exhaustive short-length soundness: no cull may drop a baseline survivor.
    /// Also samples leaf digests on 5,120 and a skip-heavy 9,134 part range.
    fn ab_sound_short(cull_key: &str) -> Result<(), String> {
        for &(family, n) in &[(2usize, 10usize), (2, 14), (3, 12), (4, 16), (5, 14)] {
            std::env::remove_var(cull_key);
            let base = Tree::new_part(&FAMILIES[family], n, 0);
            if base.dead || base.count == 0 {
                continue;
            }
            std::env::set_var(cull_key, "1");
            let cand = Tree::new_part(&FAMILIES[family], n, 0);
            let step = (base.count / 2048).max(1);
            let ranges = vec![(0u128, base.count)];
            let sample: Vec<(u128, u128)> = (0..base.count)
                .step_by(step as usize)
                .take(2048)
                .map(|i| (i, i + 1))
                .collect();
            let use_ranges = if base.count <= 8192 { &ranges[..] } else { &sample };
            crate::ab::sound_leaves_preserved(&base, &cand, use_ranges)?;
            std::env::remove_var(cull_key);
            let _ = cand;
        }
        crate::ab::sound_slice_digest(2, 120, cull_key, 4096)?;
        crate::ab::sound_slice_digest(4, 134, cull_key, 2048)?;
        std::env::remove_var(cull_key);
        Ok(())
    }

    /// Not a check: run one A/B experiment named by `PALSEARCH_AB` against a
    /// CPU baseline on family 5 at 120 hex digits. Prints an `AB_ROW` line.
    /// Optional `PALSEARCH_CULL_KEY` selects which cull env var to enable.
    /// A5: `PALSEARCH_AB=A5_threads4` (or 6/8) times CPU+GPU with that thread count.
    /// `cargo test --release ab_campaign_row -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn ab_campaign_row() {
        let id = std::env::var("PALSEARCH_AB").unwrap_or_else(|_| "baseline".into());
        for key in [
            "PALSEARCH_CULL_MOD11",
            "PALSEARCH_CULL_MOD9",
            "PALSEARCH_CULL_RANGE5",
            "PALSEARCH_CULL_LEAD",
            "PALSEARCH_CULL_MOD7",
        ] {
            std::env::remove_var(key);
        }

        if let Some(threads) = id.strip_prefix("A5_threads").and_then(|t| t.parse::<usize>().ok()) {
            let job = build_job(2, 120);
            assert!(!job.skip, "A5 job skipped");
            let gpu = match crate::gpu::Gpu::open() {
                Ok(g) => Arc::new(g),
                Err(err) => {
                    crate::ab::print_row(&id, &id, "FAIL", 0.0, 0.0, 0.0, 0.0, &format!("no GPU: {err}"));
                    return;
                }
            };
            let width = *gpu.widths().last().unwrap();
            set_gpu(Some((gpu.clone(), width)));
            let base_threads = 6usize;
            let base_rate = measure_rate(&job, base_threads, Duration::from_secs(1), Duration::from_secs(4)).unwrap_or(0.0);
            let cand_rate = measure_rate(&job, threads, Duration::from_secs(1), Duration::from_secs(4)).unwrap_or(0.0);
            set_gpu(None);
            crate::ab::print_row(
                &id,
                &id,
                "PASS",
                base_rate,
                cand_rate,
                0.0,
                0.0,
                &format!("cpu+gpu measure_rate base_threads={base_threads} cand_threads={threads}"),
            );
            return;
        }

        let (base_nodes, base_leaves, base_rate, _) = ab_cpu_slice(2, 120);
        println!("baseline cpu slice: {base_nodes} nodes, {base_leaves} leaves, {base_rate:.3e}/s");

        let cull_key = match id.as_str() {
            "baseline" => None,
            "B1_mod11" => Some("PALSEARCH_CULL_MOD11"),
            "B2_mod9" => Some("PALSEARCH_CULL_MOD9"),
            "B3_range5" => Some("PALSEARCH_CULL_RANGE5"),
            "B4_lead" => Some("PALSEARCH_CULL_LEAD"),
            "B5_mod7" => Some("PALSEARCH_CULL_MOD7"),
            _ => std::env::var("PALSEARCH_CULL_KEY").ok().filter(|s| !s.is_empty()).map(|s| {
                Box::leak(s.into_boxed_str()) as &'static str
            }),
        };

        // Soundness is exhaustive/short-length (and lead-skip checks). Speed uses a
        // timed live-unit window; digests are not compared across timed runs.
        let (sound, cand_rate, notes) = if id == "baseline" {
            ("PASS", base_rate, format!("cpu_timed_3s nodes={base_nodes}"))
        } else if id == "B4_lead" {
            match crate::ab::sound_lead_skips(4, 134) {
                Ok((skips, extra)) => {
                    std::env::set_var("PALSEARCH_CULL_LEAD", "1");
                    let (n, leaves, rate, _) = ab_cpu_slice(2, 120);
                    std::env::remove_var("PALSEARCH_CULL_LEAD");
                    ("PASS", rate, format!("nodes={n} leaves={leaves} base_skips={skips} extra_skips={extra}"))
                }
                Err(err) => ("FAIL", 0.0, err),
            }
        } else if let Some(cull) = cull_key {
            match ab_sound_short(cull) {
                Ok(()) => {
                    std::env::set_var(cull, "1");
                    let (n, leaves, rate, _) = ab_cpu_slice(2, 120);
                    std::env::remove_var(cull);
                    ("PASS", rate, format!("nodes={n} leaves={leaves}"))
                }
                Err(err) => ("FAIL", 0.0, err),
            }
        } else {
            ("PASS", base_rate, "unknown_id".to_string())
        };

        crate::ab::print_row(&id, &id, sound, base_rate, cand_rate, 0.0, 0.0, &notes);
    }

    /// Not a check: one feed-probe row for helpers/threads study.
    /// `PALSEARCH_FEED=gpu` (default) → GPU-alone slice family F n=120.
    /// `PALSEARCH_FEED=combo` → CPU+GPU via `bench_together` on family 5 n=120;
    /// `PALSEARCH_THREADS` selects CPU workers (default 6; 0 = GPU feed only).
    /// `PALSEARCH_HELPERS` selects GPU helpers (process-lifetime).
    /// `cargo test --release ab_feed_probe -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn ab_feed_probe() {
        let mode = std::env::var("PALSEARCH_FEED").unwrap_or_else(|_| "gpu".into());
        let helpers = std::env::var("PALSEARCH_HELPERS")
            .ok()
            .and_then(|t| t.parse().ok())
            .map(crate::gpu::clamp_helpers)
            .unwrap_or(crate::gpu::HELPERS);
        let threads = std::env::var("PALSEARCH_THREADS").ok().and_then(|t| t.parse().ok()).unwrap_or(6usize);
        let levels = std::env::var("PALSEARCH_GPU_LEVELS").ok().and_then(|t| t.parse().ok());
        let gpu = Arc::new(crate::gpu::Gpu::open().expect("GPU"));
        gpu.set_helpers(helpers);
        if let Some(levels) = levels {
            gpu.set_levels(levels, true);
        }
        let width = *gpu.widths().last().unwrap();
        if mode == "combo" {
            // Huge job so the 5s window never runs out of work (n=120 finishes
            // too fast with a GPU and collapses the rate).
            let job = gpu_bench_job();
            assert!(!job.skip);
            set_gpus(vec![(gpu, width)]);
            // Time a real CPU+GPU `execute_job` (not CPU-only `measure_rate`).
            // Avoid `bench_together` here: a wedged teardown can leave the
            // process unable to exit and hold GPU memory across A/B probes.
            let latest = Arc::new(AtomicU64::new(0));
            let measured = Arc::new(Mutex::new(None::<(u64, f64)>));
            let stopper = {
                let latest = Arc::clone(&latest);
                let measured = Arc::clone(&measured);
                thread::spawn(move || {
                    thread::sleep(Duration::from_secs(1));
                    let before = latest.load(Ordering::Relaxed);
                    let started = Instant::now();
                    thread::sleep(Duration::from_secs(5));
                    let after = latest.load(Ordering::Relaxed);
                    let elapsed = started.elapsed().as_secs_f64().max(1e-9);
                    *lock(&measured) = Some((after.saturating_sub(before), elapsed));
                    STOP.store(true, Ordering::Relaxed);
                })
            };
            let _outcome = execute_job(&job, &[(0, job.count, 0)], &[], threads, |tick| {
                latest.store(tick.nodes, Ordering::Relaxed);
            });
            let _ = stopper.join();
            STOP.store(false, Ordering::Relaxed);
            let (done, elapsed) = lock(&measured).unwrap_or((0, 5.0));
            let rate = done as f64 / elapsed;
            set_gpus(Vec::new());
            println!(
                "FEED_ROW\tmode=combo\thelpers={helpers}\tthreads={threads}\trate={rate:.6e}\tbusy=0\tstarved=0\twait=0\tsubmit=0\twall={elapsed:.2}\tnote=execute_job_gpu_bench"
            );
            return;
        }
        // GPU-alone on family F (index 5): halfway 1/64 has live work.
        let job = build_job(5, 120);
        assert!(!job.skip, "feed probe job skipped");
        std::env::set_var("PALSEARCH_GPU_SLICE", "64");
        let (rate, stats) = measure_gpu_stream(&job, &gpu, width, Duration::from_secs(5)).unwrap().unwrap();
        let busy = stats.busy_secs / stats.wall_secs.max(1e-9) * 100.0;
        let starved = stats.starved_secs / stats.wall_secs.max(1e-9) * 100.0;
        let wait = stats.wait_secs / stats.wall_secs.max(1e-9) * 100.0;
        let submit = stats.submit_secs / stats.wall_secs.max(1e-9) * 100.0;
        println!(
            "FEED_ROW\tmode=gpu\thelpers={helpers}\tthreads=0\trate={rate:.6e}\tbusy={busy:.1}\tstarved={starved:.1}\twait={wait:.1}\tsubmit={submit:.1}\twall={:.2}\tnote=units={} batches={} overflows={}",
            stats.wall_secs,
            stats.units,
            stats.batches,
            stats.overflows
        );
    }

    /// Confirm the restored ~1.7e9 path: GPU-alone + combined at default-ish 28.
    /// `cargo test --release restore_28_verify -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn restore_28_verify() {
        let gpu = Arc::new(crate::gpu::Gpu::open().expect("GPU"));
        let width = *gpu.widths().last().unwrap();
        gpu.set_helpers(8);
        std::env::set_var("PALSEARCH_GPU_SLICE", "64");
        let alone = build_job(5, 120);
        assert!(!alone.skip);
        for levels in [26usize, 28, 29] {
            gpu.set_levels(levels, true);
            let (rate, stats) =
                measure_gpu_stream(&alone, &gpu, width, Duration::from_secs(30)).unwrap().unwrap();
            let busy = stats.busy_secs / stats.wall_secs.max(1e-9) * 100.0;
            let starved = stats.starved_secs / stats.wall_secs.max(1e-9) * 100.0;
            println!(
                "RESTORE\tgpu\t8\t{levels}\t0\t{rate:.3e}\t{busy:.0}\t{starved:.0}\t{}\twall={:.2}",
                stats.overflows, stats.wall_secs
            );
            gpu.release_cached_buffers();
        }
        std::env::remove_var("PALSEARCH_GPU_SLICE");
        let combo = gpu_bench_job();
        for &(helpers, levels, threads) in &[(8usize, 28usize, 3usize), (8, 28, 2), (8, 29, 3)] {
            gpu.set_helpers(helpers);
            gpu.set_levels(levels, true);
            set_gpus(vec![(gpu.clone(), width)]);
            let rate = bench_together(&combo, threads.max(1), |bench| {
                let _ = bench.wait_for_gpus(Duration::from_secs(60));
                bench.rate(threads, &[true], Duration::from_secs(2))
            });
            set_gpus(Vec::new());
            gpu.release_cached_buffers();
            println!(
                "RESTORE\tcombined\t{helpers}\t{levels}\t{threads}\t{:.3e}\t-\t-\t-\tok",
                rate.unwrap_or(0.0)
            );
        }
    }

    /// Diagnose 26-level starve: capacity / unit_above sweep on F@120 1/64.
    /// `cargo test --release feed26_diag -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn feed26_diag() {
        let gpu = Arc::new(crate::gpu::Gpu::open().expect("GPU"));
        let width = *gpu.widths().last().unwrap();
        gpu.set_helpers(8);
        gpu.set_levels(26, true);
        std::env::set_var("PALSEARCH_GPU_SLICE", "64");
        let job = build_job(5, 120);
        assert!(!job.skip);
        let shared = JobShared::new(&job);
        let gpu_tree = gpu.prepare(&shared.tree).expect("prep");
        let node_bytes = gpu.held_node_bytes().unwrap_or(0);
        // capacity ≈ node_bytes / (NODE_WORDS * 4); print bytes + unit depth.
        println!(
            "DIAG\td0={}\tunit_depth={}\tnode_bytes={node_bytes}\tf={}\tlevels={}",
            gpu_tree.d0,
            gpu_tree.unit_depth(),
            shared.tree.f,
            gpu.levels()
        );
        drop(gpu_tree);
        // Prep wall time for the first few large units at above=19 / levels=26.
        {
            std::env::set_var("PALSEARCH_GPU_UNIT_LEVELS", "19");
            gpu.set_levels(26, true);
            let gpu_tree = gpu.prepare(&shared.tree).expect("prep2");
            let depth = gpu_tree.unit_depth();
            let d0 = gpu_tree.d0;
            let packer = gpu_tree.packer();
            let mut from = shared.tree.count / 2;
            let end = from + shared.tree.count / 64;
            let mut walked = 0u64;
            for i in 0..5 {
                let Some((ua, ub)) = shared.tree.first_unit(from, end, depth, &mut walked) else {
                    break;
                };
                from = ub;
                let t0 = Instant::now();
                let ready = crate::gpu::prepare_stream_unit(&shared.tree, d0, &packer, i, ua, ub, &|| false);
                let secs = t0.elapsed().as_secs_f64();
                let nodes = ready.as_ref().map(|(u, _)| u.nodes).unwrap_or(0);
                let gpu_work = ready.as_ref().is_some_and(|(u, _)| u.has_gpu_work());
                println!("PREP\ti={i}\tnodes={nodes}\tgpu_work={gpu_work}\tsecs={secs:.3}\tspan={}", ub - ua);
            }
            drop(gpu_tree);
        }
        // Fixed 1/64 slice at the interesting above values.
        for above in [14usize, 16, 18, 19] {
            std::env::set_var("PALSEARCH_GPU_UNIT_LEVELS", above.to_string());
            gpu.set_levels(26, true);
            let (rate, stats) =
                measure_gpu_stream(&job, &gpu, width, Duration::from_secs(30)).unwrap().unwrap();
            let busy = stats.busy_secs / stats.wall_secs.max(1e-9) * 100.0;
            let starved = stats.starved_secs / stats.wall_secs.max(1e-9) * 100.0;
            let gpu_rate = stats.gpu_nodes as f64 / stats.wait_secs.max(1e-9);
            println!(
                "DIAG26\tabove={above}\trate={rate:.3e}\tgpu_busy_rate={gpu_rate:.3e}\tbusy={busy:.0}\tstarved={starved:.0}\tovfl={}\tunits={}\tbatches={}\titems/batch={:.0}\twall={:.2}",
                stats.overflows,
                stats.units,
                stats.batches,
                stats.items as f64 / stats.batches.max(1) as f64,
                stats.wall_secs
            );
            gpu.release_cached_buffers();
        }
        std::env::remove_var("PALSEARCH_GPU_UNIT_LEVELS");
        for levels in [26usize, 28, 29] {
            gpu.set_levels(levels, true);
            let (rate, stats) =
                measure_gpu_stream(&job, &gpu, width, Duration::from_secs(30)).unwrap().unwrap();
            let busy = stats.busy_secs / stats.wall_secs.max(1e-9) * 100.0;
            let starved = stats.starved_secs / stats.wall_secs.max(1e-9) * 100.0;
            let gpu_rate = stats.gpu_nodes as f64 / stats.wait_secs.max(1e-9);
            println!(
                "DIAGLEV\tlevels={levels}\trate={rate:.3e}\tgpu_busy_rate={gpu_rate:.3e}\tbusy={busy:.0}\tstarved={starved:.0}\tovfl={}\twall={:.2}",
                stats.overflows, stats.wall_secs
            );
            gpu.release_cached_buffers();
        }
        std::env::remove_var("PALSEARCH_GPU_SLICE");
    }

    /// Worker-thread vs helper headroom at the live e9 operating point.
    /// Levels 29–30, helpers 6–12, threads 1–10 via `bench_together`.
    /// `cargo test --release headroom_thread_helpers -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn headroom_thread_helpers() {
        let gpu = Arc::new(crate::gpu::Gpu::open().expect("GPU"));
        let width = *gpu.widths().last().unwrap();
        let combo_job = gpu_bench_job();
        println!("HEADROOM\tkind\thelpers\tlevels\tthreads\trate\tbusy\tstarved\toverflows\tnote");

        // GPU-alone ceiling at live levels (feed only — no search workers).
        std::env::set_var("PALSEARCH_GPU_SLICE", "64");
        let alone_job = build_job(5, 120);
        assert!(!alone_job.skip);
        for levels in [29usize, 30] {
            for helpers in [8usize, 9, 12] {
                gpu.set_helpers(helpers);
                gpu.set_levels(levels, true);
                let (rate, stats) =
                    measure_gpu_stream(&alone_job, &gpu, width, Duration::from_secs(3)).unwrap().unwrap();
                let busy = stats.busy_secs / stats.wall_secs.max(1e-9) * 100.0;
                let starved = stats.starved_secs / stats.wall_secs.max(1e-9) * 100.0;
                println!(
                    "HEADROOM\tgpu_slice\t{helpers}\t{levels}\t0\t{rate:.3e}\t{busy:.0}\t{starved:.0}\t{}\tslice_F_n120",
                    stats.overflows
                );
                gpu.release_cached_buffers();
            }
        }
        std::env::remove_var("PALSEARCH_GPU_SLICE");

        // Live-ish: 30 levels / 9 helpers, sweep search workers.
        for &(helpers, levels) in &[(9usize, 30usize), (8, 29)] {
            for threads in [1usize, 2, 3, 4, 6, 8, 10] {
                gpu.set_helpers(helpers);
                gpu.set_levels(levels, true);
                set_gpus(vec![(gpu.clone(), width)]);
                let rate = bench_together(&combo_job, threads.max(1), |bench| {
                    let _ = bench.wait_for_gpus(Duration::from_secs(60));
                    bench.rate(threads, &[true], Duration::from_secs(2))
                });
                set_gpus(Vec::new());
                gpu.release_cached_buffers();
                println!(
                    "HEADROOM\tcombined\t{helpers}\t{levels}\t{threads}\t{:.3e}\t-\t-\t-\tbench_together",
                    rate.unwrap_or(0.0)
                );
            }
        }

        // Helper sweep at fixed worker counts (live levels=30).
        for threads in [2usize, 3] {
            for helpers in [6usize, 8, 9, 10, 12] {
                gpu.set_helpers(helpers);
                gpu.set_levels(30, true);
                set_gpus(vec![(gpu.clone(), width)]);
                let rate = bench_together(&combo_job, threads.max(1), |bench| {
                    let _ = bench.wait_for_gpus(Duration::from_secs(60));
                    bench.rate(threads, &[true], Duration::from_secs(2))
                });
                set_gpus(Vec::new());
                gpu.release_cached_buffers();
                println!(
                    "HEADROOM\thelpers\t{helpers}\t30\t{threads}\t{:.3e}\t-\t-\t-\tbench_together",
                    rate.unwrap_or(0.0)
                );
            }
        }
    }

    /// Matrix for the e9 regression: GPU-alone slice (historical ~1.7e9) and
    /// combined `bench.rate` across helpers × levels × threads.
    /// `cargo test --release e9_regression_matrix -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn e9_regression_matrix() {
        let gpu = Arc::new(crate::gpu::Gpu::open().expect("GPU"));
        let width = *gpu.widths().last().unwrap();
        println!("AB_SPEED\tkind\thelpers\tlevels\tthreads\trate\tbusy\tstarved\toverflows\tnote");

        std::env::set_var("PALSEARCH_GPU_SLICE", "64");
        let alone_job = build_job(5, 120);
        assert!(!alone_job.skip);
        for levels in [26usize, 29] {
            for helpers in [4usize, 6, 8] {
                gpu.set_helpers(helpers);
                gpu.set_levels(levels, true);
                let (rate, stats) =
                    measure_gpu_stream(&alone_job, &gpu, width, Duration::from_secs(3)).unwrap().unwrap();
                let busy = stats.busy_secs / stats.wall_secs.max(1e-9) * 100.0;
                let starved = stats.starved_secs / stats.wall_secs.max(1e-9) * 100.0;
                println!(
                    "AB_SPEED\tgpu_slice\t{helpers}\t{levels}\t0\t{rate:.3e}\t{busy:.0}\t{starved:.0}\t{}\tslice_F_n120",
                    stats.overflows
                );
                gpu.release_cached_buffers();
            }
        }
        std::env::remove_var("PALSEARCH_GPU_SLICE");

        let combo_job = gpu_bench_job();
        for levels in [26usize, 29] {
            for &(helpers, threads) in &[(8usize, 3usize), (4, 3), (8, 6), (4, 6)] {
                gpu.set_helpers(helpers);
                gpu.set_levels(levels, true);
                set_gpus(vec![(gpu.clone(), width)]);
                let rate = bench_together(&combo_job, threads.max(1), |bench| {
                    let _ = bench.wait_for_gpus(Duration::from_secs(60));
                    bench.rate(threads, &[true], Duration::from_secs(2))
                });
                set_gpus(Vec::new());
                gpu.release_cached_buffers();
                let rate = rate.unwrap_or(0.0);
                println!(
                    "AB_SPEED\tcombined\t{helpers}\t{levels}\t{threads}\t{rate:.3e}\t-\t-\t-\tbench_together"
                );
            }
        }
    }

    /// Fixed-slice before/after suite focused on hex lengths 143+ for the >2e9 campaign.
    /// `cargo test --release speed_suite -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn speed_suite() {
        let gpu = Arc::new(crate::gpu::Gpu::open().expect("GPU"));
        let width = *gpu.widths().last().unwrap();
        gpu.set_helpers(8);
        gpu.set_levels(28, true);
        println!("SPEED\trow\trun\trate\twall\tnodes\tbusy\tstarved\toverflows\tdigest\tnote");

        let only = std::env::var("PALSEARCH_SUITE_ONLY").unwrap_or_default();
        let want = |tag: &str| only.is_empty() || only.split(',').any(|t| t == tag);

        let find_live_slice_part = |families: &[usize], lengths: std::ops::RangeInclusive<usize>, slice_div: u128| -> (usize, usize, u128) {
            for n in lengths {
                for &family in families {
                    let probe = Tree::new_part(&FAMILIES[family], n, 0);
                    let mut from = 0u128;
                    while let Some(part) = probe.next_live_part(from) {
                        from = part + 1;
                        let job = build_part(family, n, part);
                        if job.skip {
                            continue;
                        }
                        let tree = Tree::new_part(&FAMILIES[family], n, part);
                        let mid = tree.count / 2;
                        let end = mid + tree.count / slice_div;
                        let mut walked = 0u64;
                        let depth = tree.f.saturating_sub(28 + 14).max(tree.start);
                        if tree.first_unit(mid, end, depth, &mut walked).is_some() {
                            return (family, n, part);
                        }
                    }
                }
            }
            panic!("no live part with 1/{slice_div} halfway work");
        };

        // Row A: F@120, halfway 1/8 (continuity anchor).
        if want("A") {
            let job = build_job(5, 120);
            assert!(!job.skip, "F@120 skipped");
            std::env::set_var("PALSEARCH_GPU_SLICE", "8");
            for run in 1..=3 {
                let (rate, stats) = measure_gpu_stream(&job, &gpu, width, Duration::from_secs(120)).unwrap().unwrap();
                let wall = stats.wall_secs;
                let busy = stats.busy_secs / wall.max(1e-9) * 100.0;
                let starved = stats.starved_secs / wall.max(1e-9) * 100.0;
                println!(
                    "SPEED\tA_F120\t{run}\t{rate:.6e}\t{wall:.3}\t{}\t{busy:.1}\t{starved:.1}\t{}\t{:016x}\tleaves={}",
                    stats.gpu_nodes, stats.overflows, stats.leaf_digest, stats.leaves
                );
                gpu.release_cached_buffers();
            }
            std::env::remove_var("PALSEARCH_GPU_SLICE");
        }

        // Row B1: live part at n=143..=145, halfway 1/128 (Mark's current 143+ frontier, 20-limb shader today).
        let (fam143, n143, part143) = find_live_slice_part(&[5, 4, 3, 2], 143..=145, 128);
        let job143 = build_part(fam143, n143, part143);
        let name143 = FAMILIES[fam143].name;
        if want("B1") {
            std::env::set_var("PALSEARCH_GPU_SLICE", "128");
            for run in 1..=3 {
                let (rate, stats) = measure_gpu_stream(&job143, &gpu, width, Duration::from_secs(300)).unwrap().unwrap();
                let wall = stats.wall_secs;
                let busy = stats.busy_secs / wall.max(1e-9) * 100.0;
                let starved = stats.starved_secs / wall.max(1e-9) * 100.0;
                println!(
                    "SPEED\tB1_{name143}{n143}p{part143}\t{run}\t{rate:.6e}\t{wall:.3}\t{}\t{busy:.1}\t{starved:.1}\t{}\t{:016x}\tleaves={} slice=128",
                    stats.gpu_nodes, stats.overflows, stats.leaf_digest, stats.leaves
                );
                gpu.release_cached_buffers();
            }
            std::env::remove_var("PALSEARCH_GPU_SLICE");
        }

        // Row B2: F@148 live part, halfway 1/128 (24-limb frontier).
        let (fam148, n148, part148) = find_live_slice_part(&[5], 148..=148, 128);
        let job148 = build_part(fam148, n148, part148);
        if want("B2") {
            std::env::set_var("PALSEARCH_GPU_SLICE", "128");
            for run in 1..=3 {
                let (rate, stats) = measure_gpu_stream(&job148, &gpu, width, Duration::from_secs(300)).unwrap().unwrap();
                let wall = stats.wall_secs;
                let busy = stats.busy_secs / wall.max(1e-9) * 100.0;
                let starved = stats.starved_secs / wall.max(1e-9) * 100.0;
                println!(
                    "SPEED\tB2_F{n148}p{part148}\t{run}\t{rate:.6e}\t{wall:.3}\t{}\t{busy:.1}\t{starved:.1}\t{}\t{:016x}\tleaves={} slice=128",
                    stats.gpu_nodes, stats.overflows, stats.leaf_digest, stats.leaves
                );
                gpu.release_cached_buffers();
            }
            std::env::remove_var("PALSEARCH_GPU_SLICE");
        }

        // Row C1 & C2: live combined `bench_together` at 143+ and 148 using
        // the lowest thread step `combined_settings` tests (3 before Change 4).
        if want("C") {
            for (label, cjob) in [("C1_live143", &job143), ("C2_live148", &job148)] {
                let combo_threads: usize = std::env::var("PALSEARCH_SUITE_THREADS")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(3);
                for run in 1..=3 {
                    set_gpus(vec![(gpu.clone(), width)]);
                    let rate = bench_together(cjob, combo_threads.max(1), |bench| {
                        let _ = bench.wait_for_gpus(Duration::from_secs(60));
                        bench.rate(combo_threads, &[true], Duration::from_secs(8))
                    });
                    set_gpus(Vec::new());
                    gpu.release_cached_buffers();
                    println!(
                        "SPEED\t{label}\t{run}\t{:.6e}\t8.000\t-\t-\t-\t-\t-\tthreads={combo_threads} helpers={}",
                        rate.unwrap_or(0.0),
                        gpu.helpers()
                    );
                }
            }
        }

        // Row D: CPU sparse (`long::search_length`) + helper frontier walk on 143+.
        if want("D") {
            let never = || false;
            let mut cache = crate::long::PowerCache::default();
            let t0 = Instant::now();
            let mut sparse_nodes = 0u64;
            for n in 260..=420 {
                for fam in 0..2 {
                    sparse_nodes += crate::long::search_length(fam, n, &mut cache, &never).nodes;
                }
            }
            let sparse_wall = t0.elapsed().as_secs_f64();
            let sparse_rate = sparse_nodes as f64 / sparse_wall.max(1e-9);
            println!("SPEED\tD1_sparse\t1\t{sparse_rate:.6e}\t{sparse_wall:.3}\t{sparse_nodes}\t-\t-\t-\t-\tn=260..420");

            let tree = Arc::new(Tree::new_part(&FAMILIES[fam143], n143, part143));
            let d0 = tree.f.saturating_sub(28).max(tree.start);
            let udepth = tree.f.saturating_sub(28 + 14).max(tree.start);
            let mut cursor = tree.count / 2;
            let end = cursor + tree.count / 16;
            let mut walked = 0u64;
            let mut units = Vec::new();
            while units.len() < 16 {
                let Some(u) = tree.first_unit(cursor, end, udepth, &mut walked) else { break };
                cursor = u.1;
                units.push(u);
            }
            let t1 = Instant::now();
            let mut prep_nodes = 0u64;
            let mut subtrees = 0usize;
            for &(ua, ub) in &units {
                if let Some(fr) = crate::gpu::frontier(&tree, d0, ua, ub, &never) {
                    prep_nodes += fr.nodes;
                    subtrees += fr.items.len();
                }
            }
            let prep_wall = t1.elapsed().as_secs_f64();
            let prep_rate = prep_nodes as f64 / prep_wall.max(1e-9);
            println!(
                "SPEED\tD2_prep143\t1\t{prep_rate:.6e}\t{prep_wall:.3}\t{prep_nodes}\t-\t-\t-\t-\tunits={} subtrees={subtrees}",
                units.len()
            );
        }
    }

}
