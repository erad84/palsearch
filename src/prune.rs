//! The pruning search.
//!
//! The free hex digits are fixed from the outside in. Once the outer `k` digit
//! pairs are fixed, every number below that node lies in a known interval, so
//! its leading decimal digits are known exactly, and its lowest `4(k+1)` bits
//! are known too. A decimal palindrome ends in the reverse of its leading
//! digits, and the 2-adic part of that ending is checkable against the known
//! low bits: if the reversed leading `m` digits and the low bits disagree mod
//! `2^m`, no number below the node is a decimal palindrome and the whole subtree
//! is dropped. Each level adds about 1.2 decimal digits, so about 1.2 bits of
//! constraint, which shrinks the tree from 4 children per level to about 1.74
//! for families 5, 7, 9 and F, and from 2 to about 0.87 for families 1 and 3.
//!
//! A live search uses this tree only for families 5, 7, 9 and F. Families 1
//! and 3 are searched by `long` instead: the same 2-adic suffix test, without
//! these 5-adic tables, because their trees die out before a table would
//! earn its cost. `default_cut_layers` therefore builds nothing unless the
//! alphabet has four digits.
//!
//! Numbers are kept as exact decimal limbs (base 10^18) plus their low 128
//! bits, so there is no fixed upper size beyond `MAX_DL` limbs.

use crate::search::{Family, FAMILIES};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Counts 5-adic decisions for the certificate A/B. Off in a normal search.
static CULL_STATS: AtomicBool = AtomicBool::new(false);
/// Nodes that passed the 2-adic test and then met a 5-adic check.
pub static STAT_REACH: AtomicU64 = AtomicU64::new(0);
/// Of those, rejected by the bitmap/Bloom cut or by a dual window.
pub static STAT_CULL: AtomicU64 = AtomicU64::new(0);
/// Rejected by the bitmap/Bloom cut.
pub static STAT_BITMAP_CULL: AtomicU64 = AtomicU64::new(0);
/// Rejected by a dual window and not by the bitmap.
pub static STAT_DUAL_ONLY: AtomicU64 = AtomicU64::new(0);

pub fn set_cull_stats(on: bool) {
    CULL_STATS.store(on, Ordering::Relaxed);
}

pub fn reset_cull_stats() {
    for stat in [&STAT_REACH, &STAT_CULL, &STAT_BITMAP_CULL, &STAT_DUAL_ONLY] {
        stat.store(0, Ordering::Relaxed);
    }
}

fn cull_stats_on() -> bool {
    CULL_STATS.load(Ordering::Relaxed)
}

pub const BASE: u64 = 1_000_000_000_000_000_000;
pub const DIGITS_PER_LIMB: u32 = 18;
/// Enough for 324 decimal digits: every number up to 256 hex digits.
pub const MAX_DL: usize = 18;

const POW10: [u64; 19] = {
    let mut table = [1u64; 19];
    let mut i = 1;
    while i < 19 {
        table[i] = table[i - 1] * 10;
        i += 1;
    }
    table
};

pub type Limbs = [u64; MAX_DL];

#[inline(always)]
fn sub_into(dst: &mut Limbs, src: &Limbs, dl: usize) {
    let mut borrow = 0u64;
    for i in 0..dl {
        let need = src[i] + borrow;
        if dst[i] >= need {
            dst[i] -= need;
            borrow = 0;
        } else {
            dst[i] = dst[i] + BASE - need;
            borrow = 1;
        }
    }
    debug_assert_eq!(borrow, 0, "digit undo borrowed");
}

fn add_into(dst: &mut Limbs, src: &Limbs, dl: usize) {
    let mut carry = 0u64;
    for i in 0..dl {
        let sum = dst[i] + src[i] + carry;
        if sum >= BASE {
            dst[i] = sum - BASE;
            carry = 1;
        } else {
            dst[i] = sum;
            carry = 0;
        }
    }
    debug_assert_eq!(carry, 0, "decimal limbs overflowed");
}

fn mul_small(x: &mut Limbs, factor: u64, dl: usize) {
    let mut carry = 0u128;
    for limb in x.iter_mut().take(dl) {
        let product = *limb as u128 * factor as u128 + carry;
        *limb = (product % BASE as u128) as u64;
        carry = product / BASE as u128;
    }
    assert_eq!(carry, 0, "decimal limbs overflowed");
}

/// Number of decimal digits (1 for zero).
#[inline(always)]
pub fn dec_len(x: &Limbs, dl: usize) -> u32 {
    let mut top = dl;
    while top > 1 && x[top - 1] == 0 {
        top -= 1;
    }
    let limb = x[top - 1];
    let mut digits = 1u32;
    while digits < 19 && limb >= POW10[digits as usize] {
        digits += 1;
    }
    (top as u32 - 1) * DIGITS_PER_LIMB + digits
}

/// Decimal digit at `pos`, counted from the least significant digit.
#[inline(always)]
pub fn digit(x: &Limbs, pos: u32) -> usize {
    let limb = x[(pos / DIGITS_PER_LIMB) as usize];
    ((limb / POW10[(pos % DIGITS_PER_LIMB) as usize]) % 10) as usize
}

pub fn dec_string(x: &Limbs, dl: usize) -> String {
    let len = dec_len(x, dl);
    (0..len).rev().map(|pos| char::from(b'0' + digit(x, pos) as u8)).collect()
}

fn is_palindrome(x: &Limbs, len: u32) -> bool {
    (0..len / 2).all(|i| digit(x, i) == digit(x, len - 1 - i))
}

/// The decimal value of `digit * 16^exp`.
fn hex_place(digit: u8, exp: usize, dl: usize) -> Limbs {
    let mut x = [0u64; MAX_DL];
    x[0] = digit as u64;
    for _ in 0..exp {
        mul_small(&mut x, 16, dl);
    }
    x
}

/// The 5-adic half of the suffix test works mod 5^27, the largest power of 5
/// below 2^63. 10^36 is a multiple of it, so a number mod 5^27 depends only on
/// its lowest two decimal limbs.
pub const J5: u32 = 27;
pub const P5: u64 = 7_450_580_596_923_828_125;

#[inline(always)]
pub fn mod_p5(x: &Limbs) -> u64 {
    ((x[1] as u128 * BASE as u128 + x[0] as u128) % P5 as u128) as u64
}

/// The state of one node: the smallest number below it, its low 128 bits, how
/// many leading decimal digits every number below it shares, and those digits
/// reversed, mod 2^128 and mod 5^27.
#[derive(Clone, Copy)]
pub struct State {
    pub lo: Limbs,
    pub low: u128,
    pub m: u32,
    pub rev: u128,
    pub rev5: u64,
}

/// Every residue mod `5^j` that the places still free at `depth` can add, as a
/// bitmap. A node at that depth whose required residue is missing has no
/// decimal palindrome below it. Built once per job, shared by every node.
pub struct Cut {
    pub depth: usize,
    pub j: u32,
    pub modulus: u64,
    /// Shared, so a job with the same alphabet and length can reuse it. An
    /// `Arc<Vec>` rather than `Arc<[u64]>`, which would copy gigabytes.
    pub bits: Arc<Vec<u64>>,
    /// Weight of each alphabet value at `depth - 1`, mod `modulus`. Adding it
    /// to the parent gives the child the next level's bitmap will test.
    parent_weight: [u64; 4],
    /// `None`: `bits` has one bit per residue. Otherwise `bits` is a Bloom
    /// filter of the reachable residues, which may pass a residue that is not
    /// reachable but never fails one that is.
    pub bloom: Option<BloomShape>,
}

/// A blocked Bloom filter of residues: `k` bits of one 32-bit word set for
/// each residue, so a lookup reads a single word. The residues are split by
/// their bits from `shift` up into regions of `region_words` words each,
/// which lets the filter be built one cache-sized region at a time; within a
/// region the word is hashed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BloomShape {
    pub shift: u32,
    pub region_words: u32,
    pub k: u32,
}

impl BloomShape {
    /// About `bytes` of filter for residues mod `modulus`, in about 1000 regions.
    pub fn new(modulus: u64, bytes: u64, k: u32) -> BloomShape {
        let bits = 64 - (modulus - 1).leading_zeros();
        let shift = bits.saturating_sub(10).max(1);
        let regions = ((modulus - 1) >> shift) + 1;
        let region_words = (bytes / 4 / regions).clamp(1, u32::MAX as u64) as u32;
        BloomShape { shift, region_words, k }
    }

    pub fn regions(&self, modulus: u64) -> usize {
        (((modulus - 1) >> self.shift) + 1) as usize
    }

    /// 64-bit words the filter takes for residues mod `modulus`.
    pub fn words(&self, modulus: u64) -> usize {
        (self.regions(modulus) * self.region_words as usize).div_ceil(2)
    }
}

/// MurmurHash3's 32-bit finalizer: a bijection that mixes every bit.
#[inline(always)]
pub fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// The 32-bit word of a Bloom filter `residue` lands in, as its region and
/// the word within the region, and the bits it sets there. The GPU shader
/// computes the same; keep them in step.
#[inline(always)]
pub fn bloom_slot(residue: u64, shape: BloomShape) -> (usize, u32, u32) {
    let (x, y) = (residue as u32, (residue >> 32) as u32);
    let hash = fmix32(x ^ fmix32(y ^ 0x3c6e_f372));
    let word = ((hash as u64 * shape.region_words as u64) >> 32) as u32;
    let bits = fmix32(x ^ fmix32(y ^ 0xa54f_f53a));
    let mut mask = 0u32;
    for i in 0..shape.k {
        mask |= 1 << ((bits >> (5 * i)) & 31);
    }
    ((residue >> shape.shift) as usize, word, mask)
}

/// The 32-bit word of a Bloom filter `residue` lands in, and the bits it sets there.
#[inline(always)]
pub fn bloom_probe(residue: u64, shape: BloomShape) -> (usize, u32) {
    let (region, word, mask) = bloom_slot(residue, shape);
    (region * shape.region_words as usize + word as usize, mask)
}

impl Cut {
    /// The 64-bit word of `bits` that decides `residue`, and the bits of it
    /// that must all be set.
    #[inline(always)]
    fn probe(&self, residue: u64) -> (usize, u64) {
        match self.bloom {
            None => ((residue >> 6) as usize, 1u64 << (residue & 63)),
            Some(shape) => {
                let (word, mask) = bloom_probe(residue, shape);
                (word >> 1, (mask as u64) << ((word & 1) * 32))
            }
        }
    }

    #[inline(always)]
    fn holds(&self, (word, mask): (usize, u64)) -> bool {
        self.bits[word] & mask == mask
    }

    #[inline(always)]
    pub fn contains(&self, residue: u64) -> bool {
        self.holds(self.probe(residue))
    }

    /// Start fetching a word of `bits`.
    #[inline(always)]
    fn prefetch(&self, word: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            let word = self.bits.as_ptr().wrapping_add(word);
            // A prefetch is only a hint and never faults, whatever the address.
            unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(word.cast()) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = word;
    }

    /// The residue the free places must add: the reversed prefix minus the
    /// node's value, both mod `5^j`. `lo5` is already reduced.
    #[inline(always)]
    fn target(&self, rev5: u64, lo5: u64) -> u64 {
        let rev = rev5 % self.modulus;
        if rev >= lo5 {
            rev - lo5
        } else {
            rev + self.modulus - lo5
        }
    }

    /// Fraction of residues reachable: about the share of nodes that survive.
    #[cfg(test)]
    pub fn density(&self) -> f64 {
        let set: u64 = self.bits.iter().map(|word| word.count_ones() as u64).sum();
        set as f64 / self.modulus as f64
    }
}

/// Free places a bitmap is built from directly; more are added by shifting.
const BUILD_FROM_FREE: usize = 13;

/// `(j, free places, smallest depth f, largest depth f)` of each cut layer,
/// strongest first. One layer per depth (`f - free places`). The 5^15 bitmap at
/// 16 free places is 3.8 GB, for jobs of 105 hex digits and more. The 5^14
/// bitmaps are 763 MB each. At 15 free places the residue set is 16% full, at
/// 14 it is 4% and at 13 it is 1%; the earlier ones take seconds to build, so
/// only jobs long enough to repay that get them. 5^12 is 30 MB and the smaller
/// ones cover the deepest levels a step apart. Longer jobs drop the deepest
/// small cuts to stay within the eight layers the GPU holds.
pub const CUT_LAYERS: [(u32, usize, usize, usize); 11] = [
    (15, 16, 52, usize::MAX),
    (14, 15, 50, usize::MAX),
    (14, 14, 44, usize::MAX),
    (14, 13, 30, usize::MAX),
    (12, 11, 0, usize::MAX),
    (11, 10, 0, usize::MAX),
    (10, 9, 0, usize::MAX),
    (9, 8, 0, usize::MAX),
    (8, 7, 0, 51),
    (7, 6, 0, 49),
    (6, 5, 0, 43),
];

/// The largest `5^j` a layer keeps as a plain bitmap, one bit per residue
/// (3.8 GB); a layer with a larger one is a Bloom filter.
pub const MAX_BITMAP_J: u32 = 15;

/// Every Bloom filter layer the jobs use is mod 5^18: far more residues than
/// the free places can reach, so nearly everything that passes is a false
/// positive of the filter, and 18 leading digits is what a GPU node keeps.
pub const BLOOM_J: u32 = 18;

/// `(free places, bytes, bits set per residue)` of each Bloom filter layer.
/// Measured on random residues, they pass about 4.5% each; the 5^15 and
/// 5^14 bitmaps they replace pass 13%, 16%, 4.3% and 1.1%. A 4 GB filter at
/// 17 free places (40%), where no bitmap fits (5^16 is 19 GB), cut the nodes
/// of a slice at 120 hex digits to 64% instead of 81%, but its lookups at the
/// GPU's widest level cost as much time as that saved. Smaller Bloom layers
/// below these saved nothing more.
const BLOOM_LAYERS: [(usize, u64, u32); 4] = [(16, 4 << 30, 3), (15, 1 << 30, 3), (14, 256 << 20, 3), (13, 64 << 20, 4)];

/// Depth from which jobs get the Bloom layers in place of the 5^14 and 5^15
/// bitmaps: long enough to repay building them.
const BLOOM_MIN_F: usize = 56;

/// Layers the GPU applies; the default never has more.
const MAX_DEFAULT_LAYERS: usize = 8;

/// The Bloom filter of layer `(j, u)`, or `None` for a bitmap layer. Layers
/// outside `BLOOM_LAYERS` get 8 bits for each sum of their free places.
pub fn bloom_shape(j: u32, u: usize) -> Option<BloomShape> {
    if j <= MAX_BITMAP_J {
        return None;
    }
    if let Some(&(_, _, bytes, k)) = test_layers().iter().find(|&&(tj, tu, _, k)| (tj, tu) == (j, u) && k > 0) {
        return Some(BloomShape::new(5u64.pow(j), bytes, k));
    }
    let (bytes, k) = BLOOM_LAYERS
        .iter()
        .find(|&&(free, _, _)| free == u)
        .map_or((4u64.saturating_pow(u as u32).max(64), 3), |&(_, bytes, k)| (bytes, k));
    Some(BloomShape::new(5u64.pow(j), bytes, k))
}

/// Layers a test asks for in place of the default ones, `PALSEARCH_LAYERS`
/// as `j:u` or `j:u:MB:k`, comma-separated: `(j, u, bytes, k)`, with `k` 0
/// for the default size.
fn test_layers() -> Vec<(u32, usize, u64, u32)> {
    if !cfg!(test) {
        return Vec::new();
    }
    let Ok(text) = std::env::var("PALSEARCH_LAYERS") else {
        return Vec::new();
    };
    text.split(',')
        .filter(|spec| !spec.is_empty())
        .map(|spec| {
            let v: Vec<u64> = spec.split(':').map(|x| x.parse().unwrap()).collect();
            let (bytes, k) = if v.len() >= 4 { (v[2] << 20, v[3] as u32) } else { (0, 0) };
            (v[0] as u32, v[1] as usize, bytes, k)
        })
        .collect()
}

/// Memory layer `(j, u)` takes.
pub fn layer_bytes(j: u32, u: usize) -> usize {
    let modulus = 5u64.pow(j);
    match bloom_shape(j, u) {
        Some(shape) => shape.words(modulus) * 8,
        None => (modulus.div_ceil(64) * 8) as usize,
    }
}

/// The layers worth building for a tree: dense families only (sparse trees die
/// out on their own), deep enough that the nodes at the cut know `j` digits,
/// and the big layers only for jobs long enough to repay building them.
pub fn default_cut_layers(tree: &Tree, max_bytes: usize) -> Vec<(u32, usize)> {
    if tree.base != 4 {
        return Vec::new();
    }
    let asked = test_layers();
    if !asked.is_empty() {
        return asked.iter().map(|&(j, u, _, _)| (j, u)).collect();
    }
    let deep_enough = |j: u32, u: usize| tree.f >= u + (j as usize * 10).div_ceil(12) + 2;
    // Without room for all of them (and the small bitmaps after them) the
    // Bloom layers do no better than the bitmaps that fit, so it is all of
    // them or the bitmaps.
    let bloom_bytes: usize = BLOOM_LAYERS.iter().map(|&(u, _, _)| layer_bytes(BLOOM_J, u)).sum();
    let bloom = tree.f >= BLOOM_MIN_F
        && bloom_bytes + (64 << 20) <= max_bytes
        && !(cfg!(test) && std::env::var_os("PALSEARCH_NO_BLOOM").is_some());
    let smallest_bloom = BLOOM_LAYERS.iter().map(|&(u, _, _)| u).min().unwrap();
    let mut layers: Vec<(u32, usize)> = Vec::new();
    if bloom {
        layers.extend(BLOOM_LAYERS.iter().map(|&(u, _, _)| (BLOOM_J, u)).filter(|&(j, u)| deep_enough(j, u)));
    }
    layers.extend(
        CUT_LAYERS
            .iter()
            .filter(|&&(j, u, min_f, max_f)| {
                deep_enough(j, u) && (min_f..=max_f).contains(&tree.f) && !(bloom && u >= smallest_bloom)
            })
            .map(|&(j, u, _, _)| (j, u)),
    );
    layers.truncate(MAX_DEFAULT_LAYERS);
    // Short of memory, the largest layers go first: one 5^15 layer costs as
    // much as five 5^14 ones and saves less than they do together.
    while layers.iter().map(|&(j, u)| layer_bytes(j, u)).sum::<usize>() > max_bytes {
        let largest = (0..layers.len()).max_by_key(|&i| (layer_bytes(layers[i].0, layers[i].1), layers[i].1)).unwrap();
        layers.remove(largest);
    }
    layers
}

/// Most free places one tree numbers in a 128-bit index: 4^63 = 2^126 for the
/// four-value families, 2^127 for the two-value ones. A longer length is split
/// into parts that each fix its first places, so every part fits.
pub fn max_free(base: usize) -> usize {
    if base <= 2 {
        127
    } else {
        63
    }
}

/// Base-10^18 limbs a tree at `n` hex digits keeps its numbers in: enough for
/// the largest number at that length, with two digits to spare.
pub fn decimal_limbs(n: usize) -> usize {
    max_decimal_digits(n).div_ceil(DIGITS_PER_LIMB as usize).clamp(1, MAX_DL)
}

fn max_decimal_digits(n: usize) -> usize {
    (n as f64 * 16f64.log10()).ceil() as usize + 2
}

/// Free levels below a part's fixed prefix still checked with the suffix test
/// before the part is called live. Four levels is 4^4 leaves at worst, cheap
/// next to starting a GPU job, and enough for the narrower range to lock
/// another leading digit.
const PART_PROBE: usize = 4;

/// Places fixed by the part number at length `n`: 0 up to the index limit.
pub fn part_depth(base: usize, n: usize) -> usize {
    ((n.max(1) - 1) / 2).saturating_sub(max_free(base))
}

/// Parts length `n` is split into, or `None` if even that is too many for 128 bits.
pub fn part_count(base: usize, n: usize) -> Option<u128> {
    (base as u128).checked_pow(part_depth(base, n) as u32)
}

/// One exact window of Atrey's dual-lattice certificate. A reachable residue `q`
/// satisfies `(λ q + neg_abs) mod modulus <= span`. Anything outside is unreachable.
#[derive(Clone, Copy)]
struct DualWindow {
    lam: u64,
    neg_abs: u64,
    span: u64,
}

/// Windows for the free places at one depth, all modulo `5^k`.
#[derive(Clone)]
struct DualLevel {
    k: u32,
    modulus: u64,
    windows: Vec<DualWindow>,
}

impl DualLevel {
    fn rejects(&self, target: u64) -> bool {
        let target = target % self.modulus;
        let modulus = self.modulus as u128;
        self.windows.iter().any(|window| {
            let z = (window.lam as u128 * target as u128) % modulus;
            let a = (z + window.neg_abs as u128) % modulus;
            a > window.span as u128
        })
    }
}

fn target_mod(rev5: u64, lo5: u64, modulus: u64) -> u64 {
    let rev = rev5 % modulus;
    let lo5 = lo5 % modulus;
    if rev >= lo5 { rev - lo5 } else { rev + modulus - lo5 }
}

fn signed_mod(value: u64, modulus: u64) -> i128 {
    let value = value % modulus;
    if value > modulus / 2 { value as i128 - modulus as i128 } else { value as i128 }
}

fn mod_i128(value: i128, modulus: u64) -> u64 {
    let modulus = modulus as i128;
    let mut residue = value % modulus;
    if residue < 0 {
        residue += modulus;
    }
    residue as u64
}

fn mod_inverse(value: u64, modulus: u64) -> Option<u64> {
    if value == 0 {
        return None;
    }
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (modulus as i128, (value % modulus) as i128);
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    if r != 1 {
        return None;
    }
    Some(mod_i128(t, modulus))
}

/// The reachable sums of one alphabet choice per place, scaled by `lam`, lie in
/// `[neg, pos]`. Outside that, the residue is unreachable.
fn window_for(weights: &[[u64; 4]], base: usize, lam: u64, modulus: u64) -> Option<DualWindow> {
    let (window, _span) = window_span(weights, base, lam, modulus);
    window
}

fn window_span(weights: &[[u64; 4]], base: usize, lam: u64, modulus: u64) -> (Option<DualWindow>, u128) {
    if lam == 0 {
        return (None, u128::MAX);
    }
    let mut neg = 0i128;
    let mut pos = 0i128;
    for row in weights {
        let mut low = i128::MAX;
        let mut high = i128::MIN;
        for d in 0..base {
            let scaled = ((row[d] as u128 * lam as u128) % modulus as u128) as u64;
            let signed = signed_mod(scaled, modulus);
            low = low.min(signed);
            high = high.max(signed);
        }
        neg += low;
        pos += high;
    }
    let span = pos - neg;
    if span <= 0 {
        return (None, u128::MAX);
    }
    let span_u = span as u128;
    if span_u >= modulus as u128 {
        return (None, span_u);
    }
    (Some(DualWindow { lam: lam % modulus, neg_abs: mod_i128(-neg, modulus), span: span as u64 }), span_u)
}

fn window_keeps_sums(weights: &[[u64; 4]], base: usize, modulus: u64, window: DualWindow) -> bool {
    let level = DualLevel { k: 0, modulus, windows: vec![window] };
    let u = weights.len();
    let exhaustive = match base {
        2 => u <= 14,
        4 => u <= 7,
        _ => false,
    };
    if exhaustive {
        let mut digits = vec![0usize; u];
        loop {
            let mut sum = 0u64;
            for (place, &digit) in digits.iter().enumerate() {
                sum = ((sum as u128 + weights[place][digit] as u128) % modulus as u128) as u64;
            }
            if level.rejects(sum) {
                return false;
            }
            let mut carry = true;
            for digit in digits.iter_mut() {
                if !carry {
                    break;
                }
                *digit += 1;
                if *digit == base {
                    *digit = 0;
                } else {
                    carry = false;
                }
            }
            if carry {
                return true;
            }
        }
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..4_000 {
        state = state.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1);
        let mut sum = 0u64;
        let mut bits = state;
        for row in weights {
            let digit = (bits as usize) % base;
            bits >>= 2;
            sum = ((sum as u128 + row[digit] as u128) % modulus as u128) as u64;
        }
        if level.rejects(sum) {
            return false;
        }
    }
    true
}

fn dotf(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Gram-Schmidt coefficients and the squared lengths of the orthogonal vectors.
fn gram_schmidt(basis: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let n = basis.len();
    let mut mu = vec![vec![0.0; n]; n];
    let mut ortho = basis.to_vec();
    let mut norm2 = vec![0.0; n];
    for i in 0..n {
        for j in 0..i {
            let den = norm2[j];
            mu[i][j] = if den == 0.0 { 0.0 } else { dotf(&basis[i], &ortho[j]) / den };
            for col in 0..ortho[i].len() {
                ortho[i][col] -= mu[i][j] * ortho[j][col];
            }
        }
        norm2[i] = dotf(&ortho[i], &ortho[i]);
    }
    (mu, norm2)
}

/// Short multipliers for the place weights. Every λ comes from an integer
/// combination of Atrey's lattice, so a window built from it is sound.
fn lll_lambdas(gens: &[u64], modulus: u64) -> Vec<u64> {
    let u = gens.len();
    if u == 0 || u > 16 {
        return Vec::new();
    }
    let dim = u + 1;
    let mut basis = vec![vec![0.0; dim]; dim];
    basis[0][0] = 1.0;
    for j in 0..u {
        basis[0][j + 1] = gens[j] as f64;
        basis[j + 1][j + 1] = modulus as f64;
    }
    let delta = 0.75;
    let mut k = 1usize;
    let mut steps = 0usize;
    while k < dim && steps < dim * dim * 40 {
        steps += 1;
        let (mut mu, _) = gram_schmidt(&basis);
        for j in (0..k).rev() {
            let quot = mu[k][j].round();
            if quot != 0.0 {
                for col in 0..dim {
                    basis[k][col] -= quot * basis[j][col];
                }
                (mu, _) = gram_schmidt(&basis);
            }
        }
        let (mu, norm2) = gram_schmidt(&basis);
        let mu_k = mu[k][k - 1];
        if norm2[k] >= (delta - mu_k * mu_k) * norm2[k - 1] {
            k += 1;
        } else {
            basis.swap(k, k - 1);
            k = (k - 1).max(1);
        }
    }
    let mut lams = Vec::new();
    for row in &basis {
        let lam = mod_i128(row[0].round() as i128, modulus);
        if lam != 0 {
            lams.push(lam);
        }
    }
    lams
}

pub struct Tree {
    pub n: usize,
    /// Free digit places, which is also the tree's depth.
    pub f: usize,
    pub base: usize,
    pub alphabet: [u8; 4],
    pub dl: usize,
    /// Places `0..start` are fixed by the part number; the tree's own index
    /// counts the places from `start` on, and its nodes start at depth `start`.
    pub start: usize,
    /// The fixed places already rule out every number in this part.
    pub dead: bool,
    /// Alphabet value at each fixed place.
    prefix: Vec<u8>,
    pub count: u128,
    /// Index-range size of a node at each depth from `start`: `base^(f - k)`.
    /// Zero above `start`.
    pub size: Vec<u128>,
    /// The node at depth `start`, not yet tested there.
    root: State,
    /// The node at depth 0, before any fixed place: the length's own root.
    top: State,
    /// `w[k][d]`: what choosing alphabet value `d` at depth `k` adds.
    pub w: Vec<[Limbs; 4]>,
    pub lowc: Vec<[u128; 4]>,
    /// `r[k]`: the most the places still free at depth `k` can add.
    pub r: Vec<Limbs>,
    /// Significant limbs of `r[k]`, so a node adds only those.
    r_limbs: Vec<usize>,
    /// Low bits known exactly at depth `k`.
    pub kb: Vec<u32>,
    /// `pow_digit[t][d] = d * 10^t mod 2^128`.
    pub pow_digit: Vec<[u128; 10]>,
    /// `pow5_digit[t][d] = d * 10^t mod 5^27`, zero from `t = 27` on.
    pub pow5_digit: Vec<[u64; 10]>,
    /// Hex position (from the most significant digit) of each depth's place.
    pub place_pos: Vec<usize>,
    pub bookend_digit: u8,
    /// `cut_at[k]`: index into `cuts` of the layer at depth `k`.
    cut_at: Vec<Option<usize>>,
    pub cuts: Vec<Cut>,
    /// Free-place contribution residues mod 11 at each depth (bit `r` set if
    /// reachable). Empty when the mod-11 A/B cull is off.
    mod11_reach: Vec<u64>,
    /// Same for mod 7 (A/B cull).
    mod7_reach: Vec<u64>,
    /// Dual-lattice windows at depths that have one. Empty unless the A/B built them.
    duals: Vec<Option<DualLevel>>,
}

/// Bitset of sums of alphabet-weighted free places `k..f`, mod `modulus`.
fn free_reach_mod(w: &[[Limbs; 4]], base: usize, f: usize, modulus: u32) -> Vec<u64> {
    let modulus = modulus as u64;
    let mut reach = vec![0u64; f + 1];
    reach[f] = 1;
    for k in (0..f).rev() {
        let prev = reach[k + 1];
        let mut next = 0u64;
        for d in 0..base {
            let weight = limbs_mod(&w[k][d], modulus);
            for r in 0..modulus {
                if ((prev >> r) & 1) != 0 {
                    next |= 1u64 << ((r + weight) % modulus);
                }
            }
        }
        reach[k] = next;
    }
    reach
}

fn limbs_mod(x: &Limbs, modulus: u64) -> u64 {
    let mut acc = 0u64;
    for &limb in x.iter().rev() {
        acc = ((acc as u128 * BASE as u128 + limb as u128) % modulus as u128) as u64;
    }
    acc
}

fn limbs_u128_sat(x: &Limbs) -> u128 {
    let mut acc = 0u128;
    for &limb in x.iter().rev() {
        acc = acc.saturating_mul(BASE as u128).saturating_add(limb as u128);
    }
    acc
}

fn pow10_mod(exp: u32, modulus: u64) -> u64 {
    let mut acc = 1u64;
    for _ in 0..exp {
        acc = (acc * 10) % modulus;
    }
    acc
}

/// The 64 bits of a residue bitmap starting at bit `at`, with bit `m` wrapping
/// round to bit 0.
#[inline(always)]
fn bits_at(src: &[u64], m: u64, at: u64) -> u64 {
    let read = |q: u64| -> u64 {
        let (w, o) = ((q >> 6) as usize, q & 63);
        if o == 0 {
            src[w]
        } else {
            let high = src.get(w + 1).copied().unwrap_or(0);
            (src[w] >> o) | (high << (64 - o))
        }
    };
    if at + 64 <= m {
        return read(at);
    }
    let before_wrap = m - at;
    let low = read(at) & ((1u64 << before_wrap) - 1);
    low | (read(0) << before_wrap)
}

/// `OR` over `shifts` of the bitmap moved up by each shift, mod `m`: the
/// residues reachable once one more place, with those weights, is free.
fn or_shifted(src: &[u64], m: u64, shifts: &[u64], threads: usize) -> Vec<u64> {
    let words = src.len();
    let mut out = vec![0u64; words];
    let chunk = words.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        for (c, part) in out.chunks_mut(chunk).enumerate() {
            scope.spawn(move || {
                for (i, slot) in part.iter_mut().enumerate() {
                    let p = ((c * chunk + i) as u64) << 6;
                    let mut word = 0u64;
                    for &s in shifts {
                        word |= bits_at(src, m, (p + m - s % m) % m);
                    }
                    if p + 64 > m {
                        word &= (1u64 << (m - p)) - 1;
                    }
                    *slot = word;
                }
            });
        }
    });
    out
}

impl Tree {
    /// The whole length, or its first part when it has to be split.
    pub fn new(family: &Family, n: usize) -> Tree {
        Self::new_part(family, n, 0)
    }

    /// Part `part` of length `n` (see `part_count`).
    pub fn new_part(family: &Family, n: usize, part: u128) -> Tree {
        Self::with_prefix(family, n, part_depth(family.alphabet.len(), n), part)
    }

    /// The numbers whose first `start` free places spell `part` in the
    /// alphabet's base, most significant place first.
    pub fn with_prefix(family: &Family, n: usize, start: usize, part: u128) -> Tree {
        assert!(n >= 1);
        let f = (n - 1) / 2;
        let base = family.alphabet.len();
        let mut alphabet = [0u8; 4];
        alphabet[..base].copy_from_slice(family.alphabet);
        let max_dec = max_decimal_digits(n);
        let dl = decimal_limbs(n);
        assert!(
            max_dec <= MAX_DL * DIGITS_PER_LIMB as usize,
            "{n} hex digits is beyond the pruning search's decimal limbs"
        );

        let place_value = |d: u8, pos: usize| -> Limbs {
            let mut x = hex_place(d, n - 1 - pos, dl);
            let mirror = n - 1 - pos;
            if mirror != pos {
                add_into(&mut x, &hex_place(d, pos, dl), dl);
            }
            x
        };
        let low_value = |d: u8, pos: usize| -> u128 {
            let shift = |p: usize| -> u128 {
                let bits = 4 * (n - 1 - p);
                if bits >= 128 {
                    0
                } else {
                    (d as u128) << bits
                }
            };
            let mirror = n - 1 - pos;
            if mirror != pos {
                shift(pos).wrapping_add(shift(mirror))
            } else {
                shift(pos)
            }
        };

        let bookend = {
            let mut x = hex_place(family.digit, n - 1, dl);
            if n > 1 {
                add_into(&mut x, &hex_place(family.digit, 0, dl), dl);
            }
            x
        };
        let bookend_low = {
            let mut v = if 4 * (n - 1) < 128 {
                (family.digit as u128) << (4 * (n - 1))
            } else {
                0
            };
            if n > 1 {
                v = v.wrapping_add(family.digit as u128);
            }
            v
        };

        // Depth k fixes the place at hex position k + 1 from the most significant digit.
        let place_pos: Vec<usize> = (0..f).map(|k| k + 1).collect();
        let w: Vec<[Limbs; 4]> = place_pos
            .iter()
            .map(|&pos| {
                let mut row = [[0u64; MAX_DL]; 4];
                for (d, slot) in row.iter_mut().enumerate().take(base) {
                    *slot = place_value(alphabet[d], pos);
                }
                row
            })
            .collect();
        let lowc: Vec<[u128; 4]> = place_pos
            .iter()
            .map(|&pos| {
                let mut row = [0u128; 4];
                for (d, slot) in row.iter_mut().enumerate().take(base) {
                    *slot = low_value(alphabet[d], pos);
                }
                row
            })
            .collect();
        let mut r = vec![[0u64; MAX_DL]; f + 1];
        for k in (0..f).rev() {
            let mut next = r[k + 1];
            add_into(&mut next, &w[k][base - 1], dl);
            r[k] = next;
        }
        let kb: Vec<u32> = (0..=f)
            .map(|k| if k == f { 128 } else { (4 * (k as u32 + 1)).min(128) })
            .collect();
        let max_len = {
            let mut max = bookend;
            add_into(&mut max, &r[0], dl);
            dec_len(&max, dl) as usize
        };
        let mut pow_digit = vec![[0u128; 10]; max_len + 1];
        let mut power = 1u128;
        for row in pow_digit.iter_mut() {
            for (d, slot) in row.iter_mut().enumerate() {
                *slot = power.wrapping_mul(d as u128);
            }
            power = power.wrapping_mul(10);
        }
        let mut pow5_digit = vec![[0u64; 10]; max_len + 1];
        let mut power5 = 1u128;
        for row in pow5_digit.iter_mut().take(J5 as usize) {
            for (d, slot) in row.iter_mut().enumerate() {
                *slot = ((power5 * d as u128) % P5 as u128) as u64;
            }
            power5 = power5 * 10 % P5 as u128;
        }
        assert!(start <= f, "a part can't fix more places than {n} hex digits has");
        let mut size = vec![0u128; f + 1];
        size[f] = 1;
        for k in (start..f).rev() {
            size[k] = size[k + 1]
                .checked_mul(base as u128)
                .unwrap_or_else(|| panic!("{n} hex digits needs more than a 128-bit index per part"));
        }
        let prefix: Vec<u8> = (0..start)
            .map(|k| {
                let place = (base as u128).pow((start - 1 - k) as u32);
                ((part / place) % base as u128) as u8
            })
            .collect();
        assert!(
            (base as u128).checked_pow(start as u32).is_some_and(|parts| part < parts),
            "part {part} is past the parts of {n} hex digits"
        );
        let mut tree = Tree {
            n,
            f,
            base,
            alphabet,
            dl,
            start,
            dead: false,
            prefix: Vec::new(),
            count: size[start],
            size,
            root: State {
                lo: bookend,
                low: bookend_low,
                m: 0,
                rev: 0,
                rev5: 0,
            },
            top: State {
                lo: bookend,
                low: bookend_low,
                m: 0,
                rev: 0,
                rev5: 0,
            },
            w,
            lowc,
            r_limbs: r.iter().map(|limb| limb.iter().rposition(|l| *l != 0).map_or(1, |i| i + 1)).collect(),
            r,
            kb,
            pow_digit,
            pow5_digit,
            place_pos,
            bookend_digit: family.digit,
            cut_at: vec![None; f + 1],
            cuts: Vec::new(),
            mod11_reach: Vec::new(),
            mod7_reach: Vec::new(),
            duals: Vec::new(),
        };
        if crate::ab::cull_mod11() {
            tree.mod11_reach = free_reach_mod(&tree.w, tree.base, f, 11);
        }
        if crate::ab::cull_mod7() {
            tree.mod7_reach = free_reach_mod(&tree.w, tree.base, f, 7);
        }
        // Walk the fixed places with the same tests the full tree would make
        // on the way down; a part that fails one has nothing in it.
        let mut st = tree.root;
        for (k, &d) in prefix.iter().enumerate() {
            if !tree.dead && !tree.extend(k, &mut st) {
                tree.dead = true;
            }
            st = tree.child(k, &st, d as usize);
        }
        tree.root = st;
        tree.prefix = prefix;
        tree
    }

    /// Shift every candidate by a non-negative decimal offset `c`
    /// (represented as `offset_lo` in base-10^9 limbs and `offset_low = c mod 2^128`)
    /// so the tree searches `N + c` through the exact same pruning pipeline.
    /// Used by planted-solution checks (`--planted` and the unit tests).
    pub fn apply_offset(&mut self, offset_lo: &Limbs, offset_low: u128) {
        add_into(&mut self.top.lo, offset_lo, self.dl);
        self.top.low = self.top.low.wrapping_add(offset_low);
        let max_len = {
            let mut max = self.top.lo;
            add_into(&mut max, &self.r[0], self.dl);
            dec_len(&max, self.dl) as usize
        };
        while self.pow_digit.len() <= max_len {
            let t = self.pow_digit.len();
            let mut power = 1u128;
            for _ in 0..t {
                power = power.wrapping_mul(10);
            }
            let mut row = [0u128; 10];
            for (d, slot) in row.iter_mut().enumerate() {
                *slot = power.wrapping_mul(d as u128);
            }
            self.pow_digit.push(row);
            self.pow5_digit.push([0u64; 10]);
        }
        self.dead = false;
        let mut st = self.top;
        for (k, &d) in self.prefix.iter().enumerate() {
            if !self.dead && !self.extend(k, &mut st) {
                self.dead = true;
            }
            st = self.child(k, &st, d as usize);
        }
        self.root = st;
    }

    /// Build the cut layers `(j, free places)`, using up to `threads` threads.
    /// A layer with one more free place than an already built layer of the
    /// same `j` is that layer shifted by each alphabet value and OR-ed, which
    /// streams through the bitmap instead of writing every sum at random.
    pub fn build_cuts(&mut self, layers: &[(u32, usize)], threads: usize) {
        self.build_cuts_with(layers, threads, &|_, _, _, _| None);
    }

    /// `build_cuts`, with `bloom` asked first for each Bloom filter layer
    /// `(tree, j, u, shape)`: it may build the filter elsewhere, such as on
    /// a GPU, exactly as `bloom_bits` would. `None` builds it here instead.
    pub fn build_cuts_with(
        &mut self,
        layers: &[(u32, usize)],
        threads: usize,
        bloom: &dyn Fn(&Tree, u32, usize, BloomShape) -> Option<Vec<u64>>,
    ) {
        let mut order: Vec<usize> = (0..layers.len()).collect();
        order.sort_by_key(|&i| layers[i]);
        let mut built: Vec<Option<Vec<u64>>> = vec![None; layers.len()];
        for &i in &order {
            let (j, u) = layers[i];
            if u == 0 || u > self.f {
                continue;
            }
            // 5^j must divide one decimal limb's base, so the lowest limb
            // alone gives a number's residue.
            assert!(j <= DIGITS_PER_LIMB, "cut modulus 5^{j} is larger than one limb");
            if let Some(shape) = bloom_shape(j, u) {
                let elsewhere = bloom(self, j, u, shape).filter(|bits| bits.len() == shape.words(5u64.pow(j)));
                built[i] = Some(elsewhere.unwrap_or_else(|| self.bloom_bits(j, u, shape, threads)));
                continue;
            }
            let modulus = 5u64.pow(j);
            let from = (0..layers.len()).find(|&p| layers[p] == (j, u - 1) && built[p].is_some());
            built[i] = Some(match from {
                Some(p) => {
                    let place = self.f - u;
                    let shifts: Vec<u64> =
                        (0..self.base).map(|d| mod_p5(&self.w[place][d]) % modulus).collect();
                    or_shifted(built[p].as_ref().unwrap(), modulus, &shifts, threads)
                }
                None => {
                    // Past 13 free places the sums are billions of random
                    // writes; building at 13 and shifting up streams instead.
                    let base = u.min(BUILD_FROM_FREE);
                    let mut bits = self.reach_bits(j, base, threads);
                    for free in base + 1..=u {
                        let place = self.f - free;
                        let shifts: Vec<u64> =
                            (0..self.base).map(|d| mod_p5(&self.w[place][d]) % modulus).collect();
                        bits = or_shifted(&bits, modulus, &shifts, threads);
                    }
                    bits
                }
            });
        }
        let built = built.into_iter().map(|bits| bits.map(Arc::new)).collect();
        self.set_cuts(layers, built);
        if crate::ab::cull_dual() {
            self.build_dual();
        }
    }

    /// The bitmap built for each of `layers`, in that order.
    pub fn cut_bits(&self, layers: &[(u32, usize)]) -> Vec<Option<Arc<Vec<u64>>>> {
        layers
            .iter()
            .map(|&(j, u)| {
                let depth = self.f.checked_sub(u)?;
                self.cuts.iter().find(|cut| cut.depth == depth && cut.j == j).map(|cut| cut.bits.clone())
            })
            .collect()
    }

    /// Install already built bitmaps for `layers`. Two families with the same
    /// alphabet at the same length have identical bitmaps, since the free
    /// places' weights do not depend on the leading digit.
    pub fn set_cuts(&mut self, layers: &[(u32, usize)], built: Vec<Option<Arc<Vec<u64>>>>) {
        for (i, &(j, u)) in layers.iter().enumerate() {
            let Some(bits) = built.get(i).cloned().flatten() else {
                continue;
            };
            let depth = self.f - u;
            let modulus = 5u64.pow(j);
            self.cut_at[depth] = Some(self.cuts.len());
            self.cuts.push(Cut {
                depth,
                j,
                modulus,
                bits,
                parent_weight: self.parent_weights(depth, modulus),
                bloom: bloom_shape(j, u),
            });
        }
    }

    /// Dual-lattice windows for the free places under each depth, modulo 5^11.
    /// Any integer λ is sound; LLL and a few modular inverses only pick tight
    /// windows. A window that would reject a real digit combination is dropped.
    fn build_dual(&mut self) {
        // 5^17 is large enough that a short dual vector's digit box fits in one
        // interval for a handful of free places. 5^11 was just too small: the
        // tightest window ran about 4% past the modulus.
        const MODULUS: u64 = 762_939_453_125; // 5^17
        const K: u32 = 17;
        self.duals = vec![None; self.f + 1];
        for depth in self.start..self.f {
            let places: Vec<usize> = (depth..self.f).collect();
            let u = places.len();
            if !(4..=16).contains(&u) {
                continue;
            }
            let weights = self.place_weights(&places, MODULUS);
            let gens: Vec<u64> = weights.iter().map(|row| row[1..self.base].iter().copied().find(|v| *v != 0).unwrap_or(0)).collect();
            let mut lams = lll_lambdas(&gens, MODULUS);
            for (i, &step) in gens.iter().enumerate() {
                if let Some(inv) = mod_inverse(step, MODULUS) {
                    for s in 1..8u64 {
                        lams.push((inv * s) % MODULUS);
                    }
                }
                let _ = i;
            }
            lams.sort_unstable();
            lams.dedup();
            let mut windows = Vec::new();
            for lam in lams {
                let Some(window) = window_for(&weights, self.base, lam, MODULUS) else {
                    continue;
                };
                if !window_keeps_sums(&weights, self.base, MODULUS, window) {
                    continue;
                }
                windows.push(window);
                if windows.len() == 8 {
                    break;
                }
            }
            if !windows.is_empty() {
                self.duals[depth] = Some(DualLevel { k: K, modulus: MODULUS, windows });
            }
        }
    }

    fn place_weights(&self, places: &[usize], modulus: u64) -> Vec<[u64; 4]> {
        places
            .iter()
            .map(|&place| {
                let mut row = [0u64; 4];
                for d in 0..self.base {
                    row[d] = mod_p5(&self.w[place][d]) % modulus;
                }
                row
            })
            .collect()
    }

    /// Weight of each alphabet value at `depth - 1` mod `modulus`.
    fn parent_weights(&self, depth: usize, modulus: u64) -> [u64; 4] {
        let mut parent_weight = [0u64; 4];
        if depth > 0 {
            for (d, slot) in parent_weight.iter_mut().enumerate().take(self.base) {
                *slot = mod_p5(&self.w[depth - 1][d]) % modulus;
            }
        }
        parent_weight
    }

    /// Install a Bloom filter layer `(j, u)` of any shape, built by
    /// `bloom_bits`, in place of any layer already at its depth.
    #[cfg(test)]
    pub fn set_bloom_cut(&mut self, j: u32, u: usize, shape: BloomShape, bits: Arc<Vec<u64>>) {
        let depth = self.f - u;
        let modulus = 5u64.pow(j);
        let cut = Cut {
            depth,
            j,
            modulus,
            bits,
            parent_weight: self.parent_weights(depth, modulus),
            bloom: Some(shape),
        };
        match self.cut_at[depth] {
            Some(index) => self.cuts[index] = cut,
            None => {
                self.cut_at[depth] = Some(self.cuts.len());
                self.cuts.push(cut);
            }
        }
    }

    /// Bloom filter of every residue mod `5^j` the last `u` free places can
    /// add. Every sum is inserted, so no reachable residue is ever missing.
    /// Each thread fills one region at a time, from the sums that land in it,
    /// so its writes stay in a few MB instead of going all over the filter.
    pub fn bloom_bits(&self, j: u32, u: usize, shape: BloomShape, threads: usize) -> Vec<u64> {
        assert!(j <= DIGITS_PER_LIMB, "cut modulus 5^{j} is larger than one limb");
        assert!(u >= 2 && u <= self.f && (1..=6).contains(&shape.k) && (1..64).contains(&shape.shift));
        let modulus = 5u64.pow(j);
        let (a, mut b) = self.half_sums(j, u);
        b.sort_unstable();
        let mut words = vec![0u64; shape.words(modulus)];
        // SAFETY: a u64 is two u32s with no padding, and any bits are valid
        // either way. On a little-endian CPU 32-bit word `w` is the low (even
        // `w`) or high (odd) half of 64-bit word `w / 2`, as `Cut::probe` and
        // the GPU read them.
        let halves = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u32>(), words.len() * 2) };
        let regions: Vec<(usize, &mut [u32])> = halves
            .chunks_mut(shape.region_words as usize)
            .take(shape.regions(modulus))
            .enumerate()
            .collect();
        let queue = std::sync::Mutex::new(regions.into_iter());
        std::thread::scope(|scope| {
            for _ in 0..threads.max(1) {
                let (queue, a, b) = (&queue, &a, &b);
                scope.spawn(move || loop {
                    let next = queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).next();
                    let Some((region, slots)) = next else {
                        break;
                    };
                    let lo = (region as u64) << shape.shift;
                    let hi = ((region as u64 + 1) << shape.shift).min(modulus);
                    let mut add = |from: u64, to: u64, x: u64| {
                        let first = b.partition_point(|&y| y < from);
                        let last = b.partition_point(|&y| y < to);
                        for &y in &b[first..last] {
                            let t = x + y;
                            let t = if t >= modulus { t - modulus } else { t };
                            let (in_region, word, mask) = bloom_slot(t, shape);
                            debug_assert_eq!(in_region, region);
                            slots[word as usize] |= mask;
                        }
                    };
                    for &x in a {
                        // x + y lands in [lo, hi) either without wrapping
                        // round the modulus or with it.
                        if hi > x {
                            add(lo.saturating_sub(x), hi - x, x);
                        }
                        if lo < x {
                            add(lo + modulus - x, (hi + modulus - x).min(modulus), x);
                        }
                    }
                });
            }
        });
        words
    }

    /// The sums mod `5^j` of the first and of the second half of the last `u`
    /// free places: every sum of the `u` places is one from each.
    pub fn half_sums(&self, j: u32, u: usize) -> (Vec<u64>, Vec<u64>) {
        let depth = self.f - u;
        let modulus = 5u64.pow(j);
        let weights: Vec<[u64; 4]> = (depth..self.f)
            .map(|k| {
                let mut row = [0u64; 4];
                for (d, slot) in row.iter_mut().enumerate().take(self.base) {
                    *slot = mod_p5(&self.w[k][d]) % modulus;
                }
                row
            })
            .collect();
        let sums = |places: &[[u64; 4]]| -> Vec<u64> {
            let mut out = vec![0u64];
            for row in places {
                let mut next = Vec::with_capacity(out.len() * self.base);
                for &s in &out {
                    for &w in row.iter().take(self.base) {
                        let t = s + w;
                        next.push(if t >= modulus { t - modulus } else { t });
                    }
                }
                out = next;
            }
            out
        };
        let half = u / 2;
        (sums(&weights[..half]), sums(&weights[half..]))
    }

    /// Every residue mod `5^j` the last `u` free places can add, from the sums
    /// of two halves of those places.
    fn reach_bits(&self, j: u32, u: usize, threads: usize) -> Vec<u64> {
        use std::sync::atomic::{AtomicU64, Ordering};
        let modulus = 5u64.pow(j);
        let (a, b) = self.half_sums(j, u);
        let bits: Vec<AtomicU64> = (0..modulus.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        let threads = threads.clamp(1, a.len());
        std::thread::scope(|scope| {
            for part in a.chunks(a.len().div_ceil(threads)) {
                let (bits, b) = (&bits, &b);
                scope.spawn(move || {
                    for &x in part {
                        for &y in b {
                            let t = x + y;
                            let t = if t >= modulus { t - modulus } else { t };
                            bits[(t >> 6) as usize].fetch_or(1 << (t & 63), Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        bits.into_iter().map(AtomicU64::into_inner).collect()
    }

    /// Decimal length and first digit of the smallest and largest numbers.
    pub fn extremes(&self) -> ((u32, u8), (u32, u8)) {
        let first = |x: &Limbs| {
            let len = dec_len(x, self.dl);
            (len, digit(x, len - 1) as u8)
        };
        let mut max = self.root.lo;
        add_into(&mut max, &self.r[self.start], self.dl);
        (first(&self.root.lo), first(&max))
    }

    /// When every number under this node shares the same decimal length and the
    /// same second leading digit, returns that digit (for stronger job skips).
    pub fn shared_second_digit(&self) -> Option<u8> {
        let mut max = self.root.lo;
        add_into(&mut max, &self.r[self.start], self.dl);
        let min_len = dec_len(&self.root.lo, self.dl);
        let max_len = dec_len(&max, self.dl);
        if min_len != max_len || min_len < 2 {
            return None;
        }
        let a = digit(&self.root.lo, min_len - 2) as u8;
        let b = digit(&max, min_len - 2) as u8;
        (a == b).then_some(a)
    }

    /// Extend the node's known leading digits and run the suffix test. `false`
    /// means no number below the node can be a decimal palindrome.
    #[inline(always)]
    pub fn extend(&self, k: usize, st: &mut State) -> bool {
        let dl = self.dl;
        let len = dec_len(&st.lo, dl);
        // Add only the limbs `r` occupies, and stop when the carry dies.
        let mut hi = st.lo;
        let mut carry = 0u64;
        let mut last = 0usize;
        for i in 0..dl {
            if i >= self.r_limbs[k] && carry == 0 {
                break;
            }
            let add = if i < self.r_limbs[k] { self.r[k][i] } else { 0 };
            let sum = hi[i] + add + carry;
            if sum >= BASE {
                hi[i] = sum - BASE;
                carry = 1;
            } else {
                hi[i] = sum;
                carry = 0;
            }
            last = i;
        }
        if carry != 0 || dec_len(&hi, dl) != len {
            return true;
        }
        // Once `j` leading digits are known, later digits are 0 mod 5^j, so
        // the residue the bitmap tests cannot change. A miss needs none of
        // the decimal scan below.
        if self.five_adic_rejects(k, st.m, st.rev5, &st.lo, true) {
            return false;
        }
        // Digits above the limbs the addition touched are shared by every
        // number below the node, so they can be fixed without scanning.
        let known_from = (last as u32 + 1) * DIGITS_PER_LIMB;
        if known_from < len && len - known_from > st.m {
            let mut m = st.m;
            while len - m > known_from {
                let pos = len - 1 - m;
                let d = digit(&st.lo, pos);
                st.rev = st.rev.wrapping_add(self.pow_digit[m as usize][d]);
                let r5 = st.rev5 + self.pow5_digit[m as usize][d];
                st.rev5 = if r5 >= P5 { r5 - P5 } else { r5 };
                m += 1;
            }
            st.m = m;
        }
        let mut m = st.m;
        while m < len {
            let pos = len - 1 - m;
            let d = digit(&st.lo, pos);
            if d != digit(&hi, pos) {
                break;
            }
            st.rev = st.rev.wrapping_add(self.pow_digit[m as usize][d]);
            let r5 = st.rev5 + self.pow5_digit[m as usize][d];
            st.rev5 = if r5 >= P5 { r5 - P5 } else { r5 };
            m += 1;
        }
        st.m = m;
        let bits = m.min(self.kb[k]);
        if bits == 0 {
            return true;
        }
        let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
        if st.rev.wrapping_sub(st.low) & mask != 0 {
            return false;
        }
        if k == self.f {
            // The number is known exactly: the 5-adic half of the same test.
            let j = m.min(J5);
            let modulus = 5u64.pow(j);
            let n5 = mod_p5(&st.lo);
            return (st.rev5 + P5 - n5) % modulus == 0;
        }
        if !self.ab_culls_ok(k, len, st) {
            return false;
        }
        !self.five_adic_rejects(k, st.m, st.rev5, &st.lo, true)
    }

    /// Optional A/B culls (env-gated). Only reject when impossible; over-approx
    /// free contributions so we never drop a reachable residue by accident.
    #[inline(always)]
    fn ab_culls_ok(&self, k: usize, len: u32, st: &State) -> bool {
        if crate::ab::cull_mod11() {
            // Only when decimal length is unique under the free range (odd or even).
            let mut hi = st.lo;
            add_into(&mut hi, &self.r[k], self.dl);
            if dec_len(&hi, self.dl) == len {
                if len % 2 == 0 {
                    // Even-length decimal palindrome ⇒ N ≡ 0 (mod 11).
                    if let Some(&reach) = self.mod11_reach.get(k) {
                        let lo = limbs_mod(&st.lo, 11);
                        let mut ok = false;
                        for r in 0..11u64 {
                            if ((reach >> r) & 1) != 0 && (lo + r) % 11 == 0 {
                                ok = true;
                                break;
                            }
                        }
                        if !ok {
                            return false;
                        }
                    }
                } else if let Some(&reach) = self.mod11_reach.get(k) {
                    // Odd unique L: no single forced residue, but free digits must
                    // still be able to reach *some* residue (empty reach ⇒ dead).
                    if reach == 0 {
                        return false;
                    }
                }
            }
        }
        if crate::ab::cull_mod9() && st.m > 0 && 2 * st.m <= len {
            let mut s_known = 0u32;
            let mut rem = st.rev;
            for _ in 0..st.m {
                s_known += (rem % 10) as u32;
                rem /= 10;
            }
            let mid = len - 2 * st.m;
            let sum_lo = 2 * s_known;
            let sum_hi = sum_lo + 9 * mid;
            let mut needed = 0u16;
            for s in sum_lo..=sum_hi {
                needed |= 1 << (s % 9);
            }
            let nmod = limbs_mod(&st.lo, 9);
            let wmax = limbs_u128_sat(&self.r[k]);
            let mut reachable = 0u16;
            if wmax >= 8 {
                reachable = 0x1ff;
            } else {
                for add in 0..=wmax {
                    reachable |= 1 << ((nmod as u128 + add) % 9);
                }
            }
            if reachable & needed == 0 {
                return false;
            }
        }
        if crate::ab::cull_range5() && st.m > 0 {
            let wmax = limbs_u128_sat(&self.r[k]);
            let mut five = 1u64;
            let mut best_mod = None;
            for _ in 1..=st.m.min(12) {
                five = five.saturating_mul(5);
                if five as u128 > wmax.saturating_add(1) {
                    best_mod = Some(five);
                }
            }
            if let Some(modulus) = best_mod {
                let lo5 = limbs_mod(&st.lo, modulus);
                let need = st.rev5 % modulus;
                let mut ok = false;
                if wmax + 1 >= modulus as u128 {
                    ok = true;
                } else {
                    for add in 0..=wmax {
                        if (lo5 as u128 + add) % modulus as u128 == need as u128 {
                            ok = true;
                            break;
                        }
                    }
                }
                if !ok {
                    return false;
                }
            }
        }
        if crate::ab::cull_mod7() {
            if let Some(&reach) = self.mod7_reach.get(k) {
                if st.m > 0 && 2 * st.m >= len {
                    let mut ds = [0u8; 64];
                    let mut rem = st.rev;
                    for i in 0..st.m as usize {
                        ds[i] = (rem % 10) as u8;
                        rem /= 10;
                    }
                    let mut high = 0u128;
                    for i in 0..st.m as usize {
                        high = high * 10 + ds[i] as u128;
                    }
                    let shift = (len - st.m) as u32;
                    let pow = pow10_mod(shift, 7);
                    let need = ((high % 7) * pow as u128 + (st.rev % 7)) % 7;
                    let lo = limbs_mod(&st.lo, 7);
                    let mut ok = false;
                    for r in 0..7u64 {
                        if ((reach >> r) & 1) != 0 && u128::from((lo + r) % 7) == need {
                            ok = true;
                            break;
                        }
                    }
                    if !ok {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Bitmap or, when the A/B built them, dual-lattice window. `count` is the
    /// post-2-adic call: a cull is a node the suffix test kept and this rejects.
    fn five_adic_rejects(&self, k: usize, m: u32, rev5: u64, lo: &Limbs, count: bool) -> bool {
        let bitmap = self.cut_rejects(k, m, rev5, lo);
        let dual = self.dual_rejects(k, m, rev5, lo);
        if count && cull_stats_on() && (self.cut_at.get(k).is_some_and(|c| c.is_some()) || self.duals.get(k).is_some_and(|d| d.is_some())) {
            STAT_REACH.fetch_add(1, Ordering::Relaxed);
            if bitmap {
                STAT_BITMAP_CULL.fetch_add(1, Ordering::Relaxed);
            }
            if dual && !bitmap {
                STAT_DUAL_ONLY.fetch_add(1, Ordering::Relaxed);
            }
            if bitmap || dual {
                STAT_CULL.fetch_add(1, Ordering::Relaxed);
            }
        }
        bitmap || dual
    }

    fn dual_rejects(&self, k: usize, m: u32, rev5: u64, lo: &Limbs) -> bool {
        let Some(Some(level)) = self.duals.get(k) else {
            return false;
        };
        if m < level.k {
            return false;
        }
        let lo5 = mod_p5(lo) % level.modulus;
        level.rejects(target_mod(rev5, lo5, level.modulus))
    }

    /// `true` when the bitmap at depth `k` already rules this node out.
    /// Digits locked after the first `j` do not change the residue.
    #[inline(always)]
    fn cut_rejects(&self, k: usize, m: u32, rev5: u64, lo: &Limbs) -> bool {
        let Some(index) = self.cut_at[k] else {
            return false;
        };
        let cut = &self.cuts[index];
        if m < cut.j {
            return false;
        }
        !cut.contains(cut.target(rev5, lo[0] % cut.modulus))
    }

    /// `false` when depth `k + 1` has a bitmap and alphabet value `d` cannot
    /// hit it. The child is then not worth creating.
    #[inline(always)]
    fn child_reaches_cut(&self, k: usize, m: u32, rev5: u64, lo: &Limbs, d: usize) -> bool {
        let Some(index) = self.cut_at[k + 1] else {
            return true;
        };
        let cut = &self.cuts[index];
        if m < cut.j {
            return true;
        }
        let sum = lo[0] % cut.modulus + cut.parent_weight[d];
        let lo5 = if sum >= cut.modulus { sum - cut.modulus } else { sum };
        cut.contains(cut.target(rev5, lo5))
    }

    /// Which children pass `child_reaches_cut`, as a bit per alphabet value.
    /// All four bitmap words are requested before any is read, so their
    /// memory waits overlap; asking one sibling at a time, after the subtree
    /// of the one before, finds them long gone from the cache.
    #[inline(always)]
    fn children_mask(&self, k: usize, m: u32, rev5: u64, lo: &Limbs) -> u8 {
        let all = (1u8 << self.base) - 1;
        let Some(index) = self.cut_at[k + 1] else {
            return all;
        };
        let cut = &self.cuts[index];
        if m < cut.j {
            return all;
        }
        let lo5 = lo[0] % cut.modulus;
        let mut probes = [(0usize, 0u64); 4];
        for (d, probe) in probes.iter_mut().enumerate().take(self.base) {
            let sum = lo5 + cut.parent_weight[d];
            *probe = cut.probe(cut.target(rev5, if sum >= cut.modulus { sum - cut.modulus } else { sum }));
            cut.prefetch(probe.0);
        }
        let mut mask = 0;
        for (d, &probe) in probes.iter().enumerate().take(self.base) {
            mask |= u8::from(cut.holds(probe)) << d;
        }
        mask
    }

    #[inline(always)]
    fn child(&self, k: usize, st: &State, d: usize) -> State {
        let mut c = *st;
        if d != 0 {
            add_into(&mut c.lo, &self.w[k][d], self.dl);
            c.low = c.low.wrapping_add(self.lowc[k][d]);
        }
        c
    }

    /// The state at depth `k` on the path to index `index`, with every test on
    /// the way. `None` if some node on the path is dropped.
    pub fn state_at(&self, k: usize, index: u128) -> Option<State> {
        if self.dead {
            return None;
        }
        let mut st = self.root;
        for depth in self.start..k {
            if !self.extend(depth, &mut st) {
                return None;
            }
            let d = ((index / self.size[depth + 1]) % self.base as u128) as usize;
            st = self.child(depth, &st, d);
        }
        Some(st)
    }

    /// The first node of depth at most `unit_depth` that survives, inside
    /// `[a, b)`, clipped to it. Everything in `[a, start)` of the returned range
    /// is proven empty. `nodes` counts the nodes tested.
    pub fn first_unit(&self, a: u128, b: u128, unit_depth: usize, nodes: &mut u64) -> Option<(u128, u128)> {
        if self.dead {
            return None;
        }
        let unit_depth = unit_depth.clamp(self.start, self.f);
        self.first_unit_from(self.start, self.root, 0, a, b, unit_depth, nodes)
    }

    #[allow(clippy::too_many_arguments)]
    fn first_unit_from(
        &self,
        k: usize,
        st: State,
        prefix: u128,
        a: u128,
        b: u128,
        unit_depth: usize,
        nodes: &mut u64,
    ) -> Option<(u128, u128)> {
        let size = self.size[k];
        let start = prefix * size;
        let end = start + size;
        if end <= a || start >= b {
            return None;
        }
        let mut st = st;
        *nodes += 1;
        if !self.extend(k, &mut st) {
            return None;
        }
        if k == unit_depth {
            return Some((start.max(a), end.min(b)));
        }
        for d in 0..self.base {
            if !self.child_reaches_cut(k, st.m, st.rev5, &st.lo, d) {
                continue;
            }
            let child = self.child(k, &st, d);
            if let Some(unit) =
                self.first_unit_from(k + 1, child, prefix * self.base as u128 + d as u128, a, b, unit_depth, nodes)
            {
                return Some(unit);
            }
        }
        None
    }

    /// How far below the fixed prefix the suffix test still runs before a part
    /// counts as live. Past 16 fixed places the part numbers are too many to
    /// probe inside the run walk, so only the node at the part root is tested.
    /// An unsplit length (`start == 0`) is not probed: its search still counts
    /// the nodes that die in the first few levels.
    fn probe_depth(&self) -> usize {
        let extra = if (1..=16).contains(&self.start) { PART_PROBE } else { 0 };
        self.start.saturating_add(extra).min(self.f)
    }

    /// The part's own root, or the next few free levels, already fail the
    /// suffix test. The residue bitmaps cannot answer this: they cover only
    /// the last 13–16 places, and the places in between can reach every residue.
    pub fn dies_before_search(&self) -> bool {
        if self.dead || self.start == 0 {
            return false;
        }
        !Self::part_reaches(self, self.start, self.root, self.probe_depth())
    }

    /// `true` when some node at `depth` (or at `k` when `k >= depth`) survives
    /// the suffix test, starting from the state already reached at depth `k`.
    fn part_reaches(tree: &Tree, k: usize, mut st: State, depth: usize) -> bool {
        if !tree.extend(k, &mut st) {
            return false;
        }
        if k >= depth {
            return true;
        }
        (0..tree.base).any(|d| Self::part_reaches(tree, k + 1, tree.child(k, &st, d), depth))
    }

    /// Decimal length and first digit of the smallest and largest number in the
    /// part whose prefix ends at `st` (the state `next_live_part` holds there).
    pub fn part_bounds(&self, st: &State) -> ((u32, u8), (u32, u8)) {
        let first = |x: &Limbs| {
            let len = dec_len(x, self.dl);
            (len, digit(x, len - 1) as u8)
        };
        let mut max = st.lo;
        add_into(&mut max, &self.r[self.start], self.dl);
        (first(&st.lo), first(&max))
    }

    /// The shared second decimal digit of that part, when every number in it has one.
    pub fn part_second_digit(&self, st: &State) -> Option<u8> {
        let mut max = st.lo;
        add_into(&mut max, &self.r[self.start], self.dl);
        let min_len = dec_len(&st.lo, self.dl);
        let max_len = dec_len(&max, self.dl);
        if min_len != max_len || min_len < 2 {
            return None;
        }
        let a = digit(&st.lo, min_len - 2) as u8;
        let b = digit(&max, max_len - 2) as u8;
        (a == b).then_some(a)
    }

    /// Parts in `from..to` whose fixed places pass the suffix test. `keep` sees
    /// each such part's root state and drops the ones the caller rules out
    /// another way. One walk, not a tree per part.
    pub fn count_parts(&self, from: u128, to: u128, mut keep: impl FnMut(&State) -> bool) -> u128 {
        fn walk<F: FnMut(&State) -> bool>(
            tree: &Tree,
            k: usize,
            mut st: State,
            prefix: u128,
            from: u128,
            to: u128,
            keep: &mut F,
        ) -> u128 {
            let span = if k >= tree.start {
                1
            } else {
                (tree.base as u128).pow((tree.start - k) as u32)
            };
            if prefix >= to || prefix.saturating_add(1).saturating_mul(span) <= from {
                return 0;
            }
            if k == tree.start {
                let live = tree.start == 0 || Tree::part_reaches(tree, k, st, tree.probe_depth());
                return if live && prefix >= from && prefix < to && keep(&st) { 1 } else { 0 };
            }
            if !tree.extend(k, &mut st) {
                return 0;
            }
            (0..tree.base)
                .map(|d| walk(tree, k + 1, tree.child(k, &st, d), prefix * tree.base as u128 + d as u128, from, to, keep))
                .sum()
        }
        if from >= to {
            return 0;
        }
        walk(self, 0, self.top, 0, from, to, &mut keep)
    }

    /// The first part from `from` on whose fixed places pass the tests the
    /// full tree would make on the way down, or `None` if no later part does.
    /// Every part skipped over is ruled out. One walk over the fixed places
    /// instead of building a tree per part.
    pub fn next_live_part(&self, from: u128) -> Option<u128> {
        fn walk(tree: &Tree, k: usize, mut st: State, prefix: u128, from: u128) -> Option<u128> {
            let span = (tree.base as u128).pow((tree.start - k) as u32);
            if (prefix + 1) * span <= from {
                return None;
            }
            if k == tree.start {
                if tree.start == 0 || Tree::part_reaches(tree, k, st, tree.probe_depth()) {
                    return Some(prefix);
                }
                return None;
            }
            if !tree.extend(k, &mut st) {
                return None;
            }
            (0..tree.base).find_map(|d| walk(tree, k + 1, tree.child(k, &st, d), prefix * tree.base as u128 + d as u128, from))
        }
        walk(self, 0, self.top, 0, from)
    }

    /// Nodes that survive to `depth`, or `None` once there are more than
    /// `cap`. Searched without residue bitmaps, so it costs little when the
    /// tree dies out early and stops quickly when it does not.
    pub fn survivors_at(&self, depth: usize, cap: u64) -> Option<u64> {
        fn walk(tree: &Tree, k: usize, mut st: State, depth: usize, cap: u64, found: &mut u64) -> bool {
            if !tree.extend(k, &mut st) {
                return true;
            }
            if k == depth {
                *found += 1;
                return *found <= cap;
            }
            (0..tree.base).all(|d| walk(tree, k + 1, tree.child(k, &st, d), depth, cap, found))
        }
        if self.dead {
            return Some(0);
        }
        let mut found = 0;
        walk(self, self.start, self.root, depth.clamp(self.start, self.f), cap, &mut found).then_some(found)
    }

    /// The index ranges of the nodes that survive to `depth`, in index order,
    /// or `None` once there are more than `cap`.
    pub fn live_ranges(&self, depth: usize, cap: usize) -> Option<Vec<(u128, u128)>> {
        #[allow(clippy::too_many_arguments)]
        fn walk(tree: &Tree, k: usize, mut st: State, lo: u128, depth: usize, cap: usize, out: &mut Vec<(u128, u128)>) -> bool {
            if !tree.extend(k, &mut st) {
                return true;
            }
            if k == depth {
                out.push((lo, lo + tree.size[k]));
                return out.len() <= cap;
            }
            (0..tree.base).all(|d| {
                let child = tree.child(k, &st, d);
                walk(tree, k + 1, child, lo + d as u128 * tree.size[k + 1], depth, cap, out)
            })
        }
        let mut out = Vec::new();
        if self.dead {
            return Some(out);
        }
        walk(self, self.start, self.root, 0, depth.clamp(self.start, self.f), cap, &mut out).then_some(out)
    }

    /// Search `[a, b)` below the node at depth `k` holding index `a`. Returns
    /// `false` if `halt` stopped it early.
    pub fn search_range(&self, a: u128, b: u128, visit: &mut Visit<'_>) -> bool {
        // Start from the deepest node that contains the whole range.
        let mut k = self.start;
        while k < self.f && a / self.size[k + 1] == (b - 1) / self.size[k + 1] {
            k += 1;
        }
        let Some(st) = self.state_at(k, a) else {
            return true;
        };
        let prefix = a / self.size[k];
        self.explore(k, st, prefix, a, b, self.f, None, visit)
    }

    /// Add or remove alphabet value `d` at depth `k`. Digit 0 changes nothing.
    #[inline(always)]
    fn apply_digit(&self, st: &mut State, k: usize, d: usize, add: bool) {
        if d == 0 {
            return;
        }
        if add {
            add_into(&mut st.lo, &self.w[k][d], self.dl);
            st.low = st.low.wrapping_add(self.lowc[k][d]);
        } else {
            sub_into(&mut st.lo, &self.w[k][d], self.dl);
            st.low = st.low.wrapping_sub(self.lowc[k][d]);
        }
    }

    /// Depth-first search of the node at depth `k0` whose first index is
    /// `prefix * size[k0]`, keeping one node and undoing each digit instead of
    /// copying the state. `stop` is the depth at which nodes are handed to
    /// `emit` before being tested; `self.f` searches them to the leaves.
    fn explore(
        &self,
        k0: usize,
        mut st: State,
        prefix: u128,
        a: u128,
        b: u128,
        stop: usize,
        mut emit: Option<&mut dyn FnMut(&State, u128, u128)>,
        visit: &mut Visit<'_>,
    ) -> bool {
        let mut digit = [0u8; 128];
        let mut saved_m = [0u32; 128];
        let mut saved_rev = [0u128; 128];
        let mut saved_rev5 = [0u64; 128];
        // Children of each level's node that pass the next level's bitmap.
        let mut allowed = [0u8; 128];
        // Tests can ask for the old way, one sibling at a time, to compare.
        let lazy = cfg!(test) && std::env::var_os("PALSEARCH_LAZY_CHILDREN").is_some();
        let mut start_at = [0u128; 128];
        start_at[0] = prefix * self.size[k0];
        let mut level: isize = 0;
        let mut entering = true;
        loop {
            if entering {
                let level_u = level as usize;
                let k = k0 + level_u;
                let start = start_at[level_u];
                let end = start + self.size[k];
                if end <= a || start >= b {
                    entering = false;
                    continue;
                }
                if level > 0 {
                    st.m = saved_m[level_u - 1];
                    st.rev = saved_rev[level_u - 1];
                    st.rev5 = saved_rev5[level_u - 1];
                }
                if k == stop && stop < self.f {
                    if let Some(emit) = emit.as_mut() {
                        emit(&st, start, end);
                    }
                    entering = false;
                    continue;
                }
                visit.nodes += 1;
                if visit.nodes & 0x3FFF == 0 && (visit.halted)() {
                    return false;
                }
                let mut descend = false;
                if self.extend(k, &mut st) {
                    if k == self.f {
                        visit.leaves.push(start);
                        if is_palindrome(&st.lo, st.m) {
                            visit.hits.push(start);
                        }
                    } else {
                        saved_m[level_u] = st.m;
                        saved_rev[level_u] = st.rev;
                        saved_rev5[level_u] = st.rev5;
                        allowed[level_u] =
                            if lazy { u8::MAX } else { self.children_mask(k, st.m, st.rev5, &st.lo) };
                        // The node's children partition it, so one of them overlaps.
                        let mut d = 0usize;
                        while d < self.base {
                            let child = start + d as u128 * self.size[k + 1];
                            if child < b
                                && child + self.size[k + 1] > a
                                && (allowed[level_u] >> d) & 1 == 1
                                && (!lazy || self.child_reaches_cut(k, st.m, st.rev5, &st.lo, d))
                            {
                                digit[level_u] = d as u8;
                                self.apply_digit(&mut st, k, d, true);
                                start_at[level_u + 1] = child;
                                descend = true;
                                break;
                            }
                            d += 1;
                        }
                    }
                }
                if descend {
                    level += 1;
                    continue;
                }
                entering = false;
            }
            if level == 0 {
                break;
            }
            level -= 1;
            let level_u = level as usize;
            let k = k0 + level_u;
            let d = digit[level_u] as usize;
            if d != 0 {
                self.apply_digit(&mut st, k, d, false);
            }
            let mut next = d + 1;
            let mut found = false;
            while next < self.base {
                let child = start_at[level_u] + next as u128 * self.size[k + 1];
                if child < b
                    && child + self.size[k + 1] > a
                    && (allowed[level_u] >> next) & 1 == 1
                    && (!lazy || self.child_reaches_cut(k, saved_m[level_u], saved_rev5[level_u], &st.lo, next))
                {
                    digit[level_u] = next as u8;
                    self.apply_digit(&mut st, k, next, true);
                    start_at[level_u + 1] = child;
                    found = true;
                    break;
                }
                next += 1;
            }
            if found {
                level += 1;
                entering = true;
            }
        }
        true
    }

    /// Hex digits, most significant first, of the number at `index`.
    pub fn hex_digits(&self, index: u128) -> Vec<u8> {
        let mut digits = vec![0u8; self.n];
        digits[0] = self.bookend_digit;
        digits[self.n - 1] = self.bookend_digit;
        for k in 0..self.f {
            let d = if k < self.start {
                self.prefix[k] as usize
            } else {
                ((index / self.size[k + 1]) % self.base as u128) as usize
            };
            let pos = self.place_pos[k];
            digits[pos] = self.alphabet[d];
            digits[self.n - 1 - pos] = self.alphabet[d];
        }
        digits
    }

    /// Exact decimal value of the number at `index`.
    pub fn decimal(&self, index: u128) -> Limbs {
        let mut st = self.root;
        for k in self.start..self.f {
            let d = ((index / self.size[k + 1]) % self.base as u128) as usize;
            st = self.child(k, &st, d);
        }
        st.lo
    }

    /// `(hex, decimal)` strings of the number at `index`.
    pub fn strings(&self, index: u128) -> (String, String) {
        let hex: String = self
            .hex_digits(index)
            .iter()
            .map(|d| char::from_digit(*d as u32, 16).unwrap().to_ascii_uppercase())
            .collect();
        (hex, dec_string(&self.decimal(index), self.dl))
    }

    /// The leaf test by itself: the number at `index` is in the fingerprint if
    /// it agrees with its own decimal reverse mod `2^min(digits, 128)`.
    pub fn is_leaf_survivor(&self, index: u128) -> bool {
        self.leaf_check(index).is_some()
    }

    /// The full leaf test on one number: `None` if it fails, otherwise whether
    /// it is a decimal palindrome. Used to re-check every leaf the GPU returns.
    pub fn leaf_check(&self, index: u128) -> Option<bool> {
        let mut st = self.state_at(self.f, index)?;
        if !self.extend(self.f, &mut st) {
            return None;
        }
        Some(is_palindrome(&st.lo, st.m))
    }

    /// Walk `[a, b)` down to depth `depth` and collect the nodes there (not yet
    /// tested) as `(state, first index)`. Nodes that `[a, b)` only partly covers
    /// go to `partial` as clipped ranges instead. Returns `false` if halted.
    pub fn frontier(
        &self,
        a: u128,
        b: u128,
        depth: usize,
        items: &mut Vec<(State, u128)>,
        partial: &mut Vec<(u128, u128)>,
        visit: &mut Visit<'_>,
    ) -> bool {
        let depth = depth.clamp(self.start, self.f);
        let mut k = self.start;
        while k < depth && a / self.size[k + 1] == (b - 1) / self.size[k + 1] {
            k += 1;
        }
        let Some(st) = self.state_at(k, a) else {
            return true;
        };
        let prefix = a / self.size[k];
        self.frontier_walk(k, st, prefix, a, b, depth, items, partial, visit)
    }

    #[allow(clippy::too_many_arguments)]
    fn frontier_walk(
        &self,
        k: usize,
        st: State,
        prefix: u128,
        a: u128,
        b: u128,
        depth: usize,
        items: &mut Vec<(State, u128)>,
        partial: &mut Vec<(u128, u128)>,
        visit: &mut Visit<'_>,
    ) -> bool {
        let mut emit = |state: &State, start: u128, end: u128| {
            if start >= a && end <= b {
                items.push((*state, start));
            } else {
                partial.push((start.max(a), end.min(b)));
            }
        };
        self.explore(k, st, prefix, a, b, depth, Some(&mut emit), visit)
    }
}

/// What a search over a range found.
pub struct Visit<'a> {
    pub nodes: u64,
    /// Indices of the numbers that passed the leaf test (the fingerprint).
    pub leaves: Vec<u128>,
    /// Indices of decimal palindromes among them.
    pub hits: Vec<u128>,
    pub halted: &'a dyn Fn() -> bool,
}

impl<'a> Visit<'a> {
    pub fn new(halted: &'a dyn Fn() -> bool) -> Self {
        Self {
            nodes: 0,
            leaves: Vec::new(),
            hits: Vec::new(),
            halted,
        }
    }
}

/// Tests that need many small units set this; unit size never changes results.
#[cfg(test)]
pub static TEST_UNIT_LEVELS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Number of free places whose subtree a worker takes as one unit of work.
/// With the residue cuts a dense subtree 24 levels deep is a few hundred
/// thousand nodes at most, tens of milliseconds, which keeps claims (and the
/// queue lock) rare; sparse subtrees die out within a few levels, so a whole
/// sparse job is one small unit.
/// Whether workers may resize their units as a job runs. Not when a test
/// has fixed the unit size, or for `PALSEARCH_FIXED_UNITS` comparisons.
pub fn units_adapt() -> bool {
    #[cfg(test)]
    {
        if TEST_UNIT_LEVELS.load(std::sync::atomic::Ordering::Relaxed) > 0
            || std::env::var_os("PALSEARCH_FIXED_UNITS").is_some()
        {
            return false;
        }
    }
    true
}

pub fn unit_levels(tree: &Tree) -> usize {
    #[cfg(test)]
    {
        let levels = TEST_UNIT_LEVELS.load(std::sync::atomic::Ordering::Relaxed);
        if levels > 0 {
            return levels.min(tree.f);
        }
    }
    if tree.base == 2 {
        tree.f
    } else {
        24.min(tree.f)
    }
}

/// Construct a non-negative offset `c = P0 - N0` where `N0` is the base-2/16
/// palindrome at `digits` (length `f = (n - 1) / 2`, each in `0..base`) and
/// `P0 >= N0` is a decimal palindrome of the same decimal length.
/// Returns `(c_limbs, c_low, part, leaf_index_within_part)`.
pub fn plant_for_digits(
    family: usize,
    n: usize,
    start: usize,
    digits: &[u8],
) -> (Limbs, u128, u128, u128) {
    let fam = &FAMILIES[family];
    let base = fam.alphabet.len() as u128;
    let f = (n - 1) / 2;
    assert_eq!(digits.len(), f);
    let mut part = 0u128;
    for &d in &digits[..start] {
        part = part * base + d as u128;
    }
    let mut leaf_index = 0u128;
    for &d in &digits[start..] {
        leaf_index = leaf_index * base + d as u128;
    }
    let tree = Tree::with_prefix(fam, n, start, part);
    let n0_limbs = tree.decimal(leaf_index);
    let s = dec_string(&n0_limbs, tree.dl);
    let len = s.len();
    let half = (len + 1) / 2;
    let mut prefix_digits: Vec<u8> = s.bytes().take(half).map(|b| b - b'0').collect();
    let make_pal = |pref: &[u8]| -> String {
        let mut out = String::with_capacity(len);
        for &d in pref {
            out.push((b'0' + d) as char);
        }
        for &d in pref[..len - half].iter().rev() {
            out.push((b'0' + d) as char);
        }
        out
    };
    let mut p0_str = make_pal(&prefix_digits);
    if p0_str < s {
        let mut carry = 1u8;
        for d in prefix_digits.iter_mut().rev() {
            let sum = *d + carry;
            if sum >= 10 {
                *d = sum - 10;
                carry = 1;
            } else {
                *d = sum;
                carry = 0;
                break;
            }
        }
        assert_eq!(carry, 0, "planted prefix overflowed");
        p0_str = make_pal(&prefix_digits);
    }
    assert!(p0_str >= s);
    assert_eq!(p0_str.len(), len);
    let mut p0_limbs = [0u64; MAX_DL];
    let mut p0_low = 0u128;
    for b in p0_str.bytes() {
        let d = (b - b'0') as u64;
        p0_low = p0_low.wrapping_mul(10).wrapping_add(d as u128);
        let mut carry = d;
        for limb in p0_limbs.iter_mut().take(tree.dl) {
            let v = *limb * 10 + carry;
            *limb = v % BASE;
            carry = v / BASE;
        }
        assert_eq!(carry, 0);
    }
    let mut n0_low = 0u128;
    for b in s.bytes() {
        n0_low = n0_low.wrapping_mul(10).wrapping_add((b - b'0') as u128);
    }
    let mut c_limbs = [0u64; MAX_DL];
    let mut borrow = 0u64;
    for i in 0..tree.dl {
        let a = p0_limbs[i];
        let b = n0_limbs[i] + borrow;
        if a >= b {
            c_limbs[i] = a - b;
            borrow = 0;
        } else {
            c_limbs[i] = a + BASE - b;
            borrow = 1;
        }
    }
    assert_eq!(borrow, 0);
    let c_low = p0_low.wrapping_sub(n0_low);
    (c_limbs, c_low, part, leaf_index)
}

/// Plant known decimal palindromes across dense families and confirm the CPU
/// pruning pipeline finds every one. Exit code 0 on success.
pub fn run_planted(threads: usize) -> i32 {
    let never = || false;
    let lengths = [20usize, 40, 80, 100, 120, 142];
    let cut_threads = threads.max(1);
    let mut found = 0usize;
    let mut failed = false;
    println!(
        "Planted solutions (CPU): {} lengths × 4 dense families = {} cases.",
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
            let (c_limbs, c_low, part, leaf_index) = plant_for_digits(family, n, start, &digits);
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
            let a = leaf_index.saturating_sub(4096);
            let b = (leaf_index + 4096).min(tree.count);
            let mut visit = Visit::new(&never);
            tree.search_range(a, b, &mut visit);
            if visit.hits.contains(&leaf_index) {
                println!(
                    "PASS family {} n={n} leaf={leaf_index}",
                    FAMILIES[family].name
                );
                found += 1;
            } else {
                println!(
                    "FAIL family {} n={n} leaf={leaf_index}: planted solution missed",
                    FAMILIES[family].name
                );
                failed = true;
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

/// Confirm pruned search (bitmaps + Bloom) matches unpruned and brute-force
/// on small lengths. Exit code 0 on success.
pub fn run_weak_pal(threads: usize) -> i32 {
    let never = || false;
    let cut_threads = threads.max(1);
    let mut failed = false;
    println!("Weak-palindrome / pruned-vs-unpruned agreement:");
    for family in 2..6 {
        for n in [8usize, 10, 12, 14] {
            let base_tree = Tree::new(&FAMILIES[family], n);
            let mut cut_tree = Tree::new(&FAMILIES[family], n);
            let layers = default_cut_layers(&cut_tree, 64 << 20);
            cut_tree.build_cuts(&layers, cut_threads);

            let mut v_base = Visit::new(&never);
            let mut v_cut = Visit::new(&never);
            base_tree.search_range(0, base_tree.count, &mut v_base);
            cut_tree.search_range(0, cut_tree.count, &mut v_cut);
            if v_cut.hits != v_base.hits || v_cut.leaves != v_base.leaves {
                println!(
                    "FAIL family {} n={n}: pruned vs unpruned mismatch (hits {} vs {}, leaves {} vs {})",
                    FAMILIES[family].name,
                    v_cut.hits.len(),
                    v_base.hits.len(),
                    v_cut.leaves.len(),
                    v_base.leaves.len()
                );
                failed = true;
            } else {
                println!(
                    "PASS family {} n={n}: pruned matches unpruned ({} hits, {} leaves)",
                    FAMILIES[family].name,
                    v_cut.hits.len(),
                    v_cut.leaves.len()
                );
            }
        }
    }
    for family in 2..6 {
        for n in [12usize, 14] {
            let f = (n - 1) / 2;
            let digits: Vec<u8> = (0..f).map(|k| ((k + family) % 4) as u8).collect();
            let (c_limbs, c_low, _, leaf_index) = plant_for_digits(family, n, 0, &digits);
            let mut tree = Tree::new(&FAMILIES[family], n);
            let layers = default_cut_layers(&tree, 64 << 20);
            tree.build_cuts(&layers, cut_threads);
            tree.apply_offset(&c_limbs, c_low);

            let mut visit = Visit::new(&never);
            tree.search_range(0, tree.count, &mut visit);
            if !visit.hits.contains(&leaf_index) {
                println!(
                    "FAIL family {} n={n}: planted leaf {leaf_index} missed by pruned search",
                    FAMILIES[family].name
                );
                failed = true;
                continue;
            }
            let mut brute_hits = Vec::new();
            for idx in 0..tree.count {
                let val = tree.decimal(idx);
                let s = dec_string(&val, tree.dl);
                if s.bytes().eq(s.bytes().rev()) {
                    brute_hits.push(idx);
                }
            }
            if visit.hits != brute_hits {
                println!(
                    "FAIL family {} n={n}: pruned vs brute-force mismatch",
                    FAMILIES[family].name
                );
                failed = true;
            } else {
                println!(
                    "PASS family {} n={n}: pruned matches brute-force ({} hits, planted leaf {leaf_index})",
                    FAMILIES[family].name,
                    visit.hits.len()
                );
            }
        }
    }
    if failed {
        println!("Result: FAIL");
        1
    } else {
        println!("Result: PASS");
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::{Family, FAMILIES};

    #[test]
    fn dual_windows_keep_every_reachable_residue_and_the_same_leaves() {
        let mut plain = Tree::new(&FAMILIES[2], 36);
        plain.build_cuts(&[(8, 6)], 4);
        std::env::set_var("PALSEARCH_CULL_DUAL", "1");
        let mut with = Tree::new(&FAMILIES[2], 36);
        with.build_cuts(&[(8, 6)], 4);
        std::env::remove_var("PALSEARCH_CULL_DUAL");
        assert!(with.duals.iter().any(|level| level.is_some()), "no dual window was built");
        let mut base = Visit::new(&(|| false));
        let mut cand = Visit::new(&(|| false));
        plain.search_range(0, plain.count, &mut base);
        with.search_range(0, with.count, &mut cand);
        assert!(base.nodes > 0, "the slice searched nothing");
        assert_eq!(cand.leaves, base.leaves, "certificate dropped a real leaf");
        assert_eq!(cand.hits, base.hits);
    }

    /// Nodes, 5-adic culls and wall time on a fixed index range, baseline then certificate.
    /// `cargo test --release dual_cull_ab -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn dual_cull_ab() {
        println!("CULL_AB\tjob\tarm\tnodes\treach\tculls\tdual_only\tcull_rate\twall_s\tleaves");
        // Lengths the CPU can exhaust. 120 and 142 are the live band; 72 and 96
        // are the same families where a whole length still finishes.
        for (family, n, label) in [(2usize, 72usize, "5x72"), (5usize, 96usize, "Fx96"), (5usize, 120usize, "F120"), (4usize, 142usize, "9x142")] {
            let part = Tree::new_part(&FAMILIES[family], n, 0).next_live_part(0).unwrap_or(0);
            let layers = {
                let probe = Tree::new_part(&FAMILIES[family], n, part);
                let mut layers = default_cut_layers(&probe, 64 << 20);
                if layers.is_empty() {
                    layers = vec![(10, 8), (8, 6)];
                }
                layers
            };
            let mut baseline = Tree::new_part(&FAMILIES[family], n, part);
            baseline.build_cuts(&layers, 8);
            // A whole short length. A long length uses the first unit that reaches
            // 20 places above the leaves, so the slice still passes the 5-adic cuts
            // and both arms search the same indexes.
            let (start, end) = if n <= 72 {
                (0, baseline.count)
            } else {
                let mut walked = 0u64;
                let depth = baseline.f.saturating_sub(20).max(baseline.start);
                match baseline.first_unit(baseline.count / 2, baseline.count, depth, &mut walked) {
                    Some(range) => range,
                    None => {
                        println!("CULL_AB\t{label}\tskip\tno-live-unit");
                        continue;
                    }
                }
            };
            for dual in [false, true] {
                if dual {
                    std::env::set_var("PALSEARCH_CULL_DUAL", "1");
                } else {
                    std::env::remove_var("PALSEARCH_CULL_DUAL");
                }
                let mut tree = Tree::new_part(&FAMILIES[family], n, part);
                let built = std::time::Instant::now();
                tree.build_cuts(&layers, 8);
                let build = built.elapsed().as_secs_f64();
                reset_cull_stats();
                set_cull_stats(true);
                let started = std::time::Instant::now();
                let mut visit = Visit::new(&(|| false));
                tree.search_range(start, end, &mut visit);
                let wall = started.elapsed().as_secs_f64();
                set_cull_stats(false);
                let reach = STAT_REACH.load(Ordering::Relaxed);
                let culls = STAT_CULL.load(Ordering::Relaxed);
                let dual_only = STAT_DUAL_ONLY.load(Ordering::Relaxed);
                let rate = if visit.nodes == 0 { 0.0 } else { culls as f64 / visit.nodes as f64 };
                let mut digest = 0u64;
                for leaf in &visit.leaves {
                    digest = digest.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(*leaf as u64);
                }
                println!(
                    "CULL_AB\t{label}\t{}\t{}\t{reach}\t{culls}\t{dual_only}\t{rate:.4}\t{wall:.3}\t{digest:016x}\tbuild={build:.2}s\trange={start}..{end}",
                    if dual { "dual" } else { "base" },
                    visit.nodes
                );
            }
        }
        std::env::remove_var("PALSEARCH_CULL_DUAL");
    }

    /// Whole length n=140: every live part, full `0..count`, same wall budget both arms.
    /// `cargo test --release dual_cull_ab_140 -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn dual_cull_ab_140() {
        const N: usize = 140;
        const WALL_SEC: f64 = 90.0;
        println!("CULL_AB140\tjob\tarm\tnodes\treach\tculls\tdual_only\tcull_rate\twall_s\tleaves\tparts_done\tparts_live");
        for (family, label) in [(2usize, "5x140"), (5usize, "Fx140"), (4usize, "9x140")] {
            let probe = Tree::new_part(&FAMILIES[family], N, 0);
            let layers = {
                let part = probe.next_live_part(0).unwrap_or(0);
                let first = Tree::new_part(&FAMILIES[family], N, part);
                let mut layers = default_cut_layers(&first, 64 << 20);
                if layers.is_empty() {
                    layers = vec![(10, 8), (8, 6)];
                }
                layers
            };
            let mut live_parts = Vec::new();
            let mut from = 0u128;
            while let Some(part) = probe.next_live_part(from) {
                live_parts.push(part);
                from = part + 1;
            }
            for dual in [false, true] {
                if dual {
                    std::env::set_var("PALSEARCH_CULL_DUAL", "1");
                } else {
                    std::env::remove_var("PALSEARCH_CULL_DUAL");
                }
                reset_cull_stats();
                set_cull_stats(true);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(WALL_SEC);
                let halt = || std::time::Instant::now() >= deadline;
                let started = std::time::Instant::now();
                let mut nodes = 0u64;
                let mut leaf_digest = 0u64;
                let mut parts_done = 0u64;
                let mut halted = false;
                for &part in &live_parts {
                    if halt() {
                        halted = true;
                        break;
                    }
                    let mut tree = Tree::new_part(&FAMILIES[family], N, part);
                    tree.build_cuts(&layers, 8);
                    let mut visit = Visit::new(&halt);
                    let finished = tree.search_range(0, tree.count, &mut visit);
                    nodes += visit.nodes;
                    for leaf in &visit.leaves {
                        leaf_digest = leaf_digest
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(*leaf as u64);
                    }
                    if finished {
                        parts_done += 1;
                    } else {
                        halted = true;
                        break;
                    }
                }
                let wall = started.elapsed().as_secs_f64();
                set_cull_stats(false);
                let reach = STAT_REACH.load(Ordering::Relaxed);
                let culls = STAT_CULL.load(Ordering::Relaxed);
                let dual_only = STAT_DUAL_ONLY.load(Ordering::Relaxed);
                let rate = if nodes == 0 { 0.0 } else { culls as f64 / nodes as f64 };
                println!(
                    "CULL_AB140\t{label}\t{}\t{nodes}\t{reach}\t{culls}\t{dual_only}\t{rate:.4}\t{wall:.3}\t{leaf_digest:016x}\t{parts_done}\t{}\t{}",
                    if dual { "dual" } else { "base" },
                    live_parts.len(),
                    if halted { "halted" } else { "complete" },
                );
            }
        }
        std::env::remove_var("PALSEARCH_CULL_DUAL");
    }

    /// The number at `index`, built digit by digit: index digit 0 is the free
    /// place nearest the middle. Up to 32 hex digits.
    fn reference(family: &Family, n: usize, index: u128) -> (String, u128) {
        let f = (n - 1) / 2;
        let base = family.alphabet.len() as u128;
        let mut digits = vec![0u8; n];
        digits[0] = family.digit;
        digits[n - 1] = family.digit;
        let mut rest = index;
        for k in (0..f).rev() {
            let d = family.alphabet[(rest % base) as usize];
            rest /= base;
            digits[k + 1] = d;
            digits[n - 2 - k] = d;
        }
        let hex = digits.iter().map(|d| char::from_digit(*d as u32, 16).unwrap().to_ascii_uppercase()).collect();
        (hex, digits.iter().fold(0u128, |acc, &d| acc * 16 + d as u128))
    }

    fn is_decimal_palindrome(value: u128) -> bool {
        let text = value.to_string();
        text.chars().eq(text.chars().rev())
    }

    #[test]
    fn numbers_match_a_digit_by_digit_build() {
        for family in &FAMILIES {
            for n in 1..=20 {
                let tree = Tree::new(family, n);
                let step = (tree.count / 97).max(1);
                let mut index = 0u128;
                while index < tree.count {
                    let (expected_hex, value) = reference(family, n, index);
                    let (hex, decimal) = tree.strings(index);
                    assert_eq!(hex, expected_hex, "family {} n={n} index {index}", family.name);
                    assert_eq!(decimal, value.to_string());
                    let mut st = tree.root;
                    for k in 0..tree.f {
                        let d = ((index / tree.size[k + 1]) % tree.base as u128) as usize;
                        st = tree.child(k, &st, d);
                    }
                    assert_eq!(st.lo, tree.decimal(index));
                    assert_eq!(st.low, value);
                    index += step;
                }
            }
        }
    }

    /// Every decimal palindrome up to `n` hex digits survives, and the search
    /// finds exactly the brute-force set.
    #[test]
    fn the_tree_never_drops_a_palindrome_and_finds_them_all() {
        for family in &FAMILIES {
            for n in 1..=14 {
                let tree = Tree::new(family, n);
                let mut expected = Vec::new();
                let mut leaves_expected = Vec::new();
                for index in 0..tree.count {
                    if is_decimal_palindrome(reference(family, n, index).1) {
                        expected.push(index);
                    }
                    if tree.is_leaf_survivor(index) {
                        leaves_expected.push(index);
                    }
                }
                let halted = || false;
                let mut visit = Visit::new(&halted);
                assert!(tree.search_range(0, tree.count, &mut visit));
                assert_eq!(visit.hits, expected, "family {} n={n}", family.name);
                assert_eq!(visit.leaves, leaves_expected, "family {} n={n}", family.name);
                if n == 14 && family.alphabet.len() == 4 {
                    assert!(
                        (visit.nodes as u128) * 5 < tree.count,
                        "family {} n={n}: {} nodes for {} numbers",
                        family.name,
                        visit.nodes,
                        tree.count
                    );
                }
            }
        }
    }

    #[test]
    fn any_range_split_gives_the_same_leaves() {
        let tree = Tree::new(&FAMILIES[2], 31);
        let halted = || false;
        let mut whole = Visit::new(&halted);
        tree.search_range(0, tree.count, &mut whole);
        let mut state = 12345u64;
        let mut cuts = vec![0u128, tree.count];
        for _ in 0..40 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            cuts.push((state as u128 * 7919) % tree.count);
        }
        cuts.sort_unstable();
        cuts.dedup();
        let mut leaves = Vec::new();
        let mut hits = Vec::new();
        for pair in cuts.windows(2) {
            let mut visit = Visit::new(&halted);
            tree.search_range(pair[0], pair[1], &mut visit);
            leaves.extend(visit.leaves);
            hits.extend(visit.hits);
        }
        assert_eq!(leaves, whole.leaves);
        assert_eq!(hits, whole.hits);
    }

    #[test]
    fn units_cover_the_job_and_only_skip_empty_ranges() {
        for (family, n) in [(2usize, 33usize), (0, 61), (5, 40)] {
            let mut tree = Tree::new(&FAMILIES[family], n);
            if tree.base == 4 {
                tree.build_cuts(&[(6, 5)], 4);
            }
            let halted = || false;
            let mut whole = Visit::new(&halted);
            tree.search_range(0, tree.count, &mut whole);
            let depth = tree.f.saturating_sub(8);
            let mut a = 0u128;
            let mut leaves = Vec::new();
            let mut nodes = 0u64;
            let mut skipped = Vec::new();
            while a < tree.count {
                match tree.first_unit(a, tree.count, depth, &mut nodes) {
                    Some((start, end)) => {
                        assert!(start >= a && end > start);
                        if start > a {
                            skipped.push((a, start));
                        }
                        let mut visit = Visit::new(&halted);
                        tree.search_range(start, end, &mut visit);
                        leaves.extend(visit.leaves);
                        a = end;
                    }
                    None => {
                        skipped.push((a, tree.count));
                        a = tree.count;
                    }
                }
            }
            assert_eq!(leaves, whole.leaves);
            // Sample the skipped ranges: every number in them fails the leaf test.
            let mut state = 77u64;
            for (start, end) in skipped.iter().take(200) {
                for _ in 0..5 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let index = start + (state as u128) % (end - start);
                    assert!(!tree.is_leaf_survivor(index), "skipped {index} survives");
                }
            }
        }
    }

    fn search_all(tree: &Tree) -> Visit<'static> {
        static NEVER: fn() -> bool = || false;
        let mut visit = Visit::new(&NEVER);
        assert!(tree.search_range(0, tree.count, &mut visit));
        visit
    }

    #[test]
    #[ignore]
    fn live_parts_by_length() {
        for n in [129usize, 131, 135, 140, 150, 160, 200, 230] {
            for family in 2..6 {
                let probe = Tree::new_part(&FAMILIES[family], n, 0);
                let parts = (probe.base as u128).pow(probe.start as u32);
                let mut live = 0u64;
                let mut from = 0;
                while let Some(part) = probe.next_live_part(from) {
                    live += 1;
                    from = part + 1;
                    if live >= 1000 {
                        break;
                    }
                }
                println!("n={n} family {}: {live} live parts (capped at 1000) of {parts}", FAMILIES[family].name);
            }
        }
    }

    #[test]
    fn parts_split_the_tree_without_changing_what_it_finds() {
        for (family, n, start) in [(2usize, 30usize, 3usize), (5, 33, 2), (0, 41, 4), (3, 26, 5)] {
            let whole = Tree::new(&FAMILIES[family], n);
            let all = search_all(&whole);
            let parts = (whole.base as u128).pow(start as u32);
            let (mut leaves, mut hits) = (Vec::new(), Vec::new());
            let dead: Vec<bool> = (0..parts)
                .map(|part| {
                    let tree = Tree::with_prefix(&FAMILIES[family], n, start, part);
                    tree.dead || tree.dies_before_search()
                })
                .collect();
            let probe = Tree::with_prefix(&FAMILIES[family], n, start, 0);
            for from in 0..=parts {
                let expected = (from..parts).find(|&part| !dead[part as usize]);
                assert_eq!(probe.next_live_part(from), expected, "family {family} n={n} from part {from}");
            }
            for part in 0..parts {
                let tree = Tree::with_prefix(&FAMILIES[family], n, start, part);
                assert_eq!(tree.count * parts, whole.count);
                let offset = part * tree.count;
                for index in [0, tree.count / 3, tree.count - 1] {
                    assert_eq!(tree.strings(index), whole.strings(offset + index));
                }
                let found = search_all(&tree);
                assert!(!(tree.dead || tree.dies_before_search()) || found.leaves.is_empty());
                leaves.extend(found.leaves.iter().map(|index| offset + index));
                hits.extend(found.hits.iter().map(|index| offset + index));
                let mut nodes = 0;
                let mut a = 0;
                while let Some((from, to)) = tree.first_unit(a, tree.count, start + 2, &mut nodes) {
                    a = to;
                    assert!(from < to);
                }
            }
            assert_eq!(leaves, all.leaves, "family {family} n={n} split at {start}");
            assert_eq!(hits, all.hits, "family {family} n={n} split at {start}");
        }
    }

    #[test]
    fn the_iterative_walk_counts_every_node_once() {
        fn recurse(tree: &Tree, k: usize, mut st: State, start: u128, nodes: &mut u64) {
            *nodes += 1;
            if !tree.extend(k, &mut st) || k == tree.f {
                return;
            }
            for d in 0..tree.base {
                if !tree.child_reaches_cut(k, st.m, st.rev5, &st.lo, d) {
                    continue;
                }
                let child = tree.child(k, &st, d);
                recurse(tree, k + 1, child, start + d as u128 * tree.size[k + 1], nodes);
            }
        }
        let mut tree = Tree::new(&FAMILIES[2], 30);
        tree.build_cuts(&default_cut_layers(&tree, 1 << 30), 4);
        let mut recursive = 0u64;
        recurse(&tree, 0, tree.state_at(0, 0).unwrap(), 0, &mut recursive);
        let halted = || false;
        let mut visit = Visit::new(&halted);
        tree.search_range(0, tree.count, &mut visit);
        assert_eq!(visit.nodes, recursive);
    }

    #[test]
    fn shifted_bitmaps_equal_ones_built_from_scratch() {
        for (family, n, j) in [(2usize, 40usize, 8u32), (4, 33, 3), (0, 41, 6), (5, 60, 10)] {
            let mut tree = Tree::new(&FAMILIES[family], n);
            let layers: Vec<(u32, usize)> = (4..=9).map(|u| (j, u)).collect();
            tree.build_cuts(&layers, 3);
            for cut in &tree.cuts {
                let u = tree.f - cut.depth;
                assert_eq!(*cut.bits, *tree.reach_bits(j, u, 2), "family {family} n={n} 5^{j} with {u} free places");
            }
        }
        // A layer past `BUILD_FROM_FREE` with nothing below it to shift from
        // is built at 13 free places and shifted up.
        let mut tree = Tree::new(&FAMILIES[2], 70);
        tree.build_cuts(&[(9, 15)], 8);
        assert_eq!(*tree.cuts[0].bits, *tree.reach_bits(9, 15, 8));
    }

    #[test]
    fn cut_layers_never_change_the_leaves() {
        for (family, n, layers) in [
            (2usize, 14usize, vec![(3u32, 2usize), (4, 3)]),
            (3, 13, vec![(3, 2)]),
            (4, 28, vec![(5, 4), (7, 6), (9, 8)]),
            (5, 34, vec![(6, 5), (9, 8), (12, 11)]),
            (2, 41, vec![(9, 8), (12, 11)]),
        ] {
            let plain = Tree::new(&FAMILIES[family], n);
            let mut cut = Tree::new(&FAMILIES[family], n);
            cut.build_cuts(&layers, 8);
            assert_eq!(cut.cuts.len(), layers.len());
            let a = search_all(&plain);
            let b = search_all(&cut);
            assert_eq!(a.leaves, b.leaves, "family {} n={n}", FAMILIES[family].name);
            assert_eq!(a.hits, b.hits);
            assert!(b.nodes <= a.nodes);
            if n <= 14 {
                for index in 0..cut.count {
                    let palindrome = is_decimal_palindrome(reference(&FAMILIES[family], n, index).1);
                    assert!(!palindrome || b.hits.contains(&index));
                }
            }
        }
    }

    /// A Bloom filter may pass residues the free places can't reach, never
    /// fail one they can: every sum is checked, down to filters of a few
    /// words where nearly every bit is set and every word is shared.
    #[test]
    fn bloom_filters_hold_every_reachable_residue() {
        for (family, n, j, u, bytes, k) in [
            (2usize, 60usize, 18u32, 9usize, 1u64 << 18, 3u32),
            (5, 70, 18, 10, 4096, 2),
            (3, 64, 12, 8, 256, 4),
            (4, 61, 9, 7, 64, 1),
            (2, 80, 16, 11, 1 << 20, 6),
            (5, 120, 18, 12, 1 << 22, 3),
        ] {
            let tree = Tree::new(&FAMILIES[family], n);
            let modulus = 5u64.pow(j);
            let shape = BloomShape::new(modulus, bytes, k);
            let bits = tree.bloom_bits(j, u, shape, 4);
            assert_eq!(bits.len(), shape.words(modulus));
            let cut = Cut {
                depth: tree.f - u,
                j,
                modulus,
                bits: Arc::new(bits),
                parent_weight: [0; 4],
                bloom: Some(shape),
            };
            let (a, b) = tree.half_sums(j, u);
            let mut reachable = std::collections::HashSet::new();
            for &x in &a {
                for &y in &b {
                    let t = (x + y) % modulus;
                    assert!(cut.contains(t), "family {family} n={n} 5^{j} at {u} free places: {t} is reachable");
                    reachable.insert(t);
                }
            }
            // With 8 bits for each sum the filter must also turn most other
            // residues away.
            if bytes * 8 >= 8 * reachable.len() as u64 {
                let mut state = 1u64;
                let (mut tried, mut passed) = (0, 0);
                while tried < 100_000 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let t = (state >> 11) % modulus;
                    if !reachable.contains(&t) {
                        tried += 1;
                        passed += u32::from(cut.contains(t));
                    }
                }
                assert!(passed < tried / 4, "family {family} n={n}: {passed} of {tried} unreachable residues passed");
            }
        }
    }

    /// Bloom filter layers, built to every size from a few words up, prune
    /// nodes but never change the leaves or the palindromes found.
    #[test]
    fn bloom_layers_never_change_the_leaves() {
        let mut pruned = 0;
        for (family, n, layers, bytes) in [
            (2usize, 14usize, vec![(3u32, 2usize), (4, 3)], 8u64),
            (3, 13, vec![(3, 2)], 64),
            (4, 28, vec![(5, 4), (7, 6), (9, 8)], 32),
            (5, 34, vec![(6, 5), (9, 8), (12, 11)], 4096),
            (2, 41, vec![(9, 8), (12, 11), (16, 4)], 1 << 16),
            (4, 40, vec![(18, 3), (10, 9)], 1 << 20),
        ] {
            let plain = Tree::new(&FAMILIES[family], n);
            let mut cut = Tree::new(&FAMILIES[family], n);
            for &(j, u) in &layers {
                let shape = BloomShape::new(5u64.pow(j), bytes, 3);
                let bits = cut.bloom_bits(j, u, shape, 4);
                cut.set_bloom_cut(j, u, shape, Arc::new(bits));
            }
            assert_eq!(cut.cuts.len(), layers.len());
            let a = search_all(&plain);
            let b = search_all(&cut);
            let label = format!("family {} n={n} {bytes} bytes", FAMILIES[family].name);
            assert_eq!(a.leaves, b.leaves, "{label}");
            assert_eq!(a.hits, b.hits, "{label}");
            assert!(b.nodes <= a.nodes, "{label}");
            pruned += usize::from(b.nodes < a.nodes);
            if n <= 14 {
                for index in 0..cut.count {
                    let palindrome = is_decimal_palindrome(reference(&FAMILIES[family], n, index).1);
                    assert!(!palindrome || b.hits.contains(&index));
                }
            }
        }
        assert!(pruned >= 3, "the filters pruned in only {pruned} trees");
        // The default sizes, through `build_cuts`, for a layer past the bitmaps' 5^15.
        let plain = Tree::new(&FAMILIES[2], 41);
        let mut cut = Tree::new(&FAMILIES[2], 41);
        cut.build_cuts(&[(16, 4), (12, 11)], 4);
        assert!(cut.cuts[0].bloom.is_some() && cut.cuts[1].bloom.is_none());
        let (a, b) = (search_all(&plain), search_all(&cut));
        assert_eq!(a.leaves, b.leaves);
        assert!(b.nodes < a.nodes);
    }

    #[test]
    fn the_leaf_test_is_the_full_2_and_5_adic_suffix_test() {
        let tree = Tree::new(&FAMILIES[2], 13);
        for index in 0..tree.count {
            let decimal = tree.strings(index).1;
            let value: u128 = decimal.parse().unwrap();
            let reversed: u128 = decimal.chars().rev().collect::<String>().parse().unwrap();
            let len = decimal.len() as u32;
            let two = 1u128 << len.min(127);
            let five = 5u128.pow(len.min(J5));
            let expected = (value % two == reversed % two) && (value % five == reversed % five);
            assert_eq!(tree.is_leaf_survivor(index), expected, "{decimal}");
        }
    }

    /// Not a check: prints how the tree grows per level and how fast it runs.
    /// `cargo test --release tree_growth -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn tree_growth() {
        for (family, n) in [(2usize, 50usize), (2, 60), (2, 66), (5, 64), (2, 72), (2, 80), (3, 86), (0, 100), (1, 256)] {
            let mut tree = Tree::new(&FAMILIES[family], n);
            let layers = default_cut_layers(&tree, 1 << 30);
            let built = std::time::Instant::now();
            tree.build_cuts(&layers, 16);
            println!(
                "family {} n={n}: cuts {:?} built in {:.2}s, densities {:?}",
                FAMILIES[family].name,
                layers,
                built.elapsed().as_secs_f64(),
                tree.cuts.iter().map(|cut| format!("{:.4}", cut.density())).collect::<Vec<_>>()
            );
            let halted = || false;
            let mut visit = Visit::new(&halted);
            let started = std::time::Instant::now();
            tree.search_range(0, tree.count, &mut visit);
            let secs = started.elapsed().as_secs_f64();
            println!(
                "family {} n={n}: {} nodes ({:.3} per level), {} leaves, {} hits, {:.3}s, {:.3e} nodes/s",
                FAMILIES[family].name,
                visit.nodes,
                (visit.nodes as f64).powf(1.0 / tree.f.max(1) as f64),
                visit.leaves.len(),
                visit.hits.len(),
                secs,
                visit.nodes as f64 / secs.max(1e-9)
            );
        }
    }

    #[test]
    fn large_lengths_build_and_prune() {
        for (family, n) in [(0usize, 256usize), (1, 255), (2, 128), (5, 127)] {
            let tree = Tree::new(&FAMILIES[family], n);
            let ((min_len, _), (max_len, _)) = tree.extremes();
            assert!(min_len >= (n as u32 - 1) * 12 / 10 && max_len <= n as u32 * 13 / 10 + 1);
            let mut nodes = 0;
            let unit = tree.first_unit(0, tree.count, 6, &mut nodes);
            assert!(unit.is_some() || nodes > 0);
            let index = tree.count / 3;
            let (hex, decimal) = tree.strings(index);
            assert_eq!(hex.len(), n);
            assert_eq!(decimal.len() as u32, dec_len(&tree.decimal(index), tree.dl));
        }
    }

    #[test]
    fn planted_solutions_found_at_full_size() {
        assert_eq!(run_planted(1), 0);
    }

    #[test]
    fn weak_palindromes_pruned_matches_unpruned() {
        assert_eq!(run_weak_pal(1), 0);
    }
}
