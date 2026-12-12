//! Families 1 and 3, searched at every length on their own CPU threads.
//!
//! These families have two choices per free hex digit, while each tree level
//! adds about 1.2 bits of 2-adic constraint, so their pruning tree dies out
//! within a few levels at any length. A whole length is therefore one short
//! walk. There is no part split, no 5-adic residue table, and no GPU work.
//! The pruning tree in `prune` is for the four-choice families: it numbers
//! every candidate in 128 bits and keeps numbers in fixed limbs, which stops
//! at 256 hex digits. This search keeps numbers in limbs sized to the length,
//! tests every known low bit rather than the first 128, and never numbers
//! the candidates. The only test is the 2-adic suffix check; a leaf that
//! passes it is checked as a decimal palindrome in full.
//!
//! Up to `EXACT_MAX_HEX` digits the numbers are kept exactly. Past that, the
//! test only needs two things about the numbers below a node: their leading
//! decimal digits, and their low bits. The low bits come straight from the
//! chosen low hex digits. The leading digits come from `16^(n-1)` known to a
//! few hundred digits, with every rounding pushed outwards, so a digit is
//! only used when the lowest and highest possible values agree on it. Each
//! length then costs about the same however long it is, and there is no
//! limit on the length. If a branch ever needs more digits than that
//! precision gives, the length is redone with double the precision, and in
//! the end exactly.

use crate::search::FAMILIES;
use std::sync::Mutex;

/// Lengths up to here are searched with exact numbers.
pub const EXACT_MAX_HEX: usize = 2000;
/// Starting precision of the bounds, in base-10^18 limbs (432 digits).
const PRECISION_LIMBS: usize = 24;
/// Past this precision a length is searched exactly instead.
const MAX_PRECISION_LIMBS: usize = 384;

const BASE: u64 = 1_000_000_000_000_000_000;
const DIGITS: usize = 18;
const POW10: [u64; 19] = {
    let mut table = [1u64; 19];
    let mut i = 1;
    while i < 19 {
        table[i] = table[i - 1] * 10;
        i += 1;
    }
    table
};

/// A non-negative number in base-10^18 limbs, least significant first.
type Big = Vec<u64>;

fn mul_small(x: &mut Big, factor: u64) {
    let mut carry = 0u128;
    for limb in x.iter_mut() {
        let product = *limb as u128 * factor as u128 + carry;
        *limb = (product % BASE as u128) as u64;
        carry = product / BASE as u128;
    }
    while carry > 0 {
        x.push((carry % BASE as u128) as u64);
        carry /= BASE as u128;
    }
}

fn add_small(x: &mut Big, mut add: u64) {
    for limb in x.iter_mut() {
        if add == 0 {
            return;
        }
        let sum = *limb + add;
        *limb = sum % BASE;
        add = sum / BASE;
    }
    if add > 0 {
        x.push(add);
    }
}

fn add(a: &Big, b: &Big) -> Big {
    let mut out = Vec::with_capacity(a.len().max(b.len()) + 1);
    let mut carry = 0u64;
    for i in 0..a.len().max(b.len()) {
        let sum = a.get(i).copied().unwrap_or(0) + b.get(i).copied().unwrap_or(0) + carry;
        out.push(sum % BASE);
        carry = sum / BASE;
    }
    if carry > 0 {
        out.push(carry);
    }
    out
}

/// `a - b`, for `a >= b`.
fn sub(a: &Big, b: &Big) -> Big {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0u64;
    for i in 0..a.len() {
        let need = b.get(i).copied().unwrap_or(0) + borrow;
        if a[i] >= need {
            out.push(a[i] - need);
            borrow = 0;
        } else {
            out.push(a[i] + BASE - need);
            borrow = 1;
        }
    }
    debug_assert_eq!(borrow, 0, "subtraction went negative");
    trim(&mut out);
    out
}

fn div_small(x: &Big, divisor: u64) -> Big {
    let mut out = vec![0u64; x.len()];
    let mut rem = 0u128;
    for i in (0..x.len()).rev() {
        let cur = rem * BASE as u128 + x[i] as u128;
        out[i] = (cur / divisor as u128) as u64;
        rem = cur % divisor as u128;
    }
    trim(&mut out);
    out
}

fn trim(x: &mut Big) {
    while x.len() > 1 && *x.last().unwrap() == 0 {
        x.pop();
    }
}

fn dec_len(x: &Big) -> usize {
    let mut top = x.len();
    while top > 1 && x[top - 1] == 0 {
        top -= 1;
    }
    let limb = x[top - 1];
    let mut digits = 1;
    while digits < 19 && limb >= POW10[digits] {
        digits += 1;
    }
    (top - 1) * DIGITS + digits
}

/// Decimal digit at `pos`, counted from the least significant digit.
fn digit(x: &Big, pos: usize) -> u8 {
    let limb = x.get(pos / DIGITS).copied().unwrap_or(0);
    ((limb / POW10[pos % DIGITS]) % 10) as u8
}

fn to_decimal(x: &Big) -> String {
    let len = dec_len(x);
    (0..len).rev().map(|pos| char::from(b'0' + digit(x, pos))).collect()
}

/// `x mod 2^bits` as 64-bit words, from only the decimal digits below `bits`:
/// 10^bits is a multiple of 2^bits, so higher digits can't change the result.
fn mod_pow2(x: &Big, bits: usize) -> Vec<u64> {
    let words = bits.div_ceil(64);
    let mut acc = vec![0u64; words];
    let full = bits / DIGITS;
    let partial = bits % DIGITS;
    let mut low: Vec<u64> = x.iter().take(full).copied().collect();
    low.resize(full, 0);
    if partial > 0 {
        low.push(x.get(full).copied().unwrap_or(0) % POW10[partial]);
    }
    for &limb in low.iter().rev() {
        let mut carry = limb as u128;
        for word in acc.iter_mut() {
            let value = *word as u128 * BASE as u128 + carry;
            *word = value as u64;
            carry = value >> 64;
        }
    }
    if bits % 64 != 0 {
        let last = words - 1;
        acc[last] &= (1u64 << (bits % 64)) - 1;
    }
    acc
}

/// The decimal value of a hex string.
pub fn decimal_of_hex(hex: &str) -> Option<String> {
    let mut x: Big = vec![0];
    for c in hex.chars() {
        let d = c.to_digit(16)?;
        mul_small(&mut x, 16);
        add_small(&mut x, d as u64);
    }
    Some(to_decimal(&x))
}

/// `16^exp`, made from the nearest power already made: families 1 and 3 each
/// move up one length at a time, so the power they need is usually a step or
/// two from one asked for before.
fn pow16(exp: usize) -> Big {
    const KEPT: usize = 4;
    static MADE: Mutex<Vec<(usize, Big)>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let start = made
        .iter()
        .min_by_key(|(e, _)| e.abs_diff(exp))
        .filter(|(e, _)| e.abs_diff(exp) < exp)
        .map(|(e, x)| (*e, x.clone()));
    let (mut e, mut x) = start.unwrap_or((0, vec![1]));
    while e < exp {
        mul_small(&mut x, 16);
        e += 1;
    }
    while e > exp {
        x = div_small(&x, 16);
        e -= 1;
    }
    made.retain(|(e, _)| *e != exp);
    made.push((exp, x.clone()));
    if made.len() > KEPT {
        made.remove(0);
    }
    x
}

/// What one length's search found.
pub struct Outcome {
    pub nodes: u64,
    /// Leaves that passed the 2-adic test (and so had the full decimal check).
    pub leaves: u64,
    /// Wrapping sum of a hash of each such leaf's digits.
    pub digest: u64,
    /// `(leaf number, hex, decimal)` of each decimal palindrome, leaf numbers
    /// counting the passing leaves in search order.
    pub hits: Vec<(u128, String, String)>,
    /// Stopped by `halted` before the end; nothing it found counts.
    pub stopped: bool,
}

struct Tree {
    n: usize,
    f: usize,
    digit: u8,
    value: u64,
    /// `low[e] = 16^e`, as far as the search has gone down.
    low: Vec<Big>,
    /// `high[j] = 16^(n-1-j)`, likewise.
    high: Vec<Big>,
}

impl Tree {
    fn new(family: usize, n: usize) -> Tree {
        let info = &FAMILIES[family];
        Tree {
            n,
            f: (n - 1) / 2,
            digit: info.digit,
            value: info.alphabet[1] as u64,
            low: vec![vec![1]],
            high: vec![pow16(n - 1)],
        }
    }

    /// Make the powers depth `k`'s place and remaining range use: up to
    /// `16^(k+1)` and down to `16^(n-2-k)`.
    fn reach(&mut self, k: usize) {
        while self.low.len() <= k + 1 {
            let mut x = self.low.last().unwrap().clone();
            mul_small(&mut x, 16);
            self.low.push(x);
        }
        while self.high.len() <= k + 1 {
            let x = div_small(self.high.last().unwrap(), 16);
            self.high.push(x);
        }
    }

    fn root(&self) -> Big {
        let mut x = self.high[0].clone();
        if self.n > 1 {
            x = add(&x, &self.low[0]);
        }
        mul_small(&mut x, self.digit as u64);
        x
    }

    /// What setting the free place at depth `k` to the nonzero digit adds.
    /// Needs `reach(k)`.
    fn place(&self, k: usize) -> Big {
        let pos = k + 1;
        let mirror = self.n - 1 - pos;
        let mut x = if mirror == pos {
            self.low[pos].clone()
        } else {
            add(&self.low[pos], &self.high[k + 1])
        };
        mul_small(&mut x, self.value);
        x
    }

    /// The most the places still free at depth `k` can add: the nonzero digit
    /// at every exponent from k + 1 to n - 2 - k, which is
    /// v * (16^(n-1-k) - 16^(k+1)) / 15. Needs `reach(k)`.
    fn rest(&self, k: usize) -> Big {
        if k >= self.f {
            return vec![0];
        }
        let mut x = div_small(&sub(&self.high[k], &self.low[k + 1]), 15);
        mul_small(&mut x, self.value);
        x
    }

    /// The 2-adic suffix test at depth `k` (k places fixed): the leading decimal
    /// digits every number below shares, reversed, must match the known low bits.
    fn passes(&self, k: usize, lo: &Big) -> bool {
        let hi = add(lo, &self.rest(k));
        let len = dec_len(lo);
        if dec_len(&hi) != len {
            return true;
        }
        let mut shared = 0;
        while shared < len && digit(lo, len - 1 - shared) == digit(&hi, len - 1 - shared) {
            shared += 1;
        }
        let known_bits = if k == self.f { 4 * self.n } else { 4 * (k + 1) };
        let bits = shared.min(known_bits);
        if bits == 0 {
            return true;
        }
        // The reversed prefix, only as far as `bits` digits: higher ones are
        // multiples of 10^bits and vanish mod 2^bits.
        let mut rev: Big = vec![0; bits.div_ceil(DIGITS)];
        for i in 0..bits {
            rev[i / DIGITS] += digit(lo, len - 1 - i) as u64 * POW10[i % DIGITS];
        }
        mod_pow2(lo, bits) == mod_pow2(&rev, bits)
    }

    fn is_palindrome(x: &Big) -> bool {
        let len = dec_len(x);
        (0..len / 2).all(|i| digit(x, i) == digit(x, len - 1 - i))
    }

    fn hex(&self, path: &[u8]) -> String {
        let alphabet = [0u8, self.value as u8];
        let mut digits = vec![0u8; self.n];
        digits[0] = self.digit;
        digits[self.n - 1] = self.digit;
        for (k, &choice) in path.iter().enumerate() {
            let pos = k + 1;
            digits[pos] = alphabet[choice as usize];
            digits[self.n - 1 - pos] = alphabet[choice as usize];
        }
        digits.iter().map(|d| char::from_digit(*d as u32, 16).unwrap().to_ascii_uppercase()).collect()
    }
}

fn leaf_hash(path: &[u8]) -> u64 {
    let mut h = crate::search::mix64(path.len() as u64);
    for (k, &choice) in path.iter().enumerate() {
        if choice != 0 {
            h = crate::search::mix64(h ^ k as u64);
        }
    }
    h
}

/// Search every number of `family` at `n` hex digits.
pub fn search(family: usize, n: usize, halted: &dyn Fn() -> bool) -> Outcome {
    let mut tree = Tree::new(family, n);
    tree.reach(0);
    let mut out = Outcome {
        nodes: 1,
        leaves: 0,
        digest: 0,
        hits: Vec::new(),
        stopped: false,
    };
    let mut path = vec![0u8; tree.f];
    let leaf = |tree: &Tree, out: &mut Outcome, lo: &Big, path: &[u8]| {
        out.digest = out.digest.wrapping_add(leaf_hash(path));
        if Tree::is_palindrome(lo) {
            out.hits.push((out.leaves as u128, tree.hex(path), to_decimal(lo)));
        }
        out.leaves += 1;
    };
    let root = tree.root();
    if !tree.passes(0, &root) {
        return out;
    }
    if tree.f == 0 {
        leaf(&tree, &mut out, &root, &path);
        return out;
    }
    // Depth-first, one stack entry per fixed place: the value so far and the
    // next choice to try there.
    let mut values: Vec<Big> = vec![root];
    let mut next: Vec<u8> = vec![0];
    while let Some(k) = values.len().checked_sub(1) {
        if next[k] > 1 {
            values.pop();
            next.pop();
            continue;
        }
        let choice = next[k];
        next[k] += 1;
        tree.reach(k + 1);
        let child = if choice == 0 { values[k].clone() } else { add(&values[k], &tree.place(k)) };
        path[k] = choice;
        out.nodes += 1;
        if out.nodes & 0x3FF == 0 && halted() {
            out.stopped = true;
            return out;
        }
        if !tree.passes(k + 1, &child) {
            continue;
        }
        if k + 1 == tree.f {
            leaf(&tree, &mut out, &child, &path);
        } else {
            values.push(child);
            next.push(0);
        }
    }
    out
}

/// Search one length, exactly for short lengths and with bounds past
/// `EXACT_MAX_HEX`. `cache` carries `16^(n-1)` from one call to the next.
pub fn search_length(family: usize, n: usize, cache: &mut PowerCache, halted: &dyn Fn() -> bool) -> Outcome {
    if n <= EXACT_MAX_HEX {
        return search(family, n, halted);
    }
    let mut limbs = PRECISION_LIMBS;
    loop {
        let top = cache.get(n - 1, limbs);
        if let Some(out) = search_bounded(family, n, top, halted) {
            return out;
        }
        if limbs >= MAX_PRECISION_LIMBS {
            return search(family, n, halted);
        }
        limbs *= 2;
    }
}

fn mul_big(a: &Big, b: &Big) -> Big {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        if x == 0 {
            continue;
        }
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let cur = out[i + j] as u128 + x as u128 * y as u128 + carry;
            out[i + j] = (cur % BASE as u128) as u64;
            carry = cur / BASE as u128;
        }
        let mut at = i + b.len();
        while carry > 0 {
            let cur = out[at] as u128 + carry;
            out[at] = (cur % BASE as u128) as u64;
            carry = cur / BASE as u128;
            at += 1;
        }
    }
    trim(&mut out);
    out
}

/// `ceil(x / divisor)`.
fn div_small_up(x: &Big, divisor: u64) -> Big {
    let mut out = vec![0u64; x.len()];
    let mut rem = 0u128;
    for i in (0..x.len()).rev() {
        let cur = rem * BASE as u128 + x[i] as u128;
        out[i] = (cur / divisor as u128) as u64;
        rem = cur % divisor as u128;
    }
    trim(&mut out);
    if rem != 0 {
        add_small(&mut out, 1);
    }
    out
}

/// `16^e` known to lie in `[lo, hi] * 10^(18 * shift)`, both kept to at most
/// `limbs` limbs. Every rounding moves `lo` down and `hi` up.
#[derive(Clone)]
pub struct Power {
    e: usize,
    lo: Big,
    hi: Big,
    shift: usize,
    limbs: usize,
}

impl Power {
    fn one(limbs: usize) -> Power {
        Power {
            e: 0,
            lo: vec![1],
            hi: vec![1],
            shift: 0,
            limbs,
        }
    }

    /// Drop low limbs until `hi` fits, rounding `lo` down and `hi` up.
    fn normalize(&mut self) {
        while self.hi.len() > self.limbs {
            if self.lo.len() > 1 {
                self.lo.remove(0);
            } else {
                self.lo = vec![0];
            }
            let dropped = self.hi.remove(0);
            if dropped != 0 {
                add_small(&mut self.hi, 1);
            }
            self.shift += 1;
        }
    }

    fn times16(&mut self) {
        mul_small(&mut self.lo, 16);
        mul_small(&mut self.hi, 16);
        self.e += 1;
        self.normalize();
    }

    fn times(&self, other: &Power) -> Power {
        let mut out = Power {
            e: self.e + other.e,
            lo: mul_big(&self.lo, &other.lo),
            hi: mul_big(&self.hi, &other.hi),
            shift: self.shift + other.shift,
            limbs: self.limbs,
        };
        out.normalize();
        out
    }

    /// `16^e` by repeated squaring.
    fn of(e: usize, limbs: usize) -> Power {
        let mut result = Power::one(limbs);
        let mut square = Power::one(limbs);
        square.times16();
        let mut rest = e;
        while rest > 0 {
            if rest & 1 == 1 {
                result = result.times(&square);
            }
            rest >>= 1;
            if rest > 0 {
                square = square.times(&square);
            }
        }
        result
    }
}

/// The last `16^e` made, so the next length only needs a few steps up.
#[derive(Default)]
pub struct PowerCache {
    power: Option<Power>,
}

impl PowerCache {
    fn get(&mut self, e: usize, limbs: usize) -> &Power {
        let reusable = self
            .power
            .as_ref()
            .is_some_and(|power| power.limbs == limbs && power.e <= e && e - power.e <= 4096);
        if !reusable {
            self.power = Some(Power::of(e, limbs));
        }
        let power = self.power.as_mut().unwrap();
        while power.e < e {
            power.times16();
        }
        power
    }
}

/// The search with bounds on the leading digits instead of exact numbers.
/// `None` when the bounds can't decide some node, or a leaf is reached (which
/// needs the exact number); the caller then tries again more precisely.
///
/// At depth `k`, with the chosen places giving `A = a / 16^k` where
/// `a = D * 16^k + v * sum(c_j * 16^(k-j))`, every number below the node lies
/// between `16^(n-1) * A` and `16^(n-1) * (A + v / (15 * 16^k)) + 16^(k+1)`,
/// and its low `4(k+1)` bits are those of `D + v * sum(c_j * 16^j)`.
fn search_bounded(family: usize, n: usize, top: &Power, halted: &dyn Fn() -> bool) -> Option<Outcome> {
    let info = &FAMILIES[family];
    let lead = info.digit as u64;
    let value = info.alphabet[1] as u64;
    let f = (n - 1) / 2;
    let scale_digits = DIGITS * top.shift;
    let mut out = Outcome {
        nodes: 1,
        leaves: 0,
        digest: 0,
        hits: Vec::new(),
        stopped: false,
    };
    // `None`: the bounds can't tell. `Some(passes)` otherwise.
    let test = |k: usize, a: &Big, low: &[u64]| -> Option<bool> {
        // 16^(k+1) must stay below one unit of the scaled bounds.
        if scale_digits < (k + 1) * 1205 / 1000 + 2 {
            return None;
        }
        let mut lo = mul_big(&top.lo, a);
        let mut hi = mul_big(&top.hi, &add(&{
            let mut x = a.clone();
            mul_small(&mut x, 15);
            x
        }, &vec![value]));
        hi = div_small_up(&hi, 15);
        // Divide by 16^k a few powers at a time: 16^15 still fits one divisor,
        // and dividing in steps rounds exactly as dividing at once does.
        let mut left = k;
        while left > 0 {
            let step = left.min(15);
            let divisor = 16u64.pow(step as u32);
            lo = div_small(&lo, divisor);
            hi = div_small_up(&hi, divisor);
            left -= step;
        }
        add_small(&mut hi, 1);
        let len = dec_len(&lo);
        if dec_len(&hi) != len {
            return Some(true);
        }
        let mut shared = 0;
        while shared < len && digit(&lo, len - 1 - shared) == digit(&hi, len - 1 - shared) {
            shared += 1;
        }
        // Agreeing nearly to the last digit: more digits may be shared than
        // this precision can show.
        if shared + 20 >= len {
            return None;
        }
        let bits = shared.min(4 * (k + 1));
        if bits == 0 {
            return Some(true);
        }
        let mut rev: Big = vec![0; bits.div_ceil(DIGITS)];
        for i in 0..bits {
            rev[i / DIGITS] += digit(&lo, len - 1 - i) as u64 * POW10[i % DIGITS];
        }
        let want = mod_pow2(&rev, bits);
        let words = bits.div_ceil(64);
        let mut have: Vec<u64> = low.iter().take(words).copied().collect();
        have.resize(words, 0);
        if bits % 64 != 0 {
            have[words - 1] &= (1u64 << (bits % 64)) - 1;
        }
        Some(have == want)
    };
    let set_bits = |low: &mut Vec<u64>, at: usize, v: u64| {
        let (word, bit) = (at / 64, at % 64);
        if low.len() <= word + 1 {
            low.resize(word + 2, 0);
        }
        let wide = (v as u128) << bit;
        let mut carry = 0u128;
        for (i, part) in [wide as u64, (wide >> 64) as u64].into_iter().enumerate() {
            let sum = low[word + i] as u128 + part as u128 + carry;
            low[word + i] = sum as u64;
            carry = sum >> 64;
        }
        debug_assert_eq!(carry, 0);
    };
    let root_a: Big = vec![lead];
    let root_low: Vec<u64> = vec![lead];
    if !test(0, &root_a, &root_low)? {
        return Some(out);
    }
    if f == 0 {
        return None;
    }
    let mut stack: Vec<(Big, Vec<u64>)> = vec![(root_a, root_low)];
    let mut next: Vec<u8> = vec![0];
    while let Some(k) = stack.len().checked_sub(1) {
        if next[k] > 1 {
            stack.pop();
            next.pop();
            continue;
        }
        let choice = next[k];
        next[k] += 1;
        let (a, low) = &stack[k];
        let mut child_a = a.clone();
        mul_small(&mut child_a, 16);
        let mut child_low = low.clone();
        if choice == 1 {
            add_small(&mut child_a, value);
            set_bits(&mut child_low, 4 * (k + 1), value);
        }
        out.nodes += 1;
        if out.nodes & 0x3FF == 0 && halted() {
            out.stopped = true;
            return Some(out);
        }
        if !test(k + 1, &child_a, &child_low)? {
            continue;
        }
        if k + 1 == f {
            return None;
        }
        stack.push((child_a, child_low));
        next.push(0);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every number of the family at `n` hex digits, by brute force in u128.
    fn brute(family: usize, n: usize) -> Vec<String> {
        let info = &FAMILIES[family];
        let f = (n - 1) / 2;
        let mut found = Vec::new();
        for bits in 0u64..(1 << f) {
            let mut digits = vec![0u8; n];
            digits[0] = info.digit;
            digits[n - 1] = info.digit;
            for k in 0..f {
                let d = if bits >> k & 1 == 1 { info.alphabet[1] } else { 0 };
                digits[k + 1] = d;
                digits[n - 2 - k] = d;
            }
            let value = digits.iter().fold(0u128, |acc, &d| acc * 16 + d as u128);
            let decimal = value.to_string();
            if decimal.chars().eq(decimal.chars().rev()) {
                found.push(decimal);
            }
        }
        found.sort();
        found
    }

    #[test]
    fn the_long_search_finds_exactly_the_palindromes_brute_force_finds() {
        let never = || false;
        for family in 0..2 {
            for n in 1..=28 {
                let out = search(family, n, &never);
                let mut found: Vec<String> = out.hits.iter().map(|(_, _, decimal)| decimal.clone()).collect();
                found.sort();
                assert_eq!(found, brute(family, n), "family {} n={n}", FAMILIES[family].name);
                for (_, hex, decimal) in &out.hits {
                    assert_eq!(hex.len(), n);
                    assert_eq!(decimal_of_hex(hex).as_deref(), Some(decimal.as_str()));
                }
            }
        }
    }

    #[test]
    fn the_exact_search_matches_the_main_tree() {
        let never = || false;
        for family in 0..2 {
            for n in [29usize, 40, 57, 100, 200, 256] {
                let tree = crate::prune::Tree::new(&FAMILIES[family], n);
                let mut visit = crate::prune::Visit::new(&never);
                tree.search_range(0, tree.count, &mut visit);
                let main: Vec<String> = visit.hits.iter().map(|&index| tree.strings(index).1).collect();
                let long: Vec<String> = search(family, n, &never).hits.into_iter().map(|(_, _, decimal)| decimal).collect();
                assert_eq!(long, main, "family {} n={n}", FAMILIES[family].name);
            }
        }
    }

    #[test]
    fn power_bounds_hold_the_exact_power() {
        for e in [0usize, 1, 15, 16, 100, 777, 2049] {
            for limbs in [3usize, 24] {
                let exact = pow16(e);
                let bounds = [Power::of(e, limbs), {
                    let mut stepped = Power::of(e / 2, limbs);
                    while stepped.e < e {
                        stepped.times16();
                    }
                    stepped
                }];
                for power in bounds {
                    let scale = |x: &Big| {
                        let mut out = vec![0u64; power.shift];
                        out.extend_from_slice(x);
                        out
                    };
                    let (lo, hi) = (scale(&power.lo), scale(&power.hi));
                    let le = |a: &Big, b: &Big| {
                        let (mut a, mut b) = (a.clone(), b.clone());
                        trim(&mut a);
                        trim(&mut b);
                        a.len() < b.len() || (a.len() == b.len() && a.iter().rev().cmp(b.iter().rev()) != std::cmp::Ordering::Greater)
                    };
                    assert!(le(&lo, &exact) && le(&exact, &hi), "16^{e} at {limbs} limbs");
                }
            }
        }
    }

    #[test]
    fn the_bounded_search_agrees_with_the_exact_one() {
        let never = || false;
        for family in 0..2 {
            for n in (600..=2000).step_by(97) {
                let exact = search(family, n, &never);
                let mut cache = PowerCache::default();
                let top = cache.get(n - 1, PRECISION_LIMBS).clone();
                let bounded = search_bounded(family, n, &top, &never).expect("bounds decide every node");
                assert_eq!(bounded.leaves, exact.leaves, "family {} n={n}", FAMILIES[family].name);
                assert_eq!(bounded.hits.len(), exact.hits.len(), "family {} n={n}", FAMILIES[family].name);
                // Bounds can only lock fewer digits, never more.
                assert!(bounded.nodes >= exact.nodes, "family {} n={n}", FAMILIES[family].name);
            }
        }
    }

    #[test]
    fn decimal_of_hex_is_exact() {
        for value in [0u128, 1, 15, 16, 255, 0x525, 0xF060F, u64::MAX as u128, u128::MAX] {
            assert_eq!(decimal_of_hex(&format!("{value:X}")), Some(value.to_string()));
        }
    }

    #[test]
    fn huge_lengths_die_out_in_a_few_nodes() {
        let never = || false;
        let mut total = 0;
        for family in 0..2 {
            let mut cache = PowerCache::default();
            for n in [257usize, 1001, 2048, 100_000, 10_000_000, 2_000_000_001, 2_000_000_002, 1 << 40] {
                let out = search_length(family, n, &mut cache, &never);
                assert!(!out.stopped);
                assert!(out.nodes < 10_000, "family {} n={n}: {} nodes", FAMILIES[family].name, out.nodes);
                total += out.nodes;
            }
        }
        assert!(total > 0);
    }

    #[test]
    fn sparse_bounds_never_reject_exact_length_around_threshold() {
        let never = || false;
        for family in 0..2 {
            let mut cache = PowerCache::default();
            for n in [1998usize, 1999, 2000, 2001, 2002, 2050] {
                let exact = search(family, n, &never);
                let top = cache.get(n - 1, PRECISION_LIMBS).clone();
                let bounded = search_bounded(family, n, &top, &never).expect("bounds decide every node");
                assert_eq!(bounded.hits, exact.hits, "family {} n={n}", FAMILIES[family].name);
                assert_eq!(bounded.leaves, exact.leaves, "family {} n={n}", FAMILIES[family].name);
                assert!(bounded.nodes >= exact.nodes, "family {} n={n}", FAMILIES[family].name);
            }
        }
    }
}
