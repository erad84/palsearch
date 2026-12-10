// Pruning-tree search on the GPU, one tree level per dispatch: each invocation
// takes one node at depth `k`, runs the same 2-adic suffix test and residue-bitmap
// cuts as the CPU, and appends its children for depth k + 1. Leaves that pass
// the 2-adic test and the 5-adic test mod each layer's 5^j are returned; the
// CPU repeats the whole leaf test and the full decimal check, so the GPU can't
// invent a hit.
//
// The line below is replaced by the 32-bit or the 64-bit helper set at load time.

// Read-only, so the compiler can treat every parameter as fixed for the whole
// dispatch; what changes from level to level is in `level` instead.
@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> tables: array<u32>;
// Residue bitmaps, spread over several buffers because one buffer is limited
// to about 2 GB: the 5^14 tables need 2.3 GB and the 5^15 one 3.8 GB on its
// own. Each layer names its buffer; a table bigger than a buffer runs on
// through the buffers after it. The other bitmap buffers are declared at load
// time, as many as the GPU allows.
@group(0) @binding(2) var<storage, read> bitmap: array<u32>;
BITMAP_DECLS
@group(0) @binding(3) var<storage, read> input: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<u32>;
// [0] children written, [1] leaves found, [2] overflow, [3] node total low,
// [4] node total high, then (item, offset low, offset high) per leaf, then
// each depth's node count, for profiling.
@group(0) @binding(5) var<storage, read_write> counters: array<atomic<u32>>;
// Each level's dispatch size, node count and depth: [groups, 1, 1, nodes, k].
// `level` is this level's, the buffer its dispatch size was read from;
// `indirect` is the next level's, filled by `next_level`. A lane has two
// such buffers and the levels use them in turn.
@group(0) @binding(6) var<storage, read_write> indirect: array<u32>;
@group(0) @binding(12) var<storage, read> level: array<u32>;
// Each batch subtree's root, the first for subtree `params[P_ITEM_BASE]`:
// its number mod each layer's 5^j (`NLMAX` pairs of words), pre-packed `rev5`
// (`NLMAX` pairs of words), its low 128 bits (4 words) and its number
// (`params[P_DL]` limbs).
@group(0) @binding(13) var<storage, read> roots: array<u32>;

const BASE9: u32 = 1000000000u;
const DLMAX: u32 = DL_WORDS;
const NLMAX: u32 = 8u;

// params layout
const P_F: u32 = 0u;
const P_K: u32 = 1u;
const P_BASE: u32 = 2u;
const P_DL: u32 = 3u;
const P_COUNT: u32 = 4u;
const P_MAXLEAVES: u32 = 5u;
const P_STRIDE: u32 = 6u;
const P_NL: u32 = 7u;
const P_W: u32 = 8u;
const P_R: u32 = 9u;
const P_LOWC: u32 = 10u;
const P_POW2: u32 = 11u;
const P_KB: u32 = 12u;
const P_POW10: u32 = 13u;
const P_LAYERS: u32 = 14u;
const P_CAPACITY: u32 = 102u;
const P_OVERFLOW: u32 = 103u;
const P_ITEM_BASE: u32 = 104u;
const P_PATH: u32 = 105u;
const P_PATH_STRIDE: u32 = 106u;
const P_PATH5: u32 = 107u;
const P_PATH_GROUPS: u32 = 108u;
const P_D0: u32 = 1u;
const P_WIN0: u32 = 109u;
const P_NWIN: u32 = 110u;
const LEAD_DIGITS: u32 = 18u;

const L_DEPTH: u32 = 0u;
const L_J: u32 = 1u;
const L_MODLO: u32 = 2u;
const L_MODHI: u32 = 3u;
const L_POW5: u32 = 4u;
const L_C5: u32 = 5u;
const L_BITS: u32 = 6u;
const L_BUF: u32 = 7u;
const L_CHUNK: u32 = 8u;
const L_SHAPE: u32 = 9u;
const L_REGION: u32 = 10u;

var<private> lo: array<u32, DL_WORDS>;
var<private> hi: array<u32, DL_WORDS>;
// Carry out of the active limb window into the next limb (`lo_over`) and past it
// (`lo_over_c`). Zero when the window covers every limb.
var<private> lo_over: u32;
var<private> lo_over_c: u32;
var<private> hi_over: u32;
var<private> hi_over_c: u32;
var<private> low: vec4<u32>;
var<private> cur_m: u32;
var<private> cur_rev: vec4<u32>;
var<private> lead: vec2<u32>;
var<private> cur_item: u32;
var<private> cur_offset: vec2<u32>;

INT_HELPERS

fn layer(l: u32, field: u32) -> u32 {
    return params[P_LAYERS + l * 11u + field];
}

fn layer_mod(l: u32) -> vec2<u32> {
    return vec2<u32>(layer(l, L_MODLO), layer(l, L_MODHI));
}

fn pair(offset: u32) -> vec2<u32> {
    return vec2<u32>(tables[offset], tables[offset + 1u]);
}

fn quad(offset: u32) -> vec4<u32> {
    return vec4<u32>(tables[offset], tables[offset + 1u], tables[offset + 2u], tables[offset + 3u]);
}

fn dec_len(x: ptr<private, array<u32, DL_WORDS>>) -> u32 {
    var top = params[P_DL];
    loop {
        if top <= 1u || (*x)[top - 1u] != 0u {
            break;
        }
        top -= 1u;
    }
    let limb = (*x)[top - 1u];
    var digits = 1u;
    loop {
        if digits >= 10u || limb < tables[params[P_POW10] + digits] {
            break;
        }
        digits += 1u;
    }
    return (top - 1u) * 9u + digits;
}

fn digit(x: ptr<private, array<u32, DL_WORDS>>, pos: u32) -> u32 {
    return ((*x)[pos / 9u] / tables[params[P_POW10] + pos % 9u]) % 10u;
}

fn apply(k: u32, d: u32) {
    let dl = params[P_DL];
    add_row(params[P_W] + (k * 4u + d) * dl);
    low = add128(low, quad(params[P_LOWC] + (k * 4u + d) * 4u));
}

fn set_lead_digit(i: u32, d: u32) {
    if i < 9u {
        lead.x += d * tables[params[P_POW10] + i];
    } else if i < LEAD_DIGITS {
        lead.y += d * tables[params[P_POW10] + i - 9u];
    }
}

fn root_at() -> u32 {
    // low 128 (4) + decimal length/top limb (1) + the number.
    return (cur_item - params[P_ITEM_BASE]) * (4u * NLMAX + 5u + params[P_DL]);
}

fn root_limb_base() -> u32 {
    return root_at() + 4u * NLMAX + 5u;
}

fn root_meta() -> u32 {
    return roots[root_at() + 4u * NLMAX + 4u];
}

fn add_row(row: u32) {
    let win0 = params[P_WIN0];
    let n = params[P_NWIN];
    let dl = params[P_DL];
    var carry = 0u;
    for (var i = 0u; i < DLMAX; i++) {
        if i >= n {
            break;
        }
        let abs = win0 + i;
        var add = 0u;
        if abs < dl {
            add = tables[row + abs];
        }
        var s = lo[i] + add + carry;
        if s >= BASE9 {
            s -= BASE9;
            carry = 1u;
        } else {
            carry = 0u;
        }
        lo[i] = s;
    }
    let extra_at = win0 + n;
    var extra = 0u;
    if extra_at < dl {
        extra = tables[row + extra_at];
    }
    var top = extra + lo_over + carry;
    var c = lo_over_c;
    loop {
        if top < BASE9 {
            break;
        }
        top -= BASE9;
        c += 1u;
    }
    lo_over = top;
    lo_over_c = c;
}

fn limb_bits(use_hi: bool, abs: u32) -> u32 {
    let win0 = params[P_WIN0];
    let n = params[P_NWIN];
    let dl = params[P_DL];
    if abs >= win0 && abs < win0 + n {
        return select(lo[abs - win0], hi[abs - win0], use_hi);
    }
    if abs >= dl {
        return 0u;
    }
    let above = win0 + n;
    if abs < above {
        return roots[root_limb_base() + abs];
    }
    var carry = select(lo_over_c, hi_over_c, use_hi);
    var add = select(lo_over, hi_over, use_hi);
    var limb = above;
    var s = roots[root_limb_base() + limb] + add;
    loop {
        if s < BASE9 {
            break;
        }
        s -= BASE9;
        carry += 1u;
    }
    if abs == limb {
        return s;
    }
    limb += 1u;
    loop {
        if limb > abs {
            break;
        }
        s = roots[root_limb_base() + limb] + carry;
        carry = 0u;
        loop {
            if s < BASE9 {
                break;
            }
            s -= BASE9;
            carry += 1u;
        }
        if limb == abs {
            return s;
        }
        if carry == 0u {
            return roots[root_limb_base() + abs];
        }
        limb += 1u;
    }
    return 0u;
}

fn dec_len_of(use_hi: bool) -> u32 {
    let win_end = params[P_WIN0] + params[P_NWIN];
    var carry_live = false;
    if use_hi {
        carry_live = hi_over != 0u || hi_over_c != 0u;
    } else {
        carry_live = lo_over != 0u || lo_over_c != 0u;
    }
    let info = root_meta();
    if !carry_live && (info >> 16u) >= win_end {
        return info & 0xffffu;
    }
    let dl = params[P_DL];
    var top = dl;
    loop {
        if top <= 1u || limb_bits(use_hi, top - 1u) != 0u {
            break;
        }
        top -= 1u;
    }
    let limb = limb_bits(use_hi, top - 1u);
    var digits = 1u;
    loop {
        if digits >= 10u || limb < tables[params[P_POW10] + digits] {
            break;
        }
        digits += 1u;
    }
    return (top - 1u) * 9u + digits;
}

fn digit_of(use_hi: bool, pos: u32) -> u32 {
    let limb = limb_bits(use_hi, pos / 9u);
    return (limb / tables[params[P_POW10] + pos % 9u]) % 10u;
}

fn rev5_of_lead(l: u32, m: u32, ld: vec2<u32>) -> vec2<u32> {
    let rat = root_at() + 2u * NLMAX + 2u * l;
    let r_pre = vec2<u32>(roots[rat], roots[rat + 1u]);
    if r_pre.y != 0xffffffffu {
        return r_pre;
    }
    let modulus = layer_mod(l);
    let count = min(m, layer(l, L_J));
    let base = layer(l, L_POW5);
    var r = vec2<u32>(0u, 0u);
    var digits = ld.x;
    for (var i = 0u; i < LEAD_DIGITS; i++) {
        if i >= count {
            break;
        }
        if i == 9u {
            digits = ld.y;
        }
        r = addmod(r, pair(base + (i * 10u + digits % 10u) * 2u), modulus);
        digits = digits / 10u;
    }
    return r;
}

fn rev5_of(l: u32, m: u32) -> vec2<u32> {
    return rev5_of_lead(l, m, lead);
}

fn path_digit(k: u32, kk: u32) -> u32 {
    let shift = 2u * (k - 1u - kk);
    if shift < 32u {
        return (cur_offset.x >> shift) & 3u;
    }
    return (cur_offset.y >> (shift - 32u)) & 3u;
}

fn offset_bits(shift: u32, width: u32) -> u32 {
    let mask = select(0xffffffffu, (1u << width) - 1u, width < 32u);
    if shift < 32u {
        if shift + width <= 32u {
            return (cur_offset.x >> shift) & mask;
        }
        let low_part = cur_offset.x >> shift;
        let high_part = cur_offset.y << (32u - shift);
        return (low_part | high_part) & mask;
    }
    return (cur_offset.y >> (shift - 32u)) & mask;
}

fn apply_path_code(g: u32, code: u32) {
    let dl = params[P_DL];
    let stride = params[P_PATH_STRIDE];
    let at = params[P_PATH] + (g * 256u + code) * stride;
    add_row(at);
    low = add128(low, vec4<u32>(tables[at + dl], tables[at + dl + 1u], tables[at + dl + 2u], tables[at + dl + 3u]));
}

fn rebuild(k: u32) {
    let dl = params[P_DL];
    let win0 = params[P_WIN0];
    let n = params[P_NWIN];
    let at = root_at() + 4u * NLMAX;
    low = vec4<u32>(roots[at], roots[at + 1u], roots[at + 2u], roots[at + 3u]);
    lo_over = 0u;
    lo_over_c = 0u;
    hi_over = 0u;
    hi_over_c = 0u;
    let limb_base = at + 5u;
    for (var i = 0u; i < DLMAX; i++) {
        if i >= n {
            break;
        }
        let abs = win0 + i;
        lo[i] = select(0u, roots[limb_base + abs], abs < dl);
    }
    let d0 = params[P_D0];
    let path_len = k - d0;
    if path_len == 0u {
        return;
    }
    if params[P_PATH_GROUPS] == 0u {
        for (var kk = d0; kk < k; kk++) {
            let d = path_digit(k, kk);
            if d != 0u {
                apply(kk, d);
            }
        }
        return;
    }
    let full = path_len / 4u;
    let rem = path_len % 4u;
    for (var g = 0u; g < 8u; g++) {
        if g >= full {
            break;
        }
        let g0 = d0 + g * 4u;
        let code = offset_bits(2u * (k - g0 - 4u), 8u);
        apply_path_code(g, code);
    }
    if rem > 0u {
        let code = offset_bits(0u, 2u * rem) << (2u * (4u - rem));
        apply_path_code(full, code);
    }
}

fn lo5_of(l: u32, k: u32) -> vec2<u32> {
    let modulus = layer_mod(l);
    let at = root_at() + 2u * l;
    var r = vec2<u32>(roots[at], roots[at + 1u]);
    let d0 = params[P_D0];
    let path_len = k - d0;
    if path_len == 0u {
        return r;
    }
    let c5 = layer(l, L_C5);
    if params[P_PATH_GROUPS] == 0u {
        for (var kk = d0; kk < k; kk++) {
            let d = path_digit(k, kk);
            if d != 0u {
                r = addmod(r, pair(c5 + (kk * 4u + d) * 2u), modulus);
            }
        }
        return r;
    }
    let nl = params[P_NL];
    let base = params[P_PATH5];
    let full = path_len / 4u;
    let rem = path_len % 4u;
    for (var g = 0u; g < 8u; g++) {
        if g >= full {
            break;
        }
        let g0 = d0 + g * 4u;
        let code = offset_bits(2u * (k - g0 - 4u), 8u);
        let row = base + ((g * nl + l) * 256u + code) * 2u;
        r = addmod(r, vec2<u32>(tables[row], tables[row + 1u]), modulus);
    }
    if rem > 0u {
        let code = offset_bits(0u, 2u * rem) << (2u * (4u - rem));
        let row = base + ((full * nl + l) * 256u + code) * 2u;
        r = addmod(r, vec2<u32>(tables[row], tables[row + 1u]), modulus);
    }
    return r;
}

fn fmix32(x: u32) -> u32 {
    var h = x;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

fn mul_hi(a: u32, b: u32) -> u32 {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let mid1 = a1 * b0;
    let mid2 = a0 * b1;
    let carry = ((a0 * b0) >> 16u) + (mid1 & 0xffffu) + (mid2 & 0xffffu);
    return a1 * b1 + (mid1 >> 16u) + (mid2 >> 16u) + (carry >> 16u);
}

fn has_residue(l: u32, t: vec2<u32>) -> bool {
    let shape = layer(l, L_SHAPE);
    var w: u32;
    var mask: u32;
    if shape == 0u {
        w = (t.x >> 5u) | (t.y << 27u);
        mask = 1u << (t.x & 31u);
    } else {
        let shift = shape & 255u;
        var region: u32;
        if shift >= 32u {
            region = t.y >> (shift - 32u);
        } else {
            region = (t.x >> shift) | (t.y << (32u - shift));
        }
        let region_words = layer(l, L_REGION);
        w = region * region_words + mul_hi(fmix32(t.x ^ fmix32(t.y ^ 0x3c6ef372u)), region_words);
        let bits = fmix32(t.x ^ fmix32(t.y ^ 0xa54ff53au));
        let k = shape >> 8u;
        mask = 0u;
        for (var i = 0u; i < 6u; i++) {
            if i >= k {
                break;
            }
            mask |= 1u << ((bits >> (5u * i)) & 31u);
        }
    }
    let chunk = layer(l, L_CHUNK);
    var buf = layer(l, L_BUF);
    var at = layer(l, L_BITS) + w;
    if (chunk != 0u) {
        buf = buf + w / chunk;
        at = w % chunk;
    }
    var word: u32;
    BITMAP_READ
    return (word & mask) == mask;
}

const CUT_MAP: u32 = 160u;

fn layer_at(k: u32) -> u32 {
    if (k >= CUT_MAP) {
        return 0xffffffffu;
    }
    return tables[k];
}

fn cut_miss(k: u32, m: u32) -> bool {
    let l = layer_at(k);
    if (l == 0xffffffffu || m < layer(l, L_J)) {
        return false;
    }
    return !has_residue(l, submod(rev5_of(l, m), lo5_of(l, k), layer_mod(l)));
}

fn low_bits_zero(diff: vec4<u32>, bits: u32) -> bool {
    if bits <= 32u {
        let mask = select((1u << bits) - 1u, 0xffffffffu, bits == 32u);
        return (diff.x & mask) == 0u;
    }
    if diff.x != 0u {
        return false;
    }
    if bits <= 64u {
        let b = bits - 32u;
        let mask = select((1u << b) - 1u, 0xffffffffu, b == 32u);
        return (diff.y & mask) == 0u;
    }
    if diff.y != 0u {
        return false;
    }
    if bits <= 96u {
        let b = bits - 64u;
        let mask = select((1u << b) - 1u, 0xffffffffu, b == 32u);
        return (diff.z & mask) == 0u;
    }
    if diff.z != 0u {
        return false;
    }
    let b = min(bits - 96u, 32u);
    let mask = select((1u << b) - 1u, 0xffffffffu, b == 32u);
    return (diff.w & mask) == 0u;
}

// Fast conservative 2-adic lookahead for child `d` at depth `k + 1` using only
// 3 base-10^9 limbs (18 active digits + 9 guard digits) in scalar registers.
// Kills ~56.5% of children before any 4 GB GDDR6 Bloom probe or node write.
fn child_passes_2adic_fast(k: u32, d: u32, len: u32) -> bool {
    if d >= params[P_BASE] {
        return false;
    }
    if cur_m == 0u || cur_m >= len {
        return true;
    }
    let pos0 = len - 1u - cur_m;
    let top_limb = pos0 / 9u;
    if top_limb < 2u {
        return true;
    }
    let dl = params[P_DL];
    let b0 = top_limb - 2u;
    var c0 = limb_bits(false, b0);
    var c1 = limb_bits(false, b0 + 1u);
    var c2 = limb_bits(false, b0 + 2u);
    if d > 0u {
        let w_at = params[P_W] + (k * 4u + d) * dl + b0;
        c0 += tables[w_at];
        var carry = select(0u, 1u, c0 >= BASE9);
        c0 = select(c0, c0 - BASE9, carry != 0u);
        c1 += tables[w_at + 1u] + carry;
        carry = select(0u, 1u, c1 >= BASE9);
        c1 = select(c1, c1 - BASE9, carry != 0u);
        c2 += tables[w_at + 2u] + carry;
        c2 = select(c2, c2 - BASE9, c2 >= BASE9);
    }
    if c0 > BASE9 - 2u {
        return true;
    }
    let k1 = k + 1u;
    var h1 = c1;
    var h2 = c2;
    if k1 < params[P_F] {
        let r_at = params[P_R] + k1 * dl + b0;
        var h0 = c0 + tables[r_at];
        var rcarry = select(0u, 1u, h0 >= BASE9);
        h0 = select(h0, h0 - BASE9, rcarry != 0u);
        if h0 > BASE9 - 3u {
            return true;
        }
        h1 = c1 + tables[r_at + 1u] + rcarry;
        rcarry = select(0u, 1u, h1 >= BASE9);
        h1 = select(h1, h1 - BASE9, rcarry != 0u);
        h2 = c2 + tables[r_at + 2u] + rcarry;
        h2 = select(h2, h2 - BASE9, h2 >= BASE9);
    }
    let min_pos = (b0 + 1u) * 9u;
    var m = cur_m;
    var rev = cur_rev;
    loop {
        if m >= len {
            break;
        }
        let pos = len - 1u - m;
        if pos < min_pos {
            break;
        }
        let p10 = tables[params[P_POW10] + pos % 9u];
        let limb_lo = select(c1, c2, pos / 9u > b0 + 1u);
        let dig_lo = (limb_lo / p10) % 10u;
        if k1 < params[P_F] {
            let limb_hi = select(h1, h2, pos / 9u > b0 + 1u);
            let dig_hi = (limb_hi / p10) % 10u;
            if dig_lo != dig_hi {
                break;
            }
        }
        rev = add128(rev, quad(params[P_POW2] + (m * 10u + dig_lo) * 4u));
        m += 1u;
    }
    let bits = min(m, tables[params[P_KB] + k1]);
    if bits == 0u {
        return true;
    }
    let clow = select(low, add128(low, quad(params[P_LOWC] + (k * 4u + d) * 4u)), d > 0u);
    return low_bits_zero(sub128(rev, clow), bits);
}

// Which alphabet values at depth `k` survive both the fast register 2-adic
// lookahead for `k + 1` and (when `k + 1` has a cut) its residue table.
fn children_kept_fast(k: u32, len: u32) -> vec4<bool> {
    var keep = vec4<bool>(
        child_passes_2adic_fast(k, 0u, len),
        child_passes_2adic_fast(k, 1u, len),
        child_passes_2adic_fast(k, 2u, len),
        child_passes_2adic_fast(k, 3u, len),
    );
    if !any(keep) {
        return keep;
    }
    let l = layer_at(k + 1u);
    if l == 0xffffffffu || cur_m < layer(l, L_J) {
        return keep;
    }
    let modulus = layer_mod(l);
    let rev5 = rev5_of(l, cur_m);
    let lo5 = lo5_of(l, k);
    let c5 = layer(l, L_C5) + k * 8u;
    for (var d = 0u; d < 4u; d++) {
        if keep[d] {
            let shifted = select(lo5, addmod(lo5, pair(c5 + d * 2u), modulus), d > 0u);
            if !has_residue(l, submod(rev5, shifted, modulus)) {
                keep[d] = false;
            }
        }
    }
    return keep;
}

fn extend(k: u32, out_len: ptr<function, u32>) -> bool {
    let dl = params[P_DL];
    let win0 = params[P_WIN0];
    let n = params[P_NWIN];
    let roff = params[P_R] + k * dl;
    var carry = 0u;
    for (var i = 0u; i < DLMAX; i++) {
        if i >= n {
            break;
        }
        let abs = win0 + i;
        var add = 0u;
        if abs < dl {
            add = tables[roff + abs];
        }
        var s = lo[i] + add + carry;
        if s >= BASE9 {
            s -= BASE9;
            carry = 1u;
        } else {
            carry = 0u;
        }
        hi[i] = s;
    }
    let extra_at = win0 + n;
    var extra = 0u;
    if extra_at < dl {
        extra = tables[roff + extra_at];
    }
    var top = extra + lo_over + carry;
    var c = lo_over_c;
    loop {
        if top < BASE9 {
            break;
        }
        top -= BASE9;
        c += 1u;
    }
    hi_over = top;
    hi_over_c = c;
    let len = dec_len_of(false);
    *out_len = len;
    if dec_len_of(true) != len {
        *out_len = 0u;
        return true;
    }
    if (cut_miss(k, cur_m)) {
        return false;
    }
    var m = cur_m;
    loop {
        if m >= len {
            break;
        }
        let pos = len - 1u - m;
        let d = digit_of(false, pos);
        if d != digit_of(true, pos) {
            break;
        }
        cur_rev = add128(cur_rev, quad(params[P_POW2] + (m * 10u + d) * 4u));
        set_lead_digit(m, d);
        m += 1u;
    }
    cur_m = m;
    let bits = min(m, tables[params[P_KB] + k]);
    if bits > 0u {
        if !low_bits_zero(sub128(cur_rev, low), bits) {
            return false;
        }
    }
    if (k == params[P_F]) {
        let nl = params[P_NL];
        for (var l = 0u; l < NLMAX; l++) {
            if (l >= nl) {
                break;
            }
            if (m >= layer(l, L_J)) {
                let t = submod(rev5_of(l, m), lo5_of(l, k), layer_mod(l));
                if (t.x != 0u || t.y != 0u) {
                    return false;
                }
            }
        }
        return true;
    }
    return !cut_miss(k, m);
}

fn mul4_add(off: vec2<u32>, d: u32) -> vec2<u32> {
    let shifted = off.x << 2u;
    let new_lo = shifted + d;
    let carry = select(0u, 1u, new_lo < shifted);
    let new_hi = (off.y << 2u) + (off.x >> 30u) + carry;
    return vec2<u32>(new_lo, new_hi);
}

fn write_child(at: u32, item: u32, offset: vec2<u32>) {
    output[at] = cur_m;
    output[at + 1u] = cur_rev.x;
    output[at + 2u] = cur_rev.y;
    output[at + 3u] = cur_rev.z;
    output[at + 4u] = cur_rev.w;
    output[at + 5u] = lead.x;
    output[at + 6u] = lead.y;
    output[at + 7u] = item;
    output[at + 8u] = offset.x;
    output[at + 9u] = offset.y;
}

const DONE_WORD: u32 = 130u;
const MAX_GROUPS: u32 = 65535u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let k = level[4];
    let stride = params[P_STRIDE];
    let node = gid.y * groups.x * 64u + gid.x;
    var keep = vec4<bool>(false, false, false, false);
    var item = 0u;
    var offset = vec2<u32>(0u, 0u);
    var pruned_noncut = 0u;
    if node < level[3] {
        let at = node * stride;
        cur_m = input[at];
        cur_rev = vec4<u32>(input[at + 1u], input[at + 2u], input[at + 3u], input[at + 4u]);
        lead = vec2<u32>(input[at + 5u], input[at + 6u]);
        item = input[at + 7u];
        offset = vec2<u32>(input[at + 8u], input[at + 9u]);
        cur_item = item;
        cur_offset = offset;
        rebuild(k);
        var len = 0u;
        if extend(k, &len) {
            if k == params[P_F] {
                let slot = atomicAdd(&counters[1], 1u);
                if slot < params[P_MAXLEAVES] {
                    atomicStore(&counters[5u + 3u * slot], item);
                    atomicStore(&counters[6u + 3u * slot], offset.x);
                    atomicStore(&counters[7u + 3u * slot], offset.y);
                }
            } else {
                keep = children_kept_fast(k, len);
                let l1 = layer_at(k + 1u);
                if l1 == 0xffffffffu || cur_m < layer(l1, L_J) {
                    let kept_n = select(0u, 1u, keep.x) + select(0u, 1u, keep.y) + select(0u, 1u, keep.z) + select(0u, 1u, keep.w);
                    pruned_noncut = params[P_BASE] - kept_n;
                }
            }
        }
    }
    let npass = select(0u, 1u, keep.x) + select(0u, 1u, keep.y) + select(0u, 1u, keep.z) + select(0u, 1u, keep.w);
    var first = 0u;
    if npass > 0u {
        first = atomicAdd(&counters[0], npass);
    }
    if pruned_noncut > 0u {
        let prev_lo = atomicAdd(&counters[3], pruned_noncut);
        if prev_lo + pruned_noncut < prev_lo {
            atomicAdd(&counters[4], 1u);
        }
    }
    if npass > 0u && first + npass <= params[P_CAPACITY] {
        var slot = first;
        if keep.x {
            write_child(slot * stride, item, mul4_add(offset, 0u));
            slot = slot + 1u;
        }
        if keep.y {
            write_child(slot * stride, item, mul4_add(offset, 1u));
            slot = slot + 1u;
        }
        if keep.z {
            write_child(slot * stride, item, mul4_add(offset, 2u));
            slot = slot + 1u;
        }
        if keep.w {
            write_child(slot * stride, item, mul4_add(offset, 3u));
        }
    }
    let done_at = 5u + 3u * params[P_MAXLEAVES] + DONE_WORD;
    if atomicAdd(&counters[done_at], 1u) + 1u == groups.x * groups.y * 64u {
        atomicStore(&counters[done_at], 0u);
        next_level(k);
    }
}

fn next_level(k: u32) {
    let n = atomicLoad(&counters[0]);
    atomicStore(&counters[0], 0u);
    if n > params[P_CAPACITY] {
        atomicStore(&counters[2], 1u);
        indirect[0] = 1u;
        indirect[1] = 1u;
        indirect[3] = 0u;
    } else {
        atomicStore(&counters[5u + 3u * params[P_MAXLEAVES] + k + 1u], n);
        let needed = max(1u, (n + 63u) / 64u);
        let rows = (needed + MAX_GROUPS - 1u) / MAX_GROUPS;
        indirect[0] = (needed + rows - 1u) / rows;
        indirect[1] = rows;
        indirect[3] = n;
        let total = atomicAdd(&counters[3], n);
        if total + n < total {
            atomicAdd(&counters[4], 1u);
        }
    }
    indirect[2] = 1u;
    indirect[4] = k + 1u;
}
