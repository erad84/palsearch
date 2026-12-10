// Fills a Bloom filter with every sum a + b mod the modulus, as
// `prune::Tree::bloom_bits` does on the CPU: the same word and bits for each
// sum (see `prune::bloom_slot`), set with atomic ORs. Each dispatch fills one
// band of regions, small enough to stay in the GPU's cache while thousands of
// sums land in it: one invocation per `a` sum, adding the `b` sums (sorted)
// that put the total in the band. A filter larger than one buffer is filled a
// piece at a time, each piece whole regions.

// [0..1] modulus, [2] region shift, [3] words per region, [4] bits per sum,
// [5] a sums, [6] b sums, [7] the band's first region, [8] the band's end
// region, [9] the piece's first region.
@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> b: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> table: array<atomic<u32>>;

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

fn less(x: vec2<u32>, y: vec2<u32>) -> bool {
    return x.y < y.y || (x.y == y.y && x.x < y.x);
}

fn add(x: vec2<u32>, y: vec2<u32>) -> vec2<u32> {
    let lo = x.x + y.x;
    return vec2<u32>(lo, x.y + y.y + select(0u, 1u, lo < x.x));
}

fn sub(x: vec2<u32>, y: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(x.x - y.x, x.y - y.y - select(0u, 1u, x.x < y.x));
}

// `region << shift`, the region's first residue.
fn region_start(region: u32, shift: u32) -> vec2<u32> {
    if shift >= 32u {
        return vec2<u32>(0u, region << (shift - 32u));
    }
    return vec2<u32>(region << shift, region >> (32u - shift));
}

// The first index of `b` holding at least `want`.
fn lower_bound(want: vec2<u32>) -> u32 {
    var lo = 0u;
    var hi = params[6];
    while lo < hi {
        let mid = (lo + hi) / 2u;
        if less(b[mid], want) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Set the bits of every residue x + b[i] for i in [from_i, to_i), less
// `back` (0, or the modulus where the sums wrap round it).
fn insert(x: vec2<u32>, from_i: u32, to_i: u32, back: vec2<u32>) {
    let shift = params[2];
    let region_words = params[3];
    let k = params[4];
    let base = params[9] * region_words;
    for (var i = from_i; i < to_i; i++) {
        let t = sub(add(x, b[i]), back);
        var region: u32;
        if shift >= 32u {
            region = t.y >> (shift - 32u);
        } else {
            region = (t.x >> shift) | (t.y << (32u - shift));
        }
        let w = region * region_words + mul_hi(fmix32(t.x ^ fmix32(t.y ^ 0x3c6ef372u)), region_words);
        let bits = fmix32(t.x ^ fmix32(t.y ^ 0xa54ff53au));
        var mask = 0u;
        for (var j = 0u; j < 6u; j++) {
            if j >= k {
                break;
            }
            mask |= 1u << ((bits >> (5u * j)) & 31u);
        }
        atomicOr(&table[w - base], mask);
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let ai = gid.y * groups.x * 64u + gid.x;
    if ai >= params[5] {
        return;
    }
    let modulus = vec2<u32>(params[0], params[1]);
    let shift = params[2];
    let x = a[ai];
    let lo = region_start(params[7], shift);
    var hi = region_start(params[8], shift);
    if less(modulus, hi) {
        hi = modulus;
    }
    // Without wrapping: x + y in [lo, hi) for y in [lo - x, hi - x).
    if less(x, hi) {
        var from_y = vec2<u32>(0u, 0u);
        if less(x, lo) {
            from_y = sub(lo, x);
        }
        insert(x, lower_bound(from_y), lower_bound(sub(hi, x)), vec2<u32>(0u, 0u));
    }
    // Wrapping: x + y - m in [lo, hi) for y in [lo + m - x, hi + m - x), below m.
    if less(lo, x) {
        let from_y = sub(add(lo, modulus), x);
        var to_y = sub(add(hi, modulus), x);
        if less(modulus, to_y) {
            to_y = modulus;
        }
        insert(x, lower_bound(from_y), lower_bound(to_y), modulus);
    }
}
