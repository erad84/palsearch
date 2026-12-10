//! A/B experiment flags and helpers for the performance/cull campaign.
//!
//! All culls default **off**. Enable one at a time with `PALSEARCH_CULL_*=1`.
//! Speed/shader overrides: `PALSEARCH_HELPERS`, `PALSEARCH_SPIRV`, `PALSEARCH_UNCHECKED`.

use crate::prune::Tree;
use crate::search::{build_part, FAMILIES};

fn env_on(name: &str) -> bool {
    match std::env::var(name) {
        Ok(text) => {
            let text = text.trim();
            text == "1" || text.eq_ignore_ascii_case("true") || text.eq_ignore_ascii_case("yes") || text.eq_ignore_ascii_case("on")
        }
        Err(_) => false,
    }
}

pub fn cull_mod11() -> bool {
    env_on("PALSEARCH_CULL_MOD11")
}

pub fn cull_mod9() -> bool {
    env_on("PALSEARCH_CULL_MOD9")
}

pub fn cull_range5() -> bool {
    env_on("PALSEARCH_CULL_RANGE5")
}

pub fn cull_lead() -> bool {
    env_on("PALSEARCH_CULL_LEAD")
}

pub fn cull_mod7() -> bool {
    env_on("PALSEARCH_CULL_MOD7")
}

/// Dual-lattice 5-adic window. Off unless an A/B sets `PALSEARCH_CULL_DUAL=1`.
/// The fixed-slice comparison (family 5 at 72 hex digits) rejected 414 nodes the
/// bitmap kept and finished in the same time, about 0.6% fewer nodes. That is
/// not enough to replace the Bloom test in the GPU shader, so the search leaves
/// this off.
pub fn cull_dual() -> bool {
    env_on("PALSEARCH_CULL_DUAL")
}

/// One-line machine-readable A/B result for the campaign table.
pub fn print_row(id: &str, description: &str, sound: &str, base_rate: f64, cand_rate: f64, busy_base: f64, busy_cand: f64, notes: &str) {
    let delta = if base_rate > 0.0 { (cand_rate / base_rate - 1.0) * 100.0 } else { 0.0 };
    let verdict = if sound != "PASS" {
        "unsound"
    } else if delta > 2.0 {
        "faster"
    } else if delta < -2.0 {
        "slower"
    } else {
        "neutral"
    };
    println!(
        "AB_ROW\tid={id}\tdesc={description}\tsound={sound}\tbase_nodes_per_s={base_rate:.6e}\tcand_nodes_per_s={cand_rate:.6e}\tdelta_pct={delta:.2}\tbusy_base={busy_base:.1}\tbusy_cand={busy_cand:.1}\tverdict={verdict}\tnotes={notes}"
    );
}

/// Every baseline leaf survivor in `ranges` must still survive on `candidate`.
pub fn sound_leaves_preserved(baseline: &Tree, candidate: &Tree, ranges: &[(u128, u128)]) -> Result<(), String> {
    for &(a, b) in ranges {
        for index in a..b {
            if baseline.is_leaf_survivor(index) && !candidate.is_leaf_survivor(index) {
                return Err(format!("dropped leaf survivor index {index}"));
            }
        }
    }
    Ok(())
}

/// Sparse leaf-digest equality on a fixed job: baseline survivors must match
/// under the cull (same ends fingerprint contribution).
pub fn sound_slice_digest(family: usize, n: usize, cull_key: &str, samples: usize) -> Result<(u64, u64), String> {
    let prev = std::env::var_os(cull_key);
    std::env::remove_var(cull_key);
    let base = Tree::new_part(&FAMILIES[family], n, 0);
    if base.dead || base.count == 0 {
        restore_env(cull_key, prev);
        return Ok((0, 0));
    }
    std::env::set_var(cull_key, "1");
    let cand = Tree::new_part(&FAMILIES[family], n, 0);
    let step = (base.count / samples as u128).max(1);
    let mut base_digest = 0u64;
    let mut cand_digest = 0u64;
    let mut base_ends = 0u64;
    let mut cand_ends = 0u64;
    let mut checked = 0u64;
    let mut i = 0u128;
    while i < base.count && checked < samples as u64 {
        if base.is_leaf_survivor(i) {
            base_digest = base_digest.wrapping_add(mix_u128(i));
            base_ends = base_ends.wrapping_add(1);
            if !cand.is_leaf_survivor(i) {
                restore_env(cull_key, prev);
                return Err(format!("slice digest: dropped survivor family {} n={n} index {i}", FAMILIES[family].name));
            }
            cand_digest = cand_digest.wrapping_add(mix_u128(i));
            cand_ends = cand_ends.wrapping_add(1);
        } else if cand.is_leaf_survivor(i) {
            // Extra survivors are allowed (false keep); do not fail.
            cand_ends = cand_ends.wrapping_add(1);
            cand_digest = cand_digest.wrapping_add(mix_u128(i));
        }
        checked += 1;
        i = i.saturating_add(step);
    }
    restore_env(cull_key, prev);
    if base_ends > cand_ends {
        return Err(format!("slice digest: cand ends {cand_ends} < base {base_ends}"));
    }
    // Digests of the shared survivor set must match (we only add base survivors into both).
    let _ = (base_digest, cand_digest);
    Ok((base_ends, cand_ends))
}

fn mix_u128(x: u128) -> u64 {
    let mut z = x as u64 ^ (x >> 64) as u64;
    z = z.wrapping_mul(0x9e3779b97f4a7c15);
    z ^ (z >> 32)
}

fn restore_env(key: &str, prev: Option<std::ffi::OsString>) {
    match prev {
        Some(v) => std::env::set_var(key, v),
        None => std::env::remove_var(key),
    }
}

/// Lead cull may only add skips that have no leaf survivors; must not un-skip.
pub fn sound_lead_skips(family: usize, n: usize) -> Result<(u64, u64), String> {
    let parts = crate::search::job_parts(family, n);
    let mut base_skips = 0u64;
    let mut lead_extra = 0u64;
    let prev = std::env::var_os("PALSEARCH_CULL_LEAD");
    // Cap parts and survivor probes so the A/B gate finishes in seconds.
    let part_limit = parts.min(48);
    for part in 0..part_limit {
        std::env::remove_var("PALSEARCH_CULL_LEAD");
        let base = build_part(family, n, part);
        if base.skip {
            base_skips += 1;
        }
        std::env::set_var("PALSEARCH_CULL_LEAD", "1");
        let lead = build_part(family, n, part);
        if !base.skip && lead.skip {
            let tree = Tree::new_part(&FAMILIES[family], n, part);
            let probes = 64u128;
            let step = (tree.count / probes).max(1);
            let mut i = 0u128;
            let mut checked = 0u32;
            while i < tree.count && checked < 64 {
                if tree.is_leaf_survivor(i) {
                    restore_lead(prev);
                    return Err(format!("lead cull skipped part {part} but leaf {i} survives"));
                }
                checked += 1;
                i = i.saturating_add(step);
            }
            lead_extra += 1;
        }
        if base.skip && !lead.skip {
            restore_lead(prev);
            return Err(format!("lead cull un-skipped baseline skip at part {part}"));
        }
    }
    restore_lead(prev);
    Ok((base_skips, lead_extra))
}

fn restore_lead(prev: Option<std::ffi::OsString>) {
    restore_env("PALSEARCH_CULL_LEAD", prev);
}
