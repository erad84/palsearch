//! `palsearch --verify`: check a proof log's hash chain, summarise what it
//! covers, recheck its hits, and re-run random proven segments to compare.

use crate::proof::{read_chain, Entry};
use crate::prune::Tree;
use crate::search::{
    build_part, dead_run_end, execute_job, family_index, job_parts, segment_bounds, segment_count, Schedule, FAMILIES,
    FINGERPRINT,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// Process exit code: 0 when every check passed.
pub fn run(path: &Path, samples: usize, threads: usize) -> i32 {
    let text = match fs::read(path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(err) => {
            eprintln!("Can't read {}: {err}", path.display());
            return 2;
        }
    };
    let mut failed = false;
    let chain = read_chain(&text);
    match &chain.broken {
        None => println!(
            "Hash chain: PASS ({} lines, newest hash {}).",
            chain.entries.len(),
            chain.head
        ),
        Some((line, reason)) => {
            failed = true;
            println!(
                "Hash chain: FAIL at line {line}: {reason}. Checking the {} lines before it.",
                chain.entries.len()
            );
        }
    }

    let entries = &chain.entries;
    let count_kind = |kind: &str| entries.iter().filter(|entry| entry.kind == kind).count();
    println!(
        "Sessions {}, new searches {}, repairs {}, stops {}.",
        count_kind("session"),
        count_kind("new_search"),
        count_kind("repair"),
        count_kind("stop")
    );

    let (jobs, _) = summarise_jobs(entries, &mut failed);
    let dir = path.parent().map_or_else(|| Path::new(".").to_path_buf(), Path::to_path_buf);
    hits_check(entries, &dir, &mut failed);
    samples_check(entries, samples, threads, &mut failed);

    if jobs == 0 {
        println!("The log has no finished jobs yet.");
    }
    if failed {
        println!("Result: FAIL");
        1
    } else {
        println!("Result: PASS");
        0
    }
}

/// The part a job, skip, segment or hit line is for: 0 when the line has none,
/// as for every length that is searched in one part.
fn part_of(entry: &Entry) -> Option<u128> {
    match entry.get("part") {
        None => Some(0),
        Some(text) => text.parse().ok(),
    }
}

/// How many parts a family's length is searched in, 1 past this version's limit.
fn parts_of(family: usize, n: u64) -> u128 {
    if FAMILIES[family].sparse || n == 0 || n as usize > Schedule::max_len(family) {
        1
    } else {
        job_parts(family, n as usize)
    }
}

/// Summarise every job's latest record, keyed by `(family, hex length, part)`.
/// Returns the number of job and block records, and how far each family is
/// fully proven from 1 hex digit up.
fn summarise_jobs(entries: &[Entry], failed: &mut bool) -> (usize, Vec<u64>) {
    type Key = (usize, u64, u128);
    let mut finished: BTreeMap<Key, Option<(u64, u64)>> = BTreeMap::new();
    let mut fingerprints: BTreeMap<Key, (String, String)> = BTreeMap::new();
    // Parts each skip line rules out, from its own part on.
    let mut spans: BTreeMap<Key, u128> = BTreeMap::new();
    let mut blocks: Vec<(usize, u64, u64)> = Vec::new();
    let mut proven_segments = 0u64;
    let mut partial_segments = 0u64;
    let key_of = |entry: &Entry| Some((family_index(entry.get("fam")?)?, entry.get_u64("n")?, part_of(entry)?));
    for entry in entries {
        match entry.kind.as_str() {
            "seg" => match entry.get("status") {
                Some("proven") => proven_segments += 1,
                _ => partial_segments += 1,
            },
            "job" => {
                let Some(key) = key_of(entry) else {
                    *failed = true;
                    println!("Line {}: a job line without a valid family and length.", entry.line);
                    continue;
                };
                if key.2 >= parts_of(key.0, key.1) {
                    *failed = true;
                    println!("Line {}: a job line for a part its length doesn't have.", entry.line);
                    continue;
                }
                let label = if parts_of(key.0, key.1) > 1 {
                    format!("family {} at {} hex digits, part {}", FAMILIES[key.0].name, key.1, key.2)
                } else {
                    format!("family {} at {} hex digits", FAMILIES[key.0].name, key.1)
                };
                let (proven, total) = entry
                    .get("proven")
                    .and_then(|text| text.split_once('/'))
                    .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                    .unwrap_or((0, 1));
                if proven == total {
                    let print = (
                        entry.get("ends").unwrap_or("").to_string(),
                        entry.get("sel").unwrap_or("").to_string(),
                    );
                    if let Some(previous) = fingerprints.get(&key) {
                        if *previous != print {
                            *failed = true;
                            println!("Line {}: {label} was logged twice with different results.", entry.line);
                        }
                    }
                    fingerprints.insert(key, print);
                }
                let best = finished.get(&key).copied().flatten().map_or(0, |(p, _)| p);
                finished.insert(key, Some((proven.max(best), total)));
            }
            "skip" => {
                if let Some(key) = key_of(entry) {
                    // A run of ruled-out parts: `part..to`.
                    let to = entry.get("to").and_then(|text| text.parse::<u128>().ok()).unwrap_or(key.2 + 1);
                    if to <= key.2 || to > parts_of(key.0, key.1) {
                        *failed = true;
                        println!("Line {}: a skip line whose parts run backwards or past the length.", entry.line);
                        continue;
                    }
                    // A run is cheap to recompute: one walk over the fixed places.
                    if to > key.2 + 1 {
                        let (family, n, part) = (key.0, key.1 as usize, key.2);
                        if !build_part(family, n, part).dead || dead_run_end(family, n, part) != to {
                            *failed = true;
                            println!("Line {}: its run of ruled-out parts does not recompute.", entry.line);
                            continue;
                        }
                    }
                    finished.entry(key).or_insert(None);
                    spans.insert(key, to - key.2);
                }
            }
            "lblock" => {
                let block = (|| {
                    let family = family_index(entry.get("fam")?)?;
                    Some((family, entry.get_u64("from")?, entry.get_u64("to")?))
                })();
                match block {
                    Some((family, from, to)) if from <= to => blocks.push((family, from, to)),
                    _ => {
                        *failed = true;
                        println!("Line {}: a block line without a valid family and lengths.", entry.line);
                    }
                }
            }
            _ => {}
        }
    }
    let skipped = finished.values().filter(|record| record.is_none()).count();
    println!(
        "Jobs finished: {} ({} searched, {skipped} ruled out by the first-digit filter). \
         Segments: {proven_segments} proven, {partial_segments} partly proven. \
         Blocks of families 1 and 3: {}.",
        finished.len(),
        finished.len() - skipped,
        blocks.len()
    );
    // Per length: parts fully proven or ruled out, and whether any part has
    // unproven segments. A split length counts only once all its parts do.
    let mut lengths: BTreeMap<(usize, u64), (u128, bool)> = BTreeMap::new();
    for (key, record) in &finished {
        let length = lengths.entry((key.0, key.1)).or_default();
        match record {
            Some((proven, total)) if proven != total => length.1 = true,
            Some(_) => length.0 += 1,
            None => length.0 += spans.get(key).copied().unwrap_or(1),
        }
    }
    println!("Fully proven from 1 hex digit up, by family:");
    let mut proven_through = Vec::with_capacity(FAMILIES.len());
    for (family, info) in FAMILIES.iter().enumerate() {
        // Whole lengths from job and skip lines, and runs of lengths from block lines.
        let mut covered: Vec<(u64, u64)> = blocks
            .iter()
            .filter(|(f, _, _)| *f == family)
            .map(|&(_, from, to)| (from, to))
            .collect();
        covered.extend(
            lengths
                .iter()
                .filter(|(&(f, n), &(done, _))| f == family && done == parts_of(f, n))
                .map(|(&(_, n), _)| (n, n)),
        );
        covered.sort_unstable();
        let mut through = 0u64;
        for (from, to) in covered {
            if from > through + 1 {
                break;
            }
            through = through.max(to);
        }
        let unproven: Vec<String> = lengths
            .iter()
            .filter(|(&(f, _), &(_, partly))| f == family && partly)
            .map(|(&(_, n), _)| n.to_string())
            .collect();
        let note = if unproven.is_empty() {
            String::new()
        } else {
            format!(
                "; lengths with unproven segments (work from before proof logging): {}{}",
                unproven.iter().take(10).cloned().collect::<Vec<_>>().join(", "),
                if unproven.len() > 10 { ", ..." } else { "" }
            )
        };
        println!("  family {}: through {through} hex digits{note}", info.name);
        proven_through.push(through);
    }
    (finished.len() + blocks.len(), proven_through)
}

fn hits_check(entries: &[Entry], dir: &Path, failed: &mut bool) {
    let hits: Vec<&Entry> = entries.iter().filter(|entry| entry.kind == "hit").collect();
    if hits.is_empty() {
        println!("Hits: none logged.");
        return;
    }
    let mut good = 0usize;
    for entry in &hits {
        let checked = (|| {
            let family = family_index(entry.get("fam")?)?;
            let n = entry.get_u64("n")? as usize;
            let (hex, decimal, logged_decimal) = if FAMILIES[family].sparse {
                // Families 1 and 3 don't number their candidates: check the
                // logged hex is in the family and works out to the logged
                // decimal. A very long hit's digits are in a file of their own.
                let (hex, logged_decimal) = match entry.get("file") {
                    Some(name) => {
                        let text = fs::read_to_string(dir.join(name)).ok()?;
                        let mut lines = text.lines();
                        let hex = lines.next()?.strip_prefix("hex ")?.to_string();
                        let decimal = lines.next()?.strip_prefix("decimal ")?.to_string();
                        let sums_match = crate::sha256::hex_digest(hex.as_bytes()) == entry.get("hex_sha256")?
                            && crate::sha256::hex_digest(decimal.as_bytes()) == entry.get("decimal_sha256")?;
                        if !sums_match {
                            return Some(false);
                        }
                        (hex, decimal)
                    }
                    None => (entry.get("hex")?.to_string(), entry.get("decimal")?.to_string()),
                };
                let info = &FAMILIES[family];
                let digit = char::from_digit(info.digit as u32, 16)?.to_ascii_uppercase();
                let allowed: Vec<char> = info
                    .alphabet
                    .iter()
                    .filter_map(|d| char::from_digit(*d as u32, 16).map(|c| c.to_ascii_uppercase()))
                    .collect();
                let in_family = hex.len() == n
                    && hex.starts_with(digit)
                    && hex.chars().all(|c| allowed.contains(&c) || c == digit);
                if !in_family {
                    return Some(false);
                }
                let decimal = crate::long::decimal_of_hex(&hex)?;
                (hex, decimal, logged_decimal)
            } else {
                let index: u128 = entry.get("index")?.parse().ok()?;
                let part = part_of(entry)?;
                if n > Schedule::max_len(family) || part >= job_parts(family, n) {
                    return Some(false);
                }
                let tree = Tree::new_part(&FAMILIES[family], n, part);
                if index >= tree.count {
                    return Some(false);
                }
                let (hex, decimal) = tree.strings(index);
                (hex, decimal, entry.get("decimal")?.to_string())
            };
            let hex_palindrome = hex.chars().eq(hex.chars().rev());
            let binary: String = hex
                .chars()
                .map(|c| format!("{:04b}", c.to_digit(16).unwrap_or(0)))
                .collect::<String>()
                .trim_start_matches('0')
                .to_string();
            let binary_palindrome = binary.chars().eq(binary.chars().rev());
            let decimal_palindrome = decimal.chars().eq(decimal.chars().rev());
            Some(decimal == logged_decimal && hex_palindrome && binary_palindrome && decimal_palindrome)
        })();
        if checked == Some(true) {
            good += 1;
        } else {
            *failed = true;
            println!("Line {}: the hit does not recompute as a triple palindrome.", entry.line);
        }
    }
    println!("Hits: {good} of {} recompute as palindromes in bases 2, 10 and 16.", hits.len());
}

fn samples_check(entries: &[Entry], samples: usize, threads: usize, failed: &mut bool) {
    let proven: Vec<&Entry> = entries
        .iter()
        .filter(|entry| (entry.kind == "seg" && entry.get("status") == Some("proven")) || entry.kind == "lblock")
        .collect();
    if samples == 0 || proven.is_empty() {
        return;
    }
    let mut state = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0x5eed, |time| time.as_nanos() as u64);
    let mut picks: Vec<usize> = Vec::new();
    while picks.len() < samples.min(proven.len()) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let pick = ((state >> 33) % proven.len() as u64) as usize;
        if !picks.contains(&pick) {
            picks.push(pick);
        }
    }
    println!("Re-running {} random proven segments and blocks on {threads} threads:", picks.len());
    for pick in picks {
        let entry = proven[pick];
        let result = if entry.kind == "lblock" { rerun_block(entry, threads) } else { rerun(entry, threads) };
        match result {
            Ok(message) => println!("  PASS line {}: {message}", entry.line),
            Err(message) => {
                *failed = true;
                println!("  FAIL line {}: {message}", entry.line);
            }
        }
    }
}

/// Search a block of families 1 or 3 again and compare its totals.
fn rerun_block(entry: &Entry, threads: usize) -> Result<String, String> {
    let bad = || "the line is missing a field".to_string();
    let family = family_index(entry.get("fam").ok_or_else(bad)?).ok_or_else(bad)?;
    if !FAMILIES[family].sparse {
        return Err("a block line for a family that isn't 1 or 3".to_string());
    }
    let from = entry.get_u64("from").ok_or_else(bad)? as usize;
    let to = entry.get_u64("to").ok_or_else(bad)? as usize;
    let started = Instant::now();
    let tally = crate::sparse::rerun_block(family, from, to, threads)
        .ok_or_else(|| "stopped by Ctrl+C before the block finished".to_string())?;
    let sel = format!("{:016x}", tally.digest);
    let summary = format!(
        "family {} lengths {from} to {to}: {} tree nodes in {:.1}s, leaves {} sel {sel}",
        FAMILIES[family].name,
        tally.nodes,
        started.elapsed().as_secs_f64(),
        tally.leaves
    );
    let matches = entry.get_u64("nodes") == Some(tally.nodes)
        && entry.get_u64("leaves") == Some(tally.leaves)
        && entry.get("sel") == Some(sel.as_str());
    if matches {
        Ok(summary)
    } else {
        Err(format!(
            "{summary}, but the log says {} nodes, leaves {} sel {}",
            entry.get("nodes").unwrap_or("?"),
            entry.get("leaves").unwrap_or("?"),
            entry.get("sel").unwrap_or("?")
        ))
    }
}

fn rerun(entry: &Entry, threads: usize) -> Result<String, String> {
    let bad = || "the line is missing a field".to_string();
    let job_index = entry.get_u64("job").ok_or_else(bad)? as usize;
    let family = family_index(entry.get("fam").ok_or_else(bad)?).ok_or_else(bad)?;
    let n = entry.get_u64("n").ok_or_else(bad)? as usize;
    let segment: usize = entry
        .get("seg")
        .and_then(|text| text.split_once('/'))
        .and_then(|(i, _)| i.parse().ok())
        .ok_or_else(bad)?;
    if n == 0 || n > Schedule::max_len(family) {
        return Err(format!("family {} has no length {n} in this version", FAMILIES[family].name));
    }
    let part = part_of(entry).ok_or_else(bad)?;
    if part >= job_parts(family, n) {
        return Err(format!("family {} at {n} hex digits has no part {part}", FAMILIES[family].name));
    }
    let job = build_part(family, n, part);
    if segment >= segment_count(job.count) {
        return Err("the segment number is past the end of its job".to_string());
    }
    let (start, end) = segment_bounds(job.count, segment);
    let logged = |key: &str| entry.get(key).and_then(|text| text.parse::<u128>().ok());
    if logged("start") != Some(start) || logged("end") != Some(end) {
        return Err("the segment bounds don't match this version's split".to_string());
    }
    let mut rows = Vec::new();
    if start > 0 {
        rows.push((0, start, start));
    }
    rows.push((start, end, start));
    if end < job.count {
        rows.push((end, job.count, job.count));
    }
    match entry.get("fp") {
        Some(FINGERPRINT) => {}
        Some(fp) => return Err(format!("fingerprint {fp} is from a search this version no longer has")),
        None => return Err(bad()),
    }
    let started = Instant::now();
    let outcome = execute_job(&job, &rows, &[], threads, |_| {});
    if outcome.stopped {
        return Err("stopped by Ctrl+C before the segment finished".to_string());
    }
    let tally = outcome.tallies[segment];
    let logged_ends = entry.get_u64("ends").ok_or_else(bad)?;
    let logged_sel = entry.get("sel").ok_or_else(bad)?;
    let sel = format!("{:016x}", tally.digest);
    let summary = format!(
        "job {job_index} family {} n={n} segment {segment}: {} numbers in {:.1}s, ends {} sel {sel}",
        FAMILIES[family].name,
        end - start,
        started.elapsed().as_secs_f64(),
        tally.ends
    );
    if tally.covered == end - start && tally.ends == logged_ends && sel == logged_sel {
        Ok(summary)
    } else {
        Err(format!("{summary}, but the log says ends {logged_ends} sel {logged_sel}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proof::ProofLog;
    use crate::search::build_job;

    /// A log with every segment of `jobs` (`(family, hex length)`), as the search writes it.
    fn write_log(path: &Path, jobs: &[(usize, usize)], tamper: bool) {
        let _ = fs::remove_file(path);
        let (mut log, _) = ProofLog::open(path, "now", "x").unwrap();
        for (job_index, &(family, n)) in jobs.iter().enumerate() {
            let job = build_job(family, n);
            let outcome = execute_job(&job, &[(0, job.count, 0)], &[], 4, |_| {});
            let total = outcome.tallies.len();
            for (i, tally) in outcome.tallies.iter().enumerate() {
                let (start, end) = segment_bounds(job.count, i);
                let ends = if tamper { tally.ends + 1 } else { tally.ends };
                log.record(
                    "seg",
                    &[
                        ("job", job_index.to_string()),
                        ("fam", FAMILIES[family].name.to_string()),
                        ("n", n.to_string()),
                        ("seg", format!("{i}/{total}")),
                        ("start", start.to_string()),
                        ("end", end.to_string()),
                        ("covered", tally.covered.to_string()),
                        ("fp", FINGERPRINT.to_string()),
                        ("ends", ends.to_string()),
                        ("sel", format!("{:016x}", tally.digest)),
                        ("status", "proven".to_string()),
                    ],
                );
            }
            log.record(
                "job",
                &[
                    ("job", job_index.to_string()),
                    ("fam", FAMILIES[family].name.to_string()),
                    ("n", n.to_string()),
                    ("proven", format!("{total}/{total}")),
                ],
            );
        }
        log.flush().unwrap();
    }

    #[test]
    fn verify_reruns_logged_segments_and_catches_a_wrong_one() {
        let path = std::env::temp_dir().join(format!("palsearch-verify-{}.txt", std::process::id()));
        let jobs: Vec<(usize, usize)> = (1..=10).flat_map(|n| (0..FAMILIES.len()).map(move |family| (family, n))).collect();
        write_log(&path, &jobs, false);
        assert_eq!(run(&path, 40, 4), 0);
        write_log(&path, &[(5, 10)], true);
        assert_eq!(run(&path, 5, 4), 1);
        let _ = fs::remove_file(&path);
    }

    /// A split length counts as proven once every one of its parts is, and
    /// not before.
    #[test]
    fn a_split_length_is_proven_only_when_all_its_parts_are() {
        let path = std::env::temp_dir().join(format!("palsearch-verify-parts-{}.txt", std::process::id()));
        let _ = fs::remove_file(&path);
        let (mut log, _) = ProofLog::open(&path, "now", "x").unwrap();
        let mut job = 0usize;
        let mut line = |log: &mut ProofLog, kind: &str, fam: &str, n: usize, part: Option<(u128, u128, u128)>| {
            let mut fields = vec![("job", job.to_string()), ("fam", fam.to_string()), ("n", n.to_string())];
            if let Some((part, parts, to)) = part {
                fields.extend([("part", part.to_string()), ("parts", parts.to_string())]);
                if to > part + 1 {
                    fields.push(("to", to.to_string()));
                }
            }
            if kind == "job" {
                fields.push(("proven", "1/1".to_string()));
            }
            log.record(kind, &fields);
            job += 1;
        };
        for n in 1..=128 {
            line(&mut log, "skip", "5", n, None);
        }
        for part in 0..4 {
            line(&mut log, if part == 1 { "skip" } else { "job" }, "5", 129, Some((part, 4, part + 1)));
        }
        for part in 0..3 {
            line(&mut log, "job", "5", 130, Some((part, 4, part + 1)));
        }
        // Family 7: every part of 131 is dead, ruled out on one line, which
        // clears the whole length.
        for n in 1..=128 {
            line(&mut log, "skip", "7", n, None);
        }
        for (n, parts) in [(129, 4u128), (130, 4)] {
            for part in 0..parts {
                line(&mut log, "job", "7", n, Some((part, parts, part + 1)));
            }
        }
        line(&mut log, "skip", "7", 131, Some((0, 16, 16)));
        log.flush().unwrap();
        let text = fs::read_to_string(&path).unwrap();
        let chain = read_chain(&text);
        let mut failed = false;
        let (_, through) = summarise_jobs(&chain.entries, &mut failed);
        assert!(!failed);
        assert_eq!(through[2], 129, "130 is missing its last part");
        assert_eq!(through[3], 131, "one skip line clears all 16 parts of 131");

        // A run that does not recompute fails, and so does a part past the end.
        for (fam, n, part) in [("5", 131, (0u128, 16u128, 16u128)), ("9", 130, (4, 4, 5))] {
            fs::write(&path, &text).unwrap();
            let (mut log, _) = ProofLog::open(&path, "now", "x").unwrap();
            line(&mut log, if part.2 > part.0 + 1 { "skip" } else { "job" }, fam, n, Some(part));
            log.flush().unwrap();
            let bad = fs::read_to_string(&path).unwrap();
            let chain = read_chain(&bad);
            let mut failed = false;
            summarise_jobs(&chain.entries, &mut failed);
            assert!(failed, "family {fam} at {n}, parts {part:?}");
        }
        let _ = fs::remove_file(&path);
    }
}
