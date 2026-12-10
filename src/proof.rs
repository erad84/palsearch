//! The proof log: an append-only record of what was searched, one line per fact.
//!
//! Every line ends `prev=<hash> hash=<hash>`, where `hash` is the SHA-256 of
//! everything before ` hash=` and `prev` is the previous line's hash. Editing,
//! removing or reordering any line breaks every hash after it.

use crate::search::write_durable;
use crate::sha256;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub const HEADER: &str = "palsearch-proof-v1";
pub const ZERO_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Clone, Debug)]
pub struct Entry {
    /// 1-based line number in the file.
    pub line: usize,
    pub kind: String,
    pub fields: Vec<(String, String)>,
    pub hash: String,
}

impl Entry {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|value| value.parse().ok())
    }
}

/// The good lines of a log, and where and why it breaks, if it does.
pub struct Chain {
    pub entries: Vec<Entry>,
    pub head: String,
    pub broken: Option<(usize, String)>,
}

/// Check every line's hash and link, stopping at the first that fails.
pub fn read_chain(text: &str) -> Chain {
    let mut entries = Vec::new();
    let mut head = ZERO_HASH.to_string();
    let mut rest = text;
    let mut line_no = 0usize;
    while !rest.is_empty() {
        line_no += 1;
        let Some(end) = rest.find('\n') else {
            return Chain {
                entries,
                head,
                broken: Some((line_no, "the last line is cut short".to_string())),
            };
        };
        let line = &rest[..end];
        rest = &rest[end + 1..];
        match check_line(line, &head, line_no == 1) {
            Ok(entry) => {
                head = entry.hash.clone();
                entries.push(Entry { line: line_no, ..entry });
            }
            Err(reason) => {
                return Chain {
                    entries,
                    head,
                    broken: Some((line_no, reason)),
                }
            }
        }
    }
    Chain {
        entries,
        head,
        broken: None,
    }
}

fn check_line(line: &str, expected_prev: &str, first: bool) -> Result<Entry, String> {
    let (body, hash) = line
        .rsplit_once(" hash=")
        .ok_or_else(|| "no hash= at the end".to_string())?;
    if !sha256::is_hex_digest(hash) {
        return Err("its hash is not a SHA-256 value".to_string());
    }
    let (_, prev) = body
        .rsplit_once(" prev=")
        .ok_or_else(|| "no prev= before the hash".to_string())?;
    if first {
        if !sha256::is_hex_digest(prev) {
            return Err("its prev= is not a SHA-256 value".to_string());
        }
    } else if prev != expected_prev {
        return Err("its prev= does not match the line before (a line was removed, added or moved)".to_string());
    }
    if sha256::hex_digest(body.as_bytes()) != hash {
        return Err("its hash does not match its text (the line was edited)".to_string());
    }
    let mut parts = body.split(' ');
    let kind = parts.next().unwrap_or("").to_string();
    if first && kind != HEADER {
        return Err(format!("the first line is not a {HEADER} header"));
    }
    let fields = parts
        .filter_map(|part| part.split_once('='))
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    Ok(Entry {
        line: 0,
        kind,
        fields,
        hash: hash.to_string(),
    })
}

/// Field values are single words: spaces and `=` become `_`.
pub fn clean(value: &str) -> String {
    value
        .chars()
        .map(|c| if c.is_whitespace() || c == '=' { '_' } else { c })
        .collect()
}

pub struct ProofLog {
    path: PathBuf,
    entries: Vec<Entry>,
    head: String,
    /// Lines queued since the last flush, already chained onto `head`.
    pending: Vec<String>,
    flushed_lines: u64,
}

impl ProofLog {
    /// Open the log, creating it if missing. A broken log is kept whole under a
    /// `-damaged-<stamp>` name and the good lines before the break carry on, with
    /// a `repair` line saying what was cut. Returns notes for the console.
    pub fn open(path: &Path, now: &str, stamp: &str) -> io::Result<(ProofLog, Vec<String>)> {
        let mut notes = Vec::new();
        let mut log = ProofLog {
            path: path.to_path_buf(),
            entries: Vec::new(),
            head: ZERO_HASH.to_string(),
            pending: Vec::new(),
            flushed_lines: 0,
        };
        if !path.exists() {
            log.record(HEADER, &[("created", clean(now))]);
            log.flush()?;
            notes.push(format!("Started the proof log {}.", path.display()));
            return Ok((log, notes));
        }
        let bytes = fs::read(path)?;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let chain = read_chain(&text);
        log.flushed_lines = chain.entries.len() as u64;
        log.head = chain.head.clone();
        log.entries = chain.entries;
        match chain.broken {
            None => notes.push(format!(
                "Proof log {}: {} lines, hash chain verified.",
                path.display(),
                log.flushed_lines
            )),
            Some((line, reason)) => {
                let damaged = crate::search::tagged_path(path, &format!("-damaged-{stamp}"));
                fs::copy(path, &damaged)?;
                let mut good = String::new();
                for line in text.split_inclusive('\n').take(log.entries.len()) {
                    good.push_str(line);
                }
                write_durable(path, good.as_bytes(), None)?;
                notes.push(format!(
                    "The proof log breaks at line {line}: {reason}. The whole file is kept as {}, \
                     and the {} good lines before the break carry on in {}.",
                    damaged.display(),
                    log.entries.len(),
                    path.display()
                ));
                if log.entries.is_empty() {
                    log.record(HEADER, &[("created", clean(now))]);
                }
                log.record(
                    "repair",
                    &[
                        ("at", clean(now)),
                        ("dropped_from_line", line.to_string()),
                        ("kept_as", clean(&damaged.file_name().unwrap_or_default().to_string_lossy())),
                    ],
                );
                log.flush()?;
            }
        }
        Ok((log, notes))
    }

    /// Queue a line. It reaches the disk on the next `flush`.
    pub fn record(&mut self, kind: &str, fields: &[(&str, String)]) {
        let mut body = kind.to_string();
        for (key, value) in fields {
            body.push(' ');
            body.push_str(key);
            body.push('=');
            body.push_str(&clean(value));
        }
        body.push_str(" prev=");
        body.push_str(&self.head);
        let hash = sha256::hex_digest(body.as_bytes());
        let line = format!("{body} hash={hash}\n");
        let entry = check_line(line.trim_end(), &self.head, kind == HEADER && self.lines() == 0)
            .expect("a line built here always checks");
        self.entries.push(Entry {
            line: self.entries.len() + 1,
            ..entry
        });
        self.head = hash;
        self.pending.push(line);
    }

    /// Append the queued lines and wait until they are on the disk.
    pub fn flush(&mut self) -> io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let text: String = self.pending.concat();
        let mut file = OpenOptions::new().create(true).append(true).open(&self.path)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        self.flushed_lines += self.pending.len() as u64;
        self.pending.clear();
        Ok(())
    }

    /// Hash of the newest line, queued or not.
    pub fn head(&self) -> &str {
        &self.head
    }

    /// Lines including queued ones.
    pub fn lines(&self) -> u64 {
        self.entries.len() as u64
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    pub fn pending_text(&self) -> String {
        self.pending.concat()
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("palsearch-proof-{name}-{}.txt", std::process::id()))
    }

    fn sample_log(path: &Path) -> String {
        let _ = fs::remove_file(path);
        let (mut log, _) = ProofLog::open(path, "2026-11-12 00:00:00", "x").unwrap();
        log.record("session", &[("cpu", "AMD Ryzen 7".to_string())]);
        log.record("job", &[("job", "0".to_string()), ("ends", "1".to_string())]);
        log.record("job", &[("job", "1".to_string()), ("ends", "2".to_string())]);
        log.flush().unwrap();
        fs::read_to_string(path).unwrap()
    }

    #[test]
    fn a_written_log_verifies_and_reopens_at_the_same_head() {
        let path = temp("ok");
        let text = sample_log(&path);
        let chain = read_chain(&text);
        assert!(chain.broken.is_none());
        assert_eq!(chain.entries.len(), 4);
        assert_eq!(chain.entries[1].get("cpu"), Some("AMD_Ryzen_7"));
        let (log, notes) = ProofLog::open(&path, "later", "y").unwrap();
        assert_eq!(log.head(), chain.head);
        assert_eq!(log.lines(), 4);
        assert!(notes[0].contains("verified"), "{notes:?}");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn edited_removed_or_reordered_lines_break_the_chain() {
        let path = temp("tamper");
        let text = sample_log(&path);
        let _ = fs::remove_file(&path);
        let lines: Vec<&str> = text.lines().collect();

        let edited = text.replace("ends=2", "ends=3");
        assert_eq!(read_chain(&edited).broken.map(|b| b.0), Some(4));

        let removed: String = lines.iter().enumerate().filter(|(i, _)| *i != 2).map(|(_, l)| format!("{l}\n")).collect();
        assert_eq!(read_chain(&removed).broken.map(|b| b.0), Some(3));

        let swapped = format!("{}\n{}\n{}\n{}\n", lines[0], lines[2], lines[1], lines[3]);
        assert_eq!(read_chain(&swapped).broken.map(|b| b.0), Some(2));

        let torn = &text[..text.len() - 10];
        assert_eq!(read_chain(torn).broken.map(|b| b.0), Some(4));
    }

    #[test]
    fn a_broken_log_is_kept_and_the_good_part_carries_on() {
        let path = temp("repair");
        let text = sample_log(&path);
        fs::write(&path, text.replace("ends=2", "ends=9")).unwrap();
        let (mut log, notes) = ProofLog::open(&path, "now", "stamp1").unwrap();
        assert!(notes[0].contains("breaks at line 4"), "{notes:?}");
        let damaged = crate::search::tagged_path(&path, "-damaged-stamp1");
        assert!(damaged.exists());
        log.record("job", &[("job", "1".to_string())]);
        log.flush().unwrap();
        let chain = read_chain(&fs::read_to_string(&path).unwrap());
        assert!(chain.broken.is_none());
        let kinds: Vec<&str> = chain.entries.iter().map(|e| e.kind.as_str()).collect();
        assert_eq!(kinds, vec![HEADER, "session", "job", "repair", "job"]);
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&damaged);
    }
}
