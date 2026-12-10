//! Families 1 and 3, searched on their own CPU threads alongside the others.
//!
//! Their trees die out in a few levels, so each length is one call to
//! `long::search_length` and the GPU is not involved. Lengths are handed out
//! one at a time. A length that finishes early waits here until the length
//! before it is done, and finished lengths are summed into blocks of `BLOCK`
//! for the proof log.

use crate::long::{self, PowerCache};
use crate::search::{mix64, STOP};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Lengths per proof-log block line.
pub const BLOCK: usize = 1_000_000;

/// The family indices searched here.
pub const SPARSE_FAMILIES: [usize; 2] = [0, 1];

/// Running totals for the lengths `from .. from + lengths` of one family.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockTally {
    pub from: usize,
    pub lengths: u64,
    pub nodes: u64,
    pub leaves: u64,
    /// Wrapping sum of a hash of each length's result.
    pub digest: u64,
    /// Search time summed over the lengths, across threads.
    pub secs: f64,
}

impl BlockTally {
    pub fn starting(from: usize) -> Self {
        Self {
            from,
            ..Self::default()
        }
    }

    /// Add length `n`'s result. The sum doesn't depend on the order lengths are added.
    pub fn add(&mut self, n: usize, out: &long::Outcome, secs: f64) {
        self.lengths += 1;
        self.nodes += out.nodes;
        self.leaves += out.leaves;
        self.digest = self
            .digest
            .wrapping_add(mix64(n as u64 ^ mix64(out.digest ^ out.leaves.rotate_left(32) ^ out.nodes.rotate_left(16))));
        self.secs += secs;
    }
}

/// One family's place: every length up to `cleared` is finished, and `block`
/// holds the totals of the lengths since the last finished block.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseState {
    pub cleared: usize,
    pub block: BlockTally,
    /// `(length, leaf number)` of hits already reported in lengths past `cleared`.
    pub reported: Vec<(usize, u128)>,
}

impl SparseState {
    pub fn fresh() -> Self {
        Self {
            cleared: 0,
            block: BlockTally::starting(1),
            reported: Vec::new(),
        }
    }
}

pub enum Event {
    /// A block of lengths finished, up to and including `to`.
    Block { family: usize, to: usize, tally: BlockTally },
    Hit { family: usize, n: usize, index: u128, hex: String, decimal: String },
}

struct Lane {
    state: SparseState,
    /// Finished lengths past `cleared`, waiting for the gap to fill.
    ahead: BTreeMap<usize, (long::Outcome, f64)>,
}

struct Shared {
    lanes: Vec<Mutex<Lane>>,
    /// The next length each family hands out.
    claims: Vec<AtomicUsize>,
    events: Mutex<Vec<Event>>,
    halt: AtomicBool,
    /// Tree nodes tested this run, across both families, for the live stats.
    nodes: AtomicU64,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub struct Runner {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Runner {
    /// Start `threads` threads from the saved `states` (one per family in `SPARSE_FAMILIES`).
    pub fn start(threads: usize, states: Vec<SparseState>) -> Runner {
        Self::start_at(threads, states, false)
    }

    /// Like `start`. `idle` puts each worker at the lowest priority inside this process.
    pub fn start_at(threads: usize, states: Vec<SparseState>, idle: bool) -> Runner {
        let shared = Arc::new(Shared {
            claims: states.iter().map(|state| AtomicUsize::new(state.cleared + 1)).collect(),
            lanes: states
                .into_iter()
                .map(|state| {
                    Mutex::new(Lane {
                        state,
                        ahead: BTreeMap::new(),
                    })
                })
                .collect(),
            events: Mutex::new(Vec::new()),
            halt: AtomicBool::new(false),
            nodes: AtomicU64::new(0),
        });
        let workers = (0..threads)
            .map(|_| {
                let shared = shared.clone();
                thread::spawn(move || {
                    if idle {
                        crate::cpu::lower_this_thread();
                    }
                    work(&shared)
                })
            })
            .collect();
        Runner { shared, workers }
    }

    pub fn snapshot(&self) -> Vec<SparseState> {
        self.shared.lanes.iter().map(|lane| lock(lane).state.clone()).collect()
    }

    /// Tree nodes tested since `start`, including lengths not yet in a block.
    pub fn nodes(&self) -> u64 {
        self.shared.nodes.load(Ordering::Relaxed)
    }

    pub fn drain(&self) -> Vec<Event> {
        std::mem::take(&mut *lock(&self.shared.events))
    }

    /// Stop every thread and wait for them. Lengths in progress are dropped
    /// and searched again next time. Returns the final state and any events
    /// not yet drained.
    pub fn stop(mut self) -> (Vec<SparseState>, Vec<Event>) {
        self.shared.halt.store(true, Ordering::SeqCst);
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
        (self.snapshot(), self.drain())
    }

    /// Search with every core for `limit`, then stop. The returned state includes
    /// lengths finished inside the window. `stopped` is set when Ctrl+C ends it early.
    pub fn burst(
        threads: usize,
        states: Vec<SparseState>,
        limit: Duration,
        mut tick: impl FnMut(&[SparseState], u64),
    ) -> (Vec<SparseState>, Vec<Event>, bool) {
        if threads == 0 || limit < Duration::from_millis(1) {
            return (states, Vec::new(), STOP.load(Ordering::Relaxed));
        }
        let runner = Self::start_at(threads, states, false);
        let until = Instant::now() + limit;
        while Instant::now() < until {
            if STOP.load(Ordering::Relaxed) {
                break;
            }
            let snap = runner.snapshot();
            tick(&snap, runner.nodes());
            thread::sleep(Duration::from_millis(50).min(until.saturating_duration_since(Instant::now())));
        }
        let stopped = STOP.load(Ordering::Relaxed);
        let (states, events) = runner.stop();
        (states, events, stopped)
    }
}

fn work(shared: &Shared) {
    let halted = || shared.halt.load(Ordering::Relaxed) || STOP.load(Ordering::Relaxed);
    let mut caches: Vec<PowerCache> = SPARSE_FAMILIES.iter().map(|_| PowerCache::default()).collect();
    while !halted() {
        // The family that is further behind goes next.
        let claims = &shared.claims;
        let lane = (0..claims.len()).min_by_key(|&i| claims[i].load(Ordering::Relaxed)).unwrap();
        let n = claims[lane].fetch_add(1, Ordering::Relaxed);
        let family = SPARSE_FAMILIES[lane];
        let started = Instant::now();
        let out = long::search_length(family, n, &mut caches[lane], &halted);
        if out.stopped {
            return;
        }
        let secs = started.elapsed().as_secs_f64();
        shared.nodes.fetch_add(out.nodes, Ordering::Relaxed);
        let mut guard = lock(&shared.lanes[lane]);
        let lane_state = &mut *guard;
        for (index, hex, decimal) in &out.hits {
            if !lane_state.state.reported.contains(&(n, *index)) {
                lane_state.state.reported.push((n, *index));
                lock(&shared.events).push(Event::Hit {
                    family,
                    n,
                    index: *index,
                    hex: hex.clone(),
                    decimal: decimal.clone(),
                });
            }
        }
        lane_state.ahead.insert(n, (out, secs));
        let state = &mut lane_state.state;
        while let Some((done, secs)) = lane_state.ahead.remove(&(state.cleared + 1)) {
            state.cleared += 1;
            state.block.add(state.cleared, &done, secs);
            if state.cleared % BLOCK == 0 {
                let tally = std::mem::replace(&mut state.block, BlockTally::starting(state.cleared + 1));
                lock(&shared.events).push(Event::Block {
                    family,
                    to: state.cleared,
                    tally,
                });
                let cleared = state.cleared;
                state.reported.retain(|&(len, _)| len > cleared);
            }
        }
    }
}

/// Search the lengths `from ..= to` of `family` again on `threads` threads and
/// total them as a block. `None` if Ctrl+C stopped it.
pub fn rerun_block(family: usize, from: usize, to: usize, threads: usize) -> Option<BlockTally> {
    let next = Mutex::new(from);
    let total = Mutex::new(BlockTally::starting(from));
    let halted = || STOP.load(Ordering::Relaxed);
    let stopped = AtomicBool::new(false);
    thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                let mut cache = PowerCache::default();
                loop {
                    let n = {
                        let mut next = lock(&next);
                        let n = *next;
                        *next += 1;
                        n
                    };
                    if n > to {
                        return;
                    }
                    let started = Instant::now();
                    let out = long::search_length(family, n, &mut cache, &halted);
                    if out.stopped {
                        stopped.store(true, Ordering::Relaxed);
                        return;
                    }
                    lock(&total).add(n, &out, started.elapsed().as_secs_f64());
                }
            });
        }
    });
    if stopped.load(Ordering::Relaxed) {
        return None;
    }
    Some(total.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner()))
}

#[cfg(test)]
pub fn family_name(lane: usize) -> &'static str {
    crate::search::FAMILIES[SPARSE_FAMILIES[lane]].name
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Not a check: lengths per second, both families, on 16 threads.
    /// `cargo test --release sparse_rate -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sparse_rate() {
        let runner = Runner::start(16, vec![SparseState::fresh(), SparseState::fresh()]);
        let state = run_until(&runner, 0, 3000);
        let warm = (Instant::now(), runner.snapshot());
        thread::sleep(Duration::from_secs(10));
        let done: usize = runner.snapshot().iter().zip(&warm.1).map(|(now, then)| now.cleared - then.cleared).sum();
        runner.stop();
        println!(
            "{:.0} lengths per second over both families (from {} hex digits)",
            done as f64 / warm.0.elapsed().as_secs_f64(),
            state.cleared
        );
        // Far past the exact range, where each length costs about the same.
        let mut far = SparseState::fresh();
        far.cleared = 1_000_000_000;
        far.block = BlockTally::starting(far.cleared + 1);
        let mut far3 = far.clone();
        far3.cleared += 7;
        far3.block = BlockTally::starting(far3.cleared + 1);
        let runner = Runner::start(16, vec![far.clone(), far3]);
        thread::sleep(Duration::from_secs(2));
        let then = runner.snapshot();
        let started = Instant::now();
        thread::sleep(Duration::from_secs(10));
        let done: usize = runner.snapshot().iter().zip(&then).map(|(now, then)| now.cleared - then.cleared).sum();
        runner.stop();
        println!(
            "{:.0} lengths per second over both families near 1e9 hex digits",
            done as f64 / started.elapsed().as_secs_f64()
        );
    }

    fn run_until(runner: &Runner, lane: usize, cleared: usize) -> SparseState {
        let started = Instant::now();
        while runner.snapshot()[lane].cleared < cleared && started.elapsed() < Duration::from_secs(120) {
            thread::sleep(Duration::from_millis(10));
        }
        runner.snapshot()[lane].clone()
    }

    #[test]
    fn the_runner_clears_lengths_in_order_and_matches_a_rerun() {
        let runner = Runner::start(3, vec![SparseState::fresh(), SparseState::fresh()]);
        run_until(&runner, 0, 2500);
        run_until(&runner, 1, 2500);
        let states = runner.snapshot();
        let events = runner.drain();
        runner.stop();
        for (lane, state) in states.iter().enumerate() {
            assert!(state.cleared >= 2500);
            assert_eq!(state.block.lengths as usize, state.cleared);
            let rerun = rerun_block(SPARSE_FAMILIES[lane], 1, state.cleared, 4).unwrap();
            assert_eq!(
                (state.block.nodes, state.block.leaves, state.block.digest),
                (rerun.nodes, rerun.leaves, rerun.digest),
                "family {}",
                family_name(lane)
            );
        }
        // The one-digit numbers are the first hits of each family.
        let hits: Vec<(usize, String)> = events
            .into_iter()
            .filter_map(|event| match event {
                Event::Hit { family, decimal, .. } => Some((family, decimal)),
                Event::Block { .. } => None,
            })
            .collect();
        assert!(hits.contains(&(0, "1".to_string())) && hits.contains(&(1, "3".to_string())), "{hits:?}");
    }

    #[test]
    fn a_resumed_runner_carries_its_partial_block_forward() {
        let mut partial = SparseState::fresh();
        partial.cleared = 400;
        partial.block = rerun_block(0, 1, 400, 4).unwrap();
        let runner = Runner::start(2, vec![partial, SparseState::fresh()]);
        let state = run_until(&runner, 0, 900);
        runner.stop();
        assert!(state.cleared >= 900);
        assert_eq!(state.block.lengths as usize, state.cleared);
        let whole = rerun_block(0, 1, state.cleared, 4).unwrap();
        assert_eq!((state.block.nodes, state.block.leaves, state.block.digest), (whole.nodes, whole.leaves, whole.digest));
    }
}
