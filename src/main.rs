//! Search for integers that are palindromes in bases 2, 10 and 16.
//!
//! Two searches run together. Families 5, 7, 9 and F walk the pruning tree in
//! `prune`, shared by CPU workers and the GPU, with the 2-adic suffix test and
//! the 5-adic residue tables. Families 1 and 3 walk a much smaller tree in
//! `long`, on their own CPU threads: two choices per free hex digit die out
//! under the same 2-adic test within a few levels, so there is no part to
//! split and no subtree worth sending to the GPU.

mod ab;
mod cpu;
mod gpu;
mod long;
mod proof;
mod prune;
mod search;
mod sha256;
mod sparse;
mod verify;
mod vram;

use cpu::CpuInfo;
use gpu::{Gpu, IntWidth};
use proof::ProofLog;
use search::{
    bench_job, build_part, checkpoint_text, execute_job, gpu_bench_job, hourly_path, load_checkpoint, measure_gpu_rate, measure_rate,
    merge_tallies, prev_path, progress_in, save_checkpoint, segment_bounds, segment_count, tagged_path,
    temp_path, validate_checkpoint, write_durable, Checkpoint, ChosenGpu, Hit, Index, Job, Row, Schedule, SegmentTally,
    Tick, FAMILIES, FINGERPRINT, NO_JOB, STOP,
};
use std::sync::Arc;
use sparse::{SparseState, SPARSE_FAMILIES};
use std::collections::VecDeque;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

struct Config {
    threads: Option<usize>,
    /// Helper threads per GPU, set by hand; `None` to let the startup sweep choose.
    helpers: Option<usize>,
    checkpoint: PathBuf,
    hit: PathBuf,
    proof: PathBuf,
    verify: bool,
    /// Run planted-solution controls instead of searching.
    planted: bool,
    /// Run pruned-vs-unpruned / weak-palindrome agreement instead of searching.
    weak_pal: bool,
    samples: usize,
    gpu: GpuMode,
    gpu_int: Option<IntWidth>,
    /// Levels each GPU searches below each subtree, set by hand; `None` to
    /// let the startup benchmark choose and later jobs adjust it.
    gpu_levels: Option<usize>,
    /// The GPUs to use, by their numbers in the startup list; `None` for all of them.
    gpus: Option<Vec<usize>>,
    /// How families 1 and 3 are scheduled. `0` leaves them out, `100` gives
    /// them every thread and pauses families 5, 7, 9 and F. Any other value
    /// is the same: the startup test chooses parallel threads or bursts.
    /// The number is not a share of the thread count.
    sparse_share: u32,
    priority: cpu::Priority,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuMode {
    /// Use each GPU if the startup test shows it adds at least a tenth to the CPU's rate.
    Auto,
    On,
    Off,
}

struct Settings {
    threads: usize,
    note: String,
    gpus: Vec<ChosenGpu>,
    /// Threads for a families 1 and 3 burst, or the parallel count when `sparse_parallel`.
    sparse_burst_threads: usize,
    /// Families 1 and 3 run beside the GPU instead of in bursts.
    sparse_parallel: bool,
    /// Helper threads per GPU from this launch. `0` when no GPU is searching.
    helpers: usize,
    bench: search::BenchChoice,
}

/// A GPU opened at startup and how messages name it: `GPU` when it is the
/// only one, otherwise `GPU 2` and so on, its place in the startup list.
struct OpenedGpu {
    gpu: Arc<Gpu>,
    label: String,
}

/// A GPU that passed its own speed test, with the shader width it ran fastest at.
struct TestedGpu {
    opened: OpenedGpu,
    width: IntWidth,
}

/// Each GPU's shader width: with `--gpu on` or `--gpu-int` as set, otherwise
/// whichever is faster with the GPU searching alone. A GPU whose test fails
/// is left out. `None` means Ctrl+C was pressed.
fn gpu_widths(config: &Config, gpus: Vec<OpenedGpu>) -> Option<Vec<TestedGpu>> {
    let job = gpu_bench_job();
    // Listed for now so the benchmark job's tables are built on a GPU.
    search::set_gpus(gpus.iter().map(|opened| (opened.gpu.clone(), *opened.gpu.widths().last().unwrap())).collect());
    let mut tested = Vec::new();
    for opened in gpus {
        let label = &opened.label;
        let widths: Vec<IntWidth> = match config.gpu_int {
            Some(width) => vec![width],
            None => opened.gpu.widths(),
        };
        if config.gpu == GpuMode::On {
            let width = *widths.last().unwrap();
            println!("{label}: {} shaders set with --gpu on; GPU speed test skipped.", width.name());
            tested.push(TestedGpu { opened, width });
            continue;
        }
        println!("{label} speed test on the benchmark job, this GPU alone:");
        let mut best: Option<(IntWidth, f64)> = None;
        for width in widths {
            match measure_gpu_rate(&job, &opened.gpu, width, Duration::from_millis(1500)) {
                Ok(Some(rate)) => {
                    println!("  {label} {} shaders: {rate:.3e} nodes/s", width.name());
                    if best.is_none_or(|(_, b)| rate > b) {
                        best = Some((width, rate));
                    }
                }
                Ok(None) => return None,
                Err(error) => println!("  {label} {} shaders: failed ({error})", width.name()),
            }
        }
        match best {
            Some((width, _)) => tested.push(TestedGpu { opened, width }),
            None => println!("{label}: not used; its speed test failed."),
        }
    }
    Some(tested)
}

/// Each timing of the combined startup benchmark: long enough that the GPUs'
/// work, counted as each unit finishes, evens out.
const BENCH_WINDOW: Duration = Duration::from_secs(2);
/// A GPU is kept when the CPU and GPUs together search at least this much
/// faster with it than without it.
const GPU_MIN_GAIN: f64 = 0.10;

/// Thread count and GPUs for this launch. `None` if Ctrl+C was pressed during the benchmark.
/// `rebench` false applies a sweep already stored on `saved`.
fn choose_settings(
    config: &Config,
    cpu: &CpuInfo,
    gpus: Vec<OpenedGpu>,
    saved: Option<&Checkpoint>,
    rebench: bool,
) -> Option<Settings> {
    println!(
        "Search: hex digits are fixed from the outside in, and a subtree is dropped when its known \
         leading decimal digits, reversed, disagree with its known low bits."
    );
    if let Some(levels) = config.gpu_levels {
        for opened in &gpus {
            opened.gpu.set_levels(levels, true);
        }
    }
    if !rebench {
        if let Some(checkpoint) = saved.filter(|checkpoint| checkpoint.bench.saved) {
            return Some(apply_saved_bench(config, gpus, checkpoint));
        }
    }
    let tested = gpu_widths(config, gpus)?;
    let mut settings = if tested.is_empty() {
        search::set_gpus(Vec::new());
        cpu_settings(config, cpu)?
    } else {
        combined_settings(config, cpu, tested)?
    };
    settings.sparse_burst_threads = if settings.sparse_parallel {
        settings.sparse_burst_threads.max(1)
    } else if config.sparse_share == 0 {
        0
    } else {
        sweep_sparse_threads(cpu, saved)?
    };
    settings.bench = search::BenchChoice {
        saved: true,
        sparse_threads: settings.sparse_burst_threads,
        sparse_parallel: settings.sparse_parallel,
        helpers: settings.helpers,
        gpu_levels: settings.gpus.iter().map(|(gpu, _)| gpu.levels()).collect(),
        gpu_width64: settings.gpus.iter().map(|(_, width)| *width == IntWidth::W64).collect(),
    };
    if config.sparse_share >= 100 {
        settings.threads = settings.sparse_burst_threads.max(1);
        settings.note = format!(
            "Families 1 and 3 thread test -> using {} threads; {}",
            settings.threads, settings.note
        );
    }
    Some(settings)
}

/// The thread count with no GPU: set by hand, or the CPU benchmark's fastest.
fn cpu_settings(config: &Config, cpu: &CpuInfo) -> Option<Settings> {
    if let Some(threads) = config.threads {
        let note = format!("{threads} threads set by hand; startup benchmark skipped");
        println!("{note}.");
        return Some(Settings {
            threads,
            note,
            gpus: Vec::new(),
            sparse_burst_threads: 0,
            sparse_parallel: false,
            helpers: 0,
            bench: search::BenchChoice::default(),
        });
    }
    let job = bench_job();
    println!(
        "Startup benchmark on n={} family {}, counting tree nodes per second (results are discarded)...",
        job.n, FAMILIES[job.family_index].name
    );
    let (warmup, window) = (Duration::from_millis(250), Duration::from_secs(1));
    let start_threads = cpu.physical_cores.max(1);
    let limit = (cpu.logical * 2).max(start_threads);
    let results = sweep_threads(&quarter_steps(start_threads, limit), |threads, retest| {
        let rate = measure_rate(&job, threads, warmup, window)?;
        let label = if retest { " (retest)" } else { "" };
        println!("  {threads} threads{label}: {rate:.3e}/s");
        Some(rate)
    })?;
    let (best_threads, _) = best_trial(&results);
    let note = format!("Thread test: {} -> using {best_threads} threads", trials_text(&results));
    println!("{note}");
    Some(Settings {
        threads: best_threads,
        note,
        gpus: Vec::new(),
        sparse_burst_threads: 0,
        sparse_parallel: false,
        helpers: 0,
        bench: search::BenchChoice::default(),
    })
}

fn trials_text(results: &[(usize, f64)]) -> String {
    let trials: Vec<String> = results.iter().map(|(threads, rate)| format!("{threads} = {rate:.2e}/s")).collect();
    trials.join(", ")
}

/// Forced helpers from CLI or `PALSEARCH_HELPERS`.
fn forced_helpers(config: &Config) -> Option<usize> {
    config.helpers.or_else(|| {
        std::env::var("PALSEARCH_HELPERS")
            .ok()
            .and_then(|text| text.parse().ok())
            .map(gpu::clamp_helpers)
    })
}

/// The thread count and GPUs from one benchmark with the GPUs searching all
/// along. Helpers are swept first, with no dense CPU threads, from 2 up by 2
/// until more of them stop making the search faster. The dense-thread sweep
/// then runs at that helper count, so a worker is added only when it does not
/// slow the helpers that are already feeding the GPU. Then the level sweep
/// and the per-GPU keep/skip.
fn combined_settings(config: &Config, cpu: &CpuInfo, tested: Vec<TestedGpu>) -> Option<Settings> {
    let job = gpu_bench_job();
    // Helpers need CPU time to keep the GPU fed, so the best worker count can
    // sit far below one thread per core: start low and take fifth-steps.
    let limit = (cpu.logical * 2).max(cpu.physical_cores);
    let mut steps = fifth_steps(cpu.logical.max(1), limit);
    if config.threads.is_none() && !tested.is_empty() {
        let mut head = vec![0usize, 1, 2];
        head.retain(|n| *n <= limit && !steps.contains(n));
        head.append(&mut steps);
        steps = head;
    }
    let count = tested.len();
    let gpu_words = if count == 1 { "the GPU".to_string() } else { format!("all {count} GPUs") };
    search::set_gpus(tested.iter().map(|t| (t.opened.gpu.clone(), t.width)).collect());
    println!(
        "Startup benchmark on n={} family {} with {gpu_words} searching too, counting tree nodes per second for the \
         CPU and GPUs together (results are discarded)...",
        job.n, FAMILIES[job.family_index].name
    );
    let measured = search::bench_together(&job, config.threads.unwrap_or(limit), |bench| {
        let running = bench.wait_for_gpus(Duration::from_secs(60));
        if running < count {
            println!("  only {running} of the GPUs started searching");
        }
        let all_on = vec![true; count];
        let helpers = match forced_helpers(config) {
            Some(n) => {
                search::set_all_helpers(n);
                println!("  {n} helpers set by hand (all GPUs)");
                n
            }
            None => {
                println!("Helper test with {gpu_words} searching and no dense CPU threads:");
                let (picked, tried) = sweep_helpers(|n, retest| {
                    search::set_all_helpers(n);
                    let rate = bench.rate(0, &all_on, BENCH_WINDOW)?;
                    let label = if retest { " (retest)" } else { "" };
                    println!("  {n} helpers{label}: {rate:.3e}/s");
                    Some(rate)
                })?;
                search::set_all_helpers(picked);
                println!("Helpers: {} -> using {picked}", trials_text(&tried));
                picked
            }
        };
        let results = match config.threads {
            Some(threads) => {
                let rate = bench.rate(threads, &all_on, BENCH_WINDOW)?;
                println!("  {threads} threads (set by hand): {rate:.3e}/s");
                vec![(threads, rate)]
            }
            None => sweep_threads(&steps, |threads, retest| {
                let rate = bench.rate(threads, &all_on, BENCH_WINDOW)?;
                let label = if retest { " (retest)" } else { "" };
                println!("  {threads} threads{label}: {rate:.3e}/s");
                Some(rate)
            })?,
        };
        let (best, _) = best_trial(&results);
        let mut levels = Vec::new();
        for gpu in &tested {
            let (label, card) = (&gpu.opened.label, &gpu.opened.gpu);
            if config.gpu_levels.is_some() {
                levels.push((card.levels(), Vec::new()));
                continue;
            }
            if !bench.restart(Duration::from_secs(45)) {
                if STOP.load(Ordering::Relaxed) {
                    return None;
                }
                println!("  {label}: keeping {} levels (GPU did not restart for the level test)", card.levels());
                levels.push((card.levels(), Vec::new()));
                continue;
            }
            let picked = sweep_levels(card.levels(), |count| {
                card.set_levels(count, false);
                if !bench.restart(Duration::from_secs(45)) {
                    if STOP.load(Ordering::Relaxed) {
                        return None;
                    }
                    println!("  {label} did not start again with {count} levels");
                    return Some(0.0);
                }
                let rate = bench.rate(best, &all_on, BENCH_WINDOW)?;
                println!("  {label}, {count} levels per subtree: {rate:.3e}/s");
                Some(rate)
            })?;
            card.set_levels(picked.0, false);
            levels.push(picked);
        }
        if config.gpu_levels.is_none() && !bench.restart(Duration::from_secs(60)) && STOP.load(Ordering::Relaxed) {
            return None;
        }
        let mut without = Vec::new();
        if config.gpu == GpuMode::Auto {
            for (i, gpu) in tested.iter().enumerate() {
                let mut on = all_on.clone();
                on[i] = false;
                let rate = bench.rate(best, &on, BENCH_WINDOW)?;
                println!("  {best} threads without {}: {rate:.3e}/s", gpu.opened.label);
                without.push(rate);
            }
        }
        Some((helpers, results, without, levels))
    })?;
    let (helpers, results, without, levels) = measured;
    let (best_threads, best_rate) = best_trial(&results);

    let mut gpus = Vec::new();
    let mut notes = Vec::new();
    notes.push(format!(
        "helpers: {helpers}{}",
        if forced_helpers(config).is_some() { " (set by hand)" } else { "" }
    ));
    for (i, TestedGpu { opened, width }) in tested.into_iter().enumerate() {
        let label = &opened.label;
        match levels.get(i) {
            Some((count, tried)) if !tried.is_empty() => {
                println!("{label}: searching {count} levels below each subtree.");
                notes.push(format!("{label} levels: {} -> {count}", trials_text(tried)));
            }
            Some((count, _)) => notes.push(format!("{label} levels: {count} (set by hand)")),
            None => {}
        }
        match without.get(i) {
            None => {
                notes.push(format!("{label} {} (set by hand)", width.name()));
                gpus.push((opened.gpu, width));
            }
            Some(&rate) => {
                let gain = if rate > 0.0 { best_rate / rate - 1.0 } else { f64::INFINITY };
                if gain >= GPU_MIN_GAIN {
                    println!("{label}: using {} shaders; the search is {:.0}% faster with it.", width.name(), gain * 100.0);
                    notes.push(format!("{label} {} adds {:.0}%", width.name(), gain * 100.0));
                    gpus.push((opened.gpu, width));
                } else {
                    println!(
                        "{label}: not used; the search is only {:.0}% faster with it (at least {:.0}% needed).",
                        gain * 100.0,
                        GPU_MIN_GAIN * 100.0
                    );
                    notes.push(format!("{label} skipped (adds {:.0}%)", gain * 100.0));
                }
            }
        }
    }
    let how = match config.threads {
        Some(threads) => format!("{threads} threads set by hand"),
        None => format!("Thread test with {gpu_words} searching: {} -> using {best_threads} threads", trials_text(&results)),
    };
    let (dense_threads, parallel_threads, parallel) = if config.sparse_share == 0 {
        (best_threads, 0, false)
    } else {
        place_sparse(&results)
    };
    let note = format!("{how}; {}", notes.join(", "));
    println!("{note}");
    Some(Settings {
        threads: dense_threads,
        note,
        gpus,
        sparse_burst_threads: parallel_threads,
        sparse_parallel: parallel,
        helpers,
        bench: search::BenchChoice::default(),
    })
}

/// 0 CPU threads beside the GPU is the burst setting when it is clearly faster.
/// A count that stays within 5% of that rate is given to families 1 and 3 instead.
fn place_sparse(results: &[(usize, f64)]) -> (usize, usize, bool) {
    const FLAT: f64 = 0.05;
    let (best_threads, _) = best_trial(results);
    let Some(alone) = results.iter().find(|(threads, _)| *threads == 0).map(|(_, rate)| *rate) else {
        return (best_threads, 0, false);
    };
    let helped = results
        .iter()
        .filter(|(threads, rate)| *threads >= 1 && *rate > alone * (1.0 + FLAT))
        .max_by(|a, b| a.1.total_cmp(&b.1));
    if let Some(&(threads, rate)) = helped {
        println!(
            "  {threads} CPU threads are faster than the GPU alone ({rate:.3e}/s vs {alone:.3e}/s); they stay on the dense search."
        );
        return (threads, 0, false);
    }
    let flat = results
        .iter()
        .filter(|(threads, rate)| *threads >= 1 && *rate >= alone * (1.0 - FLAT))
        .map(|(threads, _)| *threads)
        .max();
    if let Some(threads) = flat {
        println!(
            "  GPU rate stays within 5% with up to {threads} CPU threads; families 1 and 3 will use them in parallel."
        );
        return (0, threads, true);
    }
    println!("  0 CPU threads is faster than 1 or more; families 1 and 3 will run in bursts.");
    (0, 0, false)
}

/// Use the sweep stored on the save: no thread test and no level test.
fn apply_saved_bench(config: &Config, gpus: Vec<OpenedGpu>, checkpoint: &Checkpoint) -> Settings {
    // `--helpers` wins. A save from before the helper sweep leaves this 0 and
    // the GPU keeps the count it opened with.
    let helpers = forced_helpers(config).or((checkpoint.bench.helpers > 0).then_some(checkpoint.bench.helpers));
    if let Some(n) = helpers {
        for opened in &gpus {
            opened.gpu.set_helpers(n);
        }
    }
    let mut chosen = Vec::new();
    for (i, opened) in gpus.into_iter().enumerate() {
        let levels = config.gpu_levels.or_else(|| checkpoint.bench.gpu_levels.get(i).copied());
        if let Some(levels) = levels {
            opened.gpu.set_levels(levels, false);
        }
        let width = match config.gpu_int {
            Some(width) => width,
            None => match checkpoint.bench.gpu_width64.get(i).copied() {
                Some(true) if opened.gpu.int64 => IntWidth::W64,
                Some(false) => IntWidth::W32,
                _ => {
                    if opened.gpu.int64 {
                        IntWidth::W64
                    } else {
                        IntWidth::W32
                    }
                }
            },
        };
        chosen.push((opened.gpu, width));
    }
    let threads = config.threads.unwrap_or(checkpoint.threads);
    let note = if checkpoint.thread_note.is_empty() {
        format!("{threads} threads from the saved bench")
    } else {
        format!("Saved bench: {}", checkpoint.thread_note)
    };
    println!("{note}.");
    let families = if checkpoint.bench.sparse_parallel {
        format!("{} threads in parallel", checkpoint.bench.sparse_threads)
    } else if checkpoint.bench.sparse_threads > 0 {
        format!("bursts of {} threads", checkpoint.bench.sparse_threads)
    } else {
        "no threads saved for them".to_string()
    };
    println!("Families 1 and 3: {families}.");
    Settings {
        threads,
        note,
        gpus: chosen,
        sparse_burst_threads: checkpoint.bench.sparse_threads,
        sparse_parallel: checkpoint.bench.sparse_parallel,
        helpers: helpers.unwrap_or(0),
        bench: checkpoint.bench.clone(),
    }
}

/// CPU-only thread sweep for families 1 and 3. The GPU is not searching.
/// Progress made here is thrown away; the saved frontier is unchanged.
fn sweep_sparse_threads(cpu: &CpuInfo, saved: Option<&Checkpoint>) -> Option<usize> {
    let states = match saved {
        Some(checkpoint) if !checkpoint.sparse.is_empty() => checkpoint.sparse.clone(),
        _ => vec![SparseState::fresh(); SPARSE_FAMILIES.len()],
    };
    let start = states.iter().map(|state| state.cleared + 1).min().unwrap_or(1);
    println!(
        "Families 1 and 3 thread test from hex length {start}, GPU idle (results are discarded)..."
    );
    let limit = (cpu.logical * 2).max(cpu.physical_cores).max(1);
    let mut steps = quarter_steps(cpu.physical_cores.max(1), limit);
    for n in [4usize, 2, 1] {
        if n <= limit && !steps.contains(&n) {
            steps.insert(0, n);
        }
    }
    let window = Duration::from_secs(1);
    let results = sweep_threads(&steps, |threads, retest| {
        let runner = sparse::Runner::start_at(threads, states.clone(), false);
        let started = Instant::now();
        while started.elapsed() < window && !STOP.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(20));
        }
        let nodes = runner.nodes();
        let _ = runner.stop();
        if STOP.load(Ordering::Relaxed) {
            return None;
        }
        let rate = nodes as f64 / started.elapsed().as_secs_f64().max(1e-9);
        let label = if retest { " (retest)" } else { "" };
        println!("  families 1 and 3, {threads} threads{label}: {rate:.3e}/s");
        Some(rate)
    })?;
    let (best, _) = best_trial(&results);
    println!("Families 1 and 3 will use {best} threads ({}).", trials_text(&results));
    Some(best)
}

/// The CPU-only sweep's big steps: from `start`, up a quarter at a time (at
/// least 1), to `limit`.
fn quarter_steps(start: usize, limit: usize) -> Vec<usize> {
    let mut steps = vec![start.max(1)];
    while let Some(&last) = steps.last().filter(|&&last| last < limit) {
        steps.push((last + last.div_ceil(4)).min(limit));
    }
    steps
}

/// The sweep's big steps with GPUs searching: a fifth of the CPU's `threads`
/// at a time, rounded to the nearest whole thread (at least 1), to `limit`.
fn fifth_steps(threads: usize, limit: usize) -> Vec<usize> {
    let mut steps: Vec<usize> = Vec::new();
    for k in 1.. {
        let step = ((2 * k * threads + 5) / 10).clamp(1, limit);
        if steps.last() != Some(&step) {
            steps.push(step);
        }
        if step >= limit {
            break;
        }
    }
    steps
}

/// The thread counts tried by the startup benchmark and their rates, in the
/// order tried. Counts go up through the big `steps` while the rate keeps
/// rising. Once a step is slower, the peak lies somewhere between the step
/// before last and that slower step, so the sweep goes back to the step before
/// last and climbs one thread at a time until the rate falls. A rate lower
/// than the last is measured twice and the better kept, as one-second trials
/// vary by a percent or so. `measure` gets the thread count and whether it is
/// a retest; `None` if Ctrl+C stopped it.
fn sweep_threads(steps: &[usize], mut measure: impl FnMut(usize, bool) -> Option<f64>) -> Option<Vec<(usize, f64)>> {
    let mut results: Vec<(usize, f64)> = Vec::new();
    let mut trial = |threads: usize, previous: Option<f64>, results: &mut Vec<(usize, f64)>| -> Option<f64> {
        if let Some(&(_, rate)) = results.iter().find(|(tried, _)| *tried == threads) {
            return Some(rate);
        }
        let mut rate = measure(threads, false)?;
        if previous.is_some_and(|previous| rate < previous) {
            rate = rate.max(measure(threads, true)?);
        }
        results.push((threads, rate));
        Some(rate)
    };

    let mut coarse: Vec<(usize, f64)> = Vec::new();
    let mut slower = None;
    for &threads in steps {
        let previous = coarse.last().map(|&(_, rate)| rate);
        let rate = trial(threads, previous, &mut results)?;
        coarse.push((threads, rate));
        if previous.is_some_and(|previous| rate < previous) {
            slower = Some(threads);
            break;
        }
    }

    if let Some(slower) = slower {
        // `coarse` ends ..., before last, last, slower.
        let from = coarse.len().checked_sub(3).map(|i| coarse[i]);
        let (mut threads, mut previous) = match from {
            Some((threads, rate)) => (threads + 1, rate),
            None => (coarse[0].0 + 1, coarse[0].1),
        };
        while threads < slower {
            let rate = trial(threads, Some(previous), &mut results)?;
            if rate < previous {
                break;
            }
            previous = rate;
            threads += 1;
        }
    }
    Some(results)
}

/// A step up in helpers has to beat the kept count by this much. Less than
/// that is the plateau: the extra threads are not worth the CPU they take.
const HELPER_GAIN: f64 = 0.05;

/// Helper threads per GPU, and every count tried with its rate. Starts at 2
/// and climbs by 2, with no upper limit, while each step is more than
/// `HELPER_GAIN` faster than the last one kept. A step that is not is timed
/// twice, and the climb stops if the better of the two still is not. The
/// count kept is the last one that earned its place, so a weaker GPU stops
/// at 2 or 4 and a CPU with hundreds of cores can keep going.
fn sweep_helpers(mut measure: impl FnMut(usize, bool) -> Option<f64>) -> Option<(usize, Vec<(usize, f64)>)> {
    let mut tried = Vec::new();
    let mut helpers = 2usize;
    let mut kept = measure(helpers, false)?;
    tried.push((helpers, kept));
    while let Some(next) = helpers.checked_add(2) {
        let mut rate = measure(next, false)?;
        if rate <= kept * (1.0 + HELPER_GAIN) {
            rate = rate.max(measure(next, true)?);
        }
        tried.push((next, rate));
        if rate <= kept * (1.0 + HELPER_GAIN) {
            break;
        }
        helpers = next;
        kept = rate;
    }
    Some((helpers, tried))
}

/// Rates this close count as the same in the level test: about the spread of
/// one timing to the next.
const LEVEL_TIE: f64 = 0.02;

/// The level count for one GPU, and the counts tried with their rates.
/// From `start` it tries a level more at a time while the rate stays within
/// `LEVEL_TIE` of the best so far; if the first level more is slower, it
/// tries fewer instead while each is clearly faster. It picks the fewest
/// levels within `LEVEL_TIE` of the fastest: a level more can look fine on
/// the clean startup job but slow a real shared job, where edge pieces and
/// overflows hurt more. `measure` gets a level count; `None` if Ctrl+C was
/// pressed.
fn sweep_levels(start: usize, mut measure: impl FnMut(usize) -> Option<f64>) -> Option<(usize, Vec<(usize, f64)>)> {
    let fastest = |tried: &[(usize, f64)]| tried.iter().map(|&(_, rate)| rate).fold(f64::MIN, f64::max);
    let start = start.clamp(gpu::MIN_LEVELS, gpu::MAX_LEVELS);
    let mut tried = vec![(start, measure(start)?)];
    let mut deeper = start + 1;
    while deeper <= gpu::MAX_LEVELS {
        let rate = measure(deeper)?;
        tried.push((deeper, rate));
        if rate < fastest(&tried) * (1.0 - LEVEL_TIE) {
            break;
        }
        deeper += 1;
    }
    if deeper == start + 1 {
        let mut fewer = start - 1;
        while fewer >= gpu::MIN_LEVELS {
            let before = fastest(&tried);
            let rate = measure(fewer)?;
            tried.push((fewer, rate));
            if rate <= before * (1.0 + LEVEL_TIE) {
                break;
            }
            fewer -= 1;
        }
    }
    let top = fastest(&tried);
    let pick = tried.iter().filter(|&&(_, rate)| rate >= top * (1.0 - LEVEL_TIE)).map(|&(count, _)| count).min().unwrap_or(start);
    Some((pick, tried))
}

/// The fastest `(threads, rate)`, the fewer threads on a tie.
fn best_trial(results: &[(usize, f64)]) -> (usize, f64) {
    results.iter().copied().fold((0, f64::MIN), |best, trial| {
        if trial.1 > best.1 || (trial.1 == best.1 && trial.0 < best.0) {
            trial
        } else {
            best
        }
    })
}

/// Open every GPU unless `--gpu off`, printing what was found, and keep those
/// `--gpus` picks and that can run `--gpu-int`'s shader width.
fn open_gpus(config: &Config) -> Vec<OpenedGpu> {
    if config.gpu == GpuMode::Off {
        println!("GPU: off (--gpu off).");
        return Vec::new();
    }
    let (found, problems) = Gpu::open_all();
    for problem in &problems {
        println!("GPU: could not open {problem}.");
    }
    if found.is_empty() {
        println!("GPU: none usable; searching on the CPU.");
        if config.gpus.is_some() {
            eprintln!("--gpus picks GPUs, but none could be opened.");
            std::process::exit(2);
        }
        return Vec::new();
    }
    let one = found.len() == 1;
    let label = |i: usize| if one { "GPU".to_string() } else { format!("GPU {}", i + 1) };
    for (i, gpu) in found.iter().enumerate() {
        for line in gpu.report_as(&label(i)) {
            println!("{line}");
        }
        println!("{}", gpu.memory_report(&label(i), search::cut_memory() as u64));
    }
    if let Some(picked) = &config.gpus {
        if let Some(&bad) = picked.iter().find(|&&number| number == 0 || number > found.len()) {
            eprintln!("--gpus {bad}: there {} only {} GPU{} (numbered from 1).", if one { "is" } else { "are" }, found.len(), if one { "" } else { "s" });
            std::process::exit(2);
        }
    }
    let mut opened = Vec::new();
    for (i, gpu) in found.into_iter().enumerate() {
        if config.gpus.as_ref().is_some_and(|picked| !picked.contains(&(i + 1))) {
            println!("{}: not used (left out by --gpus).", label(i));
            continue;
        }
        if config.gpu_int == Some(IntWidth::W64) && !gpu.int64 {
            println!("{}: not used; --gpu-int 64 needs 64-bit shader integers, which it does not offer.", label(i));
            continue;
        }
        opened.push(OpenedGpu { gpu: Arc::new(gpu), label: label(i) });
    }
    if opened.is_empty() && config.gpu_int == Some(IntWidth::W64) {
        eprintln!("--gpu-int 64 needs 64-bit shader integers, which no GPU picked offers.");
        std::process::exit(2);
    }
    opened
}

fn main() {
    let config = match parse_args() {
        Ok(config) => config,
        Err(message) => {
            eprintln!("{message}");
            eprintln!("Run with --help for usage.");
            std::process::exit(2);
        }
    };

    install_ctrl_handler();
    // Before the benchmark, so the thread count is chosen at the priority the search runs at.
    match cpu::set_priority(config.priority) {
        Ok(()) => println!("Priority: {} (--priority to change).", config.priority.name()),
        Err(error) => println!("Priority: could not set {} ({error}); left as it was.", config.priority.name()),
    }
    if config.verify || config.planted || config.weak_pal {
        let threads = config
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
        let mut code = 0i32;
        if config.verify {
            code |= verify::run(&config.proof, config.samples, threads);
        }
        if config.planted {
            code |= prune::run_planted(threads);
            code |= gpu::run_planted(threads);
        }
        if config.weak_pal {
            code |= prune::run_weak_pal(threads);
        }
        std::process::exit(code);
    }
    // Held for the rest of main so sleep cannot interrupt a long search.
    let _stay_awake = cpu::stay_awake();
    println!("Sleep: system kept awake while this runs (display can still turn off).");
    let vt = enable_virtual_terminal();

    let cpu = cpu::detect();
    for line in cpu.report() {
        println!("{line}");
    }
    println!();

    let (mut proof, notes) = match ProofLog::open(&config.proof, &local_date_time(), &local_stamp()) {
        Ok(opened) => opened,
        Err(err) => {
            eprintln!(
                "Could not open the proof log {} ({err}). Stopping so that no work goes unrecorded.",
                config.proof.display()
            );
            std::process::exit(1);
        }
    };
    for note in notes {
        println!("{note}");
    }

    let Some((saved, rebench)) = saved_search(&config.checkpoint, &proof) else {
        return;
    };
    if STOP.load(Ordering::Relaxed) {
        return;
    }

    let gpus = open_gpus(&config);
    let Some(Settings {
        threads,
        note,
        gpus,
        sparse_burst_threads,
        sparse_parallel,
        bench,
        ..
    }) = choose_settings(&config, &cpu, gpus, saved.as_ref(), rebench)
    else {
        println!("Stopped during the startup benchmark.");
        return;
    };
    // 0 leaves families 1 and 3 out. 100 gives them every thread and pauses
    // the dense families. Any other value follows the bench: either parallel
    // lowest-priority threads beside the GPU, or bursts between hex lengths
    // plus one lowest-priority thread. The percent is not a thread split.
    let (sparse_threads, mut dense_threads, burst_threads) = if config.sparse_share >= 100 {
        (threads.max(1), 0, 0)
    } else if config.sparse_share == 0 {
        (0, threads, 0)
    } else if sparse_parallel {
        (sparse_burst_threads.max(1), 0, 0)
    } else {
        (0, threads, sparse_burst_threads.max(1))
    };
    // --sparse-share 100 pauses the dense families, so the GPUs have nothing to join.
    // A startup result of 0 dense threads keeps the GPUs and searches with them alone.
    let gpus = if config.sparse_share >= 100 { Vec::new() } else { gpus };
    let gpu_names: Vec<String> = gpus.iter().map(|(gpu, width)| format!("{} {}", gpu.name, width.name())).collect();
    let gpu_text = match gpu_names.len() {
        0 => String::new(),
        1 => format!(" and the GPU ({})", gpu_names[0]),
        count => format!(" and {count} GPUs ({})", gpu_names.join(", ")),
    };
    search::set_gpus(gpus);
    let sparse_mode = if config.sparse_share == 0 {
        "left out".to_string()
    } else if config.sparse_share >= 100 {
        format!("{sparse_threads} threads, these families only")
    } else if sparse_parallel {
        format!("{sparse_threads} threads in parallel, lowest priority")
    } else {
        format!("bursts of {burst_threads} threads after each hex length, plus 1 lowest-priority thread beside the GPU")
    };
    println!(
        "Families 1 and 3: {sparse_mode} ({}% share, --sparse-share). \
         Families 5, 7, 9 and F: {dense_threads} threads{gpu_text}.",
        config.sparse_share
    );

    let (start_job, saved_job, prior_secs, prior_hits, mut schedule) = if let Some(checkpoint) = saved {
        println!(
            "Resuming at hex length {}, family {}.",
            checkpoint.n, checkpoint.family
        );
        check_proof_link(&checkpoint, &proof);
        (
            checkpoint.job_index,
            Some(checkpoint.clone()),
            checkpoint.searched_secs,
            checkpoint.hits,
            checkpoint.schedule.clone(),
        )
    } else {
        mark_new_search(&config.hit);
        if proof.lines() > 1 {
            proof.record("new_search", &[("at", local_date_time())]);
        }
        (0usize, None, 0u64, 0u64, Schedule::new())
    };
    println!("Progress by family:");
    for line in schedule.report() {
        println!("{line}");
    }
    proof.record(
        "session",
        &[
            ("started", local_date_time()),
            ("version", env!("CARGO_PKG_VERSION").to_string()),
            ("exe_sha256", exe_sha256()),
            ("cpu", cpu.brand.clone()),
            ("arch", cpu.arch.clone()),
            ("threads", threads.to_string()),
            ("dense_threads", dense_threads.to_string()),
            ("sparse_threads", sparse_threads.to_string()),
            ("sparse_share", config.sparse_share.to_string()),
            ("gpu", if gpu_names.is_empty() { "none".to_string() } else { gpu_names.join(", ") }),
            ("from_job", start_job.to_string()),
        ],
    );

    println!(
        "Searching forever from 1 hex digit up. Each family goes up one length at a time. Families 5, 7, 9 \
         and F stay level with each other (the furthest behind goes next)."
    );
    println!(
        "Each hit is added to {} and the search keeps going. Ctrl+C saves and stops.",
        config.hit.display()
    );
    let thread_label_for = |dense: usize| {
        if burst_threads > 0 {
            format!("{dense} main + bursts of {burst_threads} for families 1 and 3")
        } else {
            format!("{dense} main + {sparse_threads} for families 1 and 3")
        }
    };
    let mut thread_label = thread_label_for(dense_threads);

    let sparse_states = match &saved_job {
        Some(saved) => saved.sparse.clone(),
        None => vec![SparseState::fresh(); SPARSE_FAMILIES.len()],
    };
    let mut side = if sparse_parallel {
        SparseSide::start_idle(sparse_threads, sparse_states)
    } else if burst_threads > 0 {
        SparseSide::start_idle(1, sparse_states)
    } else {
        SparseSide::start(sparse_threads, sparse_states)
    };
    let mut saver = Saver::new(config.checkpoint.clone(), prior_secs, proof);
    let mut hits = prior_hits;
    let mut resume = saved_job;
    let mut job_index = start_job;
    let mut dashboard = Dashboard::open(vt);
    let mut sparse_speed = SparseSpeed::new(&side.states(), side.nodes());

    let gpu_search = search::gpu_count() > 0;
    while dense_threads > 0 || gpu_search {
        let give = search::take_dense_giveback();
        if give > 0 && dense_threads > 0 {
            let drop_n = give.min(dense_threads);
            dense_threads -= drop_n;
            thread_label = thread_label_for(dense_threads);
            crate::note(format!(
                "Families 5, 7, 9 and F drop to {dense_threads} CPU threads; the GPU took {drop_n} more helpers."
            ));
        }
        let next = match &resume {
            Some(saved) if saved.family == NO_JOB => None,
            Some(saved) => search::family_index(&saved.family).map(|family| (family, saved.n, saved.part)),
            None => schedule.next_job(),
        };
        let Some((family_index, n, part)) = next else {
            break;
        };
        let job = build_part(family_index, n, part);
        let part_label =
            if job.parts > 1 { format!(" part {} of {}", job.part + 1, job.parts) } else { String::new() };
        let fresh = || {
            (
                vec![(0, job.count, 0)],
                vec![SegmentTally::default(); segment_count(job.count)],
                Vec::new(),
                0.0,
            )
        };
        let (ranges, prior_segments, mut hit_at, prior_job_secs) = match resume.take() {
            Some(saved) => {
                let mut segments = saved.segments;
                if saved.fingerprint != FINGERPRINT {
                    crate::note(format!(
                        "The save's fingerprints are of the {} kind; this version records {FINGERPRINT}. Work \
                         already done in this job stays done but is logged as unproven.",
                        saved.fingerprint
                    ));
                    segments = vec![SegmentTally::default(); segment_count(job.count)];
                }
                (saved.ranges, segments, saved.hit_at, saved.job_secs)
            }
            None => fresh(),
        };
        let job_started = Instant::now();
        let job_secs = || prior_job_secs + job_started.elapsed().as_secs_f64();
        let checkpoint_now = |ranges: &[Row],
                              segments: &[SegmentTally],
                              hit_at: &[Index],
                              hits: u64,
                              sparse: &[SparseState],
                              schedule: &Schedule| {
            let mut checkpoint =
                make_checkpoint(threads, &note, job_index, &job, ranges, segments, hit_at, hits, schedule, job_secs());
            set_sparse(&mut checkpoint, sparse);
            checkpoint.bench = bench.clone();
            checkpoint
        };

        if STOP.load(Ordering::Relaxed) {
            let sparse = side.finish(&mut saver, &config.hit, &mut hits);
            dashboard.close();
            stop(&mut saver, checkpoint_now(&ranges, &prior_segments, &hit_at, hits, &sparse, &schedule), hits);
            return;
        }
        side.pump(&mut saver, &config.hit, &mut hits);
        saver.save(checkpoint_now(&ranges, &prior_segments, &hit_at, hits, &side.states(), &schedule), false);

        let family = FAMILIES[job.family_index].name;
        if job.skip {
            // A dead part usually starts a run of them: long lengths are
            // mostly dead parts. The whole run is ruled out on one line.
            let to = if job.dead && job.parts > 1 { search::dead_run_end(family_index, n, part) } else { part + 1 };
            // Every skipped run shows in the log, numbered as the dashboard numbers parts.
            let message = if job.parts > 1 {
                let span = if to > part + 1 { format!("parts {} to {}", part + 1, to) } else { format!("part {}", part + 1) };
                let reason = job.filter_desc.strip_prefix("skip: ").unwrap_or(&job.filter_desc);
                format!("Family {family} at {} hex digits {span} of {} skipped ({reason}).", job.n, job.parts)
            } else {
                format!("Family {family} at {} hex digits: {}", job.n, job.filter_desc)
            };
            crate::note(message);
            let total_secs = saver.searched_secs().round() as u64;
            let mut fields = job_fields(job_index, &job);
            if to > part + 1 {
                fields.push(("to", to.to_string()));
            }
            fields.extend([
                ("count", job.count.to_string()),
                ("reason", job.filter_desc.clone()),
                ("total_secs", total_secs.to_string()),
                ("total_hits", hits.to_string()),
            ]);
            saver.proof.record("skip", &fields);
            schedule.skip_parts(family_index, n, part, to);
            job_index += 1;
            continue;
        }

        if !dashboard.on {
            println!("n={} family {family}{part_label}  {} candidates  {}", job.n, job.count, job.filter_desc);
        }
        let mut clock = JobClock::new();
        let mut status_rows = 0usize;
        let known_hits = hit_at.clone();
        // Expected seconds for this length's parts after this one (fixed for the job).
        let after_secs = schedule.parts_after(family_index);

        let outcome = execute_job(&job, &ranges, &known_hits, dense_threads, |tick| {
            let mut found = !tick.hits.is_empty();
            if found {
                for hit in &tick.hits {
                    hits += 1;
                    hit_at.push(hit.index);
                    let searched = saver.searched_secs();
                    let mut fields = job_fields(job_index, &job);
                    fields.push(("index", hit.index.to_string()));
                    fields.extend(record_hit(&config.hit, hit, hits, searched));
                    fields.push(("number", hits.to_string()));
                    fields.push(("total_secs", (searched.round() as u64).to_string()));
                    saver.proof.record("hit", &fields);
                }
                status_rows = 0;
            }
            if side.pump(&mut saver, &config.hit, &mut hits) {
                found = true;
                status_rows = 0;
            }
            let segments = merge_tallies(&prior_segments, &tick.tallies);
            let sparse = side.states();
            saver.save(checkpoint_now(&tick.ranges, &segments, &hit_at, hits, &sparse, &schedule), found);
            if let Some(notice) = saver.notice.take() {
                crate::note(notice);
                status_rows = 0;
            }
            if dashboard.on {
                let job_now = job_view(Paint(true), &job, job_index, tick, &mut clock, after_secs);
                let sparse_rates = sparse_speed.update(&sparse, side.nodes());
                let view = DashboardView {
                    total_speed: (job_now.rates.0 + sparse_rates.nodes_now, job_now.rates.1 + sparse_rates.nodes_average),
                    job: Some(job_now),
                    cpu_name: &cpu.brand,
                    dense_waiting: false,
                    sparse_waiting: false,
                    idle: "",
                    schedule: &schedule,
                    dense_threads,
                    gpu_threads: search::gpu_threads(),
                    gpu_levels: search::gpu_levels(),
                    sparse_speed: sparse_rates,
                    sparse: &sparse,
                    sparse_threads: if burst_threads > 0 { 1 } else { sparse_threads },
                    searched_secs: saver.searched_secs(),
                    last_save: &saver.last_write_label,
                    hits,
                };
                dashboard.draw(&view);
            } else {
                draw_status(
                    vt,
                    &thread_label,
                    &job,
                    job_index,
                    tick,
                    saver.searched_secs(),
                    &saver.last_write_label,
                    hits,
                    &sparse_label(&sparse),
                    &mut clock,
                    after_secs,
                    &mut status_rows,
                );
            }
        });

        if !dashboard.on {
            println!();
            println!(
                "n={} family {}{part_label} covered {} candidates by testing {} tree nodes.",
                job.n, FAMILIES[job.family_index].name, outcome.checked, outcome.nodes
            );
        }

        let segments = merge_tallies(&prior_segments, &outcome.tallies);
        if outcome.stopped || STOP.load(Ordering::Relaxed) {
            let sparse = side.finish(&mut saver, &config.hit, &mut hits);
            dashboard.close();
            stop(&mut saver, checkpoint_now(&outcome.ranges, &segments, &hit_at, hits, &sparse, &schedule), hits);
            return;
        }
        let secs = job_secs();
        record_job(&mut saver, job_index, &job, &segments, hit_at.len(), hits, secs);
        if schedule.finish(family_index, n, part, Some(secs)) {
            let length_secs = schedule.families[family_index].recent.last().map_or(secs, |&(_, total)| total);
            crate::note(format!(
                "Family {family} cleared through {n} hex digits ({}, {} nodes).",
                format_duration(length_secs),
                count(outcome.nodes as f64)
            ));
            if burst_threads > 0 && length_secs > 0.0 {
                let limit = Duration::from_secs_f64(length_secs * 0.02);
                crate::note(format!(
                    "Families 1 and 3 for {} on {burst_threads} threads (2% of this length).",
                    format_duration(limit.as_secs_f64())
                ));
                let held = side.finish(&mut saver, &config.hit, &mut hits);
                let (states, events, stopped) = sparse::Runner::burst(burst_threads, held, limit, |snap, nodes| {
                    if !dashboard.on {
                        return;
                    }
                    let rates = sparse_speed.update(snap, nodes);
                    let view = DashboardView {
                        total_speed: (0.0, rates.nodes_average),
                        job: None,
                        cpu_name: &cpu.brand,
                        dense_waiting: true,
                        sparse_waiting: false,
                        idle: "waiting turn",
                        schedule: &schedule,
                        dense_threads,
                        gpu_threads: 0,
                        gpu_levels: Vec::new(),
                        sparse_speed: rates,
                        sparse: snap,
                        sparse_threads: burst_threads,
                        searched_secs: saver.searched_secs(),
                        last_save: &saver.last_write_label,
                        hits,
                    };
                    dashboard.draw(&view);
                });
                log_sparse_events(events, &mut saver, &config.hit, &mut hits);
                side = SparseSide::start_idle(1, states);
                let sparse = side.states();
                saver.save(
                    checkpoint_now(&outcome.ranges, &segments, &hit_at, hits, &sparse, &schedule),
                    false,
                );
                if stopped || STOP.load(Ordering::Relaxed) {
                    dashboard.close();
                    stop(
                        &mut saver,
                        checkpoint_now(&outcome.ranges, &segments, &hit_at, hits, &sparse, &schedule),
                        hits,
                    );
                    return;
                }
            }
        } else {
            crate::note(format!("Family {family} at {n} hex digits{part_label} done ({}).", format_duration(secs)));
        }
        job_index += 1;
    }

    // Families 5, 7, 9 and F are paused (a 100% share) or finished: only
    // families 1 and 3 run from here, and a paused job keeps its saved progress.
    let mut base = match resume.take() {
        Some(saved) => saved,
        None => match schedule.next_job() {
            Some((family_index, n, part)) => {
                let job = build_part(family_index, n, part);
                make_checkpoint(
                    threads,
                    &note,
                    job_index,
                    &job,
                    &[(0, job.count, 0)],
                    &vec![SegmentTally::default(); segment_count(job.count)],
                    &[],
                    hits,
                    &schedule,
                    0.0,
                )
            }
            None => no_job_checkpoint(threads, &note, job_index, &schedule),
        },
    };
    if side.threads == 0 {
        dashboard.close();
        if base.family == NO_JOB {
            saver.proof.record("finished", &[("at", local_date_time())]);
            saver.save_final(base);
            println!();
            println!(
                "Families 5, 7, 9 and F have reached the largest numbers palsearch can hold after {} of \
                 searching, with {hits} hits, and families 1 and 3 have a 0% share. {} is kept.",
                format_duration(saver.searched_secs()),
                config.checkpoint.display()
            );
        } else {
            saver.save_final(base);
            println!("Nothing to search: every thread is assigned to families 1 and 3, and their share is 0%.");
        }
        return;
    }
    let idle = if base.family == NO_JOB {
        "finished: every length this version can hold is searched"
    } else {
        "paused: families 1 and 3 have every thread (--sparse-share 100); their progress is kept"
    };
    crate::note(format!("Families 5, 7, 9 and F are {idle}."));
    let mut status_rows = 0usize;
    loop {
        for _ in 0..10 {
            if STOP.load(Ordering::Relaxed) {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        if STOP.load(Ordering::Relaxed) {
            let sparse = side.finish(&mut saver, &config.hit, &mut hits);
            base.hits = hits;
            set_sparse(&mut base, &sparse);
            dashboard.close();
            stop(&mut saver, base, hits);
            return;
        }
        let found = side.pump(&mut saver, &config.hit, &mut hits);
        if found {
            status_rows = 0;
        }
        let sparse = side.states();
        base.hits = hits;
        set_sparse(&mut base, &sparse);
        saver.save(base.clone(), found);
        if let Some(notice) = saver.notice.take() {
            crate::note(notice);
            status_rows = 0;
        }
        if dashboard.on {
            let sparse_rates = sparse_speed.update(&sparse, side.nodes());
            let view = DashboardView {
                job: None,
                cpu_name: &cpu.brand,
                dense_waiting: !sparse_parallel && sparse_threads > 0,
                sparse_waiting: false,
                idle,
                schedule: &schedule,
                dense_threads,
                gpu_threads: 0,
                gpu_levels: Vec::new(),
                total_speed: (sparse_rates.nodes_now, sparse_rates.nodes_average),
                sparse_speed: sparse_rates,
                sparse: &sparse,
                sparse_threads,
                searched_secs: saver.searched_secs(),
                last_save: &saver.last_write_label,
                hits,
            };
            dashboard.draw(&view);
            continue;
        }
        let paint = Paint(vt);
        let stats: Vec<Stat> = vec![
            ("Threads", paint.value(&thread_label)),
            ("Families 1 and 3", paint.value(&sparse_label(&sparse))),
            ("Total search time", paint.value(&format_duration(saver.searched_secs()))),
            ("Last save", save_value(paint, &saver.last_write_label)),
            ("Hits", hits_value(paint, hits)),
        ];
        render_status(vt, None, &stats, &mut status_rows);
    }
}

/// Families 1 and 3, searched on their own threads alongside everything else.
struct SparseSide {
    runner: Option<sparse::Runner>,
    /// Their state when they have no threads.
    idle: Vec<SparseState>,
    threads: usize,
}

impl SparseSide {
    fn start(threads: usize, states: Vec<SparseState>) -> Self {
        Self::start_at(threads, states, false)
    }

    /// Families 1 and 3 beside the GPU, at the lowest priority inside this process.
    fn start_idle(threads: usize, states: Vec<SparseState>) -> Self {
        Self::start_at(threads, states, true)
    }

    fn start_at(threads: usize, states: Vec<SparseState>, idle: bool) -> Self {
        let runner = (threads > 0).then(|| sparse::Runner::start_at(threads, states.clone(), idle));
        Self {
            runner,
            idle: states,
            threads,
        }
    }

    /// Tree nodes tested this run.
    fn nodes(&self) -> u64 {
        self.runner.as_ref().map_or(0, |runner| runner.nodes())
    }

    fn states(&self) -> Vec<SparseState> {
        match &self.runner {
            Some(runner) => runner.snapshot(),
            None => self.idle.clone(),
        }
    }

    /// Log finished blocks and hits. Returns whether there was a hit.
    fn pump(&self, saver: &mut Saver, hit_path: &Path, hits: &mut u64) -> bool {
        match &self.runner {
            Some(runner) => log_sparse_events(runner.drain(), saver, hit_path, hits),
            None => false,
        }
    }

    /// Stop the threads, log what they finished, and return the final state.
    fn finish(&mut self, saver: &mut Saver, hit_path: &Path, hits: &mut u64) -> Vec<SparseState> {
        if let Some(runner) = self.runner.take() {
            let (states, events) = runner.stop();
            log_sparse_events(events, saver, hit_path, hits);
            self.idle = states;
        }
        self.idle.clone()
    }
}

fn log_sparse_events(events: Vec<sparse::Event>, saver: &mut Saver, hit_path: &Path, hits: &mut u64) -> bool {
    let mut found = false;
    for event in events {
        let searched = saver.searched_secs();
        match event {
            sparse::Event::Block { family, to, tally } => {
                note(format!(
                    "Family {} cleared through {} hex digits ({} lengths in {}).",
                    FAMILIES[family].name,
                    grouped(to as u64),
                    grouped(tally.lengths),
                    format_duration(tally.secs)
                ));
                saver.proof.record(
                    "lblock",
                    &[
                        ("fam", FAMILIES[family].name.to_string()),
                        ("from", tally.from.to_string()),
                        ("to", to.to_string()),
                        ("lengths", tally.lengths.to_string()),
                        ("nodes", tally.nodes.to_string()),
                        ("leaves", tally.leaves.to_string()),
                        ("sel", format!("{:016x}", tally.digest)),
                        ("secs", format!("{:.3}", tally.secs)),
                        ("total_secs", (searched.round() as u64).to_string()),
                        ("total_hits", hits.to_string()),
                    ],
                );
            }
            sparse::Event::Hit { family, n, index, hex, decimal } => {
                *hits += 1;
                found = true;
                let hit = Hit { index, hex, decimal };
                let mut fields = vec![
                    ("fam", FAMILIES[family].name.to_string()),
                    ("n", n.to_string()),
                    ("index", index.to_string()),
                ];
                fields.extend(record_hit(hit_path, &hit, *hits, searched));
                fields.push(("number", hits.to_string()));
                fields.push(("total_secs", (searched.round() as u64).to_string()));
                saver.proof.record("hit", &fields);
            }
        }
    }
    found
}

/// Families 1 and 3's cleared lengths, for the status line.
fn sparse_label(states: &[SparseState]) -> String {
    let cleared: Vec<String> = states.iter().map(|state| count(state.cleared as f64)).collect();
    if cleared.windows(2).all(|pair| pair[0] == pair[1]) {
        format!("both cleared through {}", cleared.first().map_or("0", String::as_str))
    } else {
        format!("cleared through {}", cleared.join(" and "))
    }
}

/// Put families 1 and 3's state into a checkpoint: their cleared lengths go
/// in its family progress.
fn set_sparse(checkpoint: &mut Checkpoint, states: &[SparseState]) {
    for (lane, &family) in SPARSE_FAMILIES.iter().enumerate() {
        checkpoint.schedule.families[family].next = states[lane].cleared + 1;
        checkpoint.schedule.families[family].recent.clear();
    }
    checkpoint.sparse = states.to_vec();
}

/// A checkpoint for when families 5, 7, 9 and F are all finished.
fn no_job_checkpoint(threads: usize, note: &str, job_index: usize, schedule: &Schedule) -> Checkpoint {
    Checkpoint {
        threads,
        thread_note: note.to_string(),
        job_index,
        n: 0,
        family: NO_JOB.to_string(),
        part: 0,
        count: 0,
        filter_desc: String::new(),
        searched_secs: 0,
        hits: 0,
        ranges: Vec::new(),
        segments: Vec::new(),
        hit_at: Vec::new(),
        proof_head: String::new(),
        proof_lines: 0,
        fingerprint: String::new(),
        schedule: schedule.clone(),
        job_secs: 0.0,
        sparse: vec![SparseState::fresh(); SPARSE_FAMILIES.len()],
        bench: search::BenchChoice::default(),
    }
}

/// `part` and `parts` fields for a job's proof lines, when its length is split.
fn part_fields(job: &Job) -> Vec<(&'static str, String)> {
    if job.parts > 1 {
        vec![("part", job.part.to_string()), ("parts", job.parts.to_string())]
    } else {
        Vec::new()
    }
}

/// Queue a job's proof lines: one per segment, then the job's totals.
fn record_job(
    saver: &mut Saver,
    job_index: usize,
    job: &Job,
    segments: &[SegmentTally],
    job_hits: usize,
    hits: u64,
    job_secs: f64,
) {
    let total = segments.len();
    let mut proven = 0usize;
    let mut whole = SegmentTally::default();
    for (i, segment) in segments.iter().enumerate() {
        let (start, end) = segment_bounds(job.count, i);
        let complete = segment.covered == end - start;
        proven += usize::from(complete);
        whole.merge(segment);
        let mut fields = job_fields(job_index, job);
        fields.extend([
            ("seg", format!("{i}/{total}")),
            ("start", start.to_string()),
            ("end", end.to_string()),
            ("covered", segment.covered.to_string()),
            ("fp", FINGERPRINT.to_string()),
            ("ends", segment.ends.to_string()),
            ("sel", format!("{:016x}", segment.digest)),
            ("status", if complete { "proven" } else { "partial" }.to_string()),
        ]);
        saver.proof.record("seg", &fields);
    }
    let total_secs = saver.searched_secs().round() as u64;
    let mut fields = job_fields(job_index, job);
    fields.extend([
        ("count", job.count.to_string()),
        ("fp", FINGERPRINT.to_string()),
        ("ends", whole.ends.to_string()),
        ("sel", format!("{:016x}", whole.digest)),
        ("hits", job_hits.to_string()),
        ("proven", format!("{proven}/{total}")),
        ("secs", format!("{job_secs:.4}")),
        ("total_secs", total_secs.to_string()),
        ("total_hits", hits.to_string()),
    ]);
    saver.proof.record("job", &fields);
}

/// The fields that name a job on its proof lines: index, family, length, and
/// the part when the length is split.
fn job_fields(job_index: usize, job: &Job) -> Vec<(&'static str, String)> {
    let mut fields = vec![
        ("job", job_index.to_string()),
        ("fam", FAMILIES[job.family_index].name.to_string()),
        ("n", job.n.to_string()),
    ];
    fields.extend(part_fields(job));
    fields
}

fn stop(saver: &mut Saver, checkpoint: Checkpoint, hits: u64) {
    let total_secs = saver.searched_secs().round() as u64;
    saver.proof.record(
        "stop",
        &[
            ("at", local_date_time()),
            ("job", checkpoint.job_index.to_string()),
            ("total_secs", total_secs.to_string()),
            ("total_hits", hits.to_string()),
        ],
    );
    saver.save_final(checkpoint);
    report_stop(saver, hits);
}

fn exe_sha256() -> String {
    env::current_exe()
        .and_then(fs::read)
        .map(|bytes| sha256::hex_digest(&bytes))
        .unwrap_or_else(|_| "unknown".to_string())
}

fn file_label(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

/// `None` means the user chose not to continue. `Some(None)` starts a new search.
///
/// Every copy of the save is checked: the checkpoint, a `.tmp` left by a crash
/// mid-save, the previous save and the hourly copy. The usable one with the most
/// progress is offered.
fn saved_search(path: &Path, proof: &ProofLog) -> Option<(Option<Checkpoint>, bool)> {
    let checks = survey_saves(path);
    if checks.is_empty() {
        return Some((None, true));
    }
    let candidates: Vec<PathBuf> = checks.iter().map(|(candidate, _)| candidate.clone()).collect();
    let mut main_damaged = false;
    for (candidate, result) in &checks {
        let name = file_label(candidate);
        match result {
            Ok(checkpoint) => {
                let (done, total) = progress_in(&checkpoint.ranges);
                println!(
                    "Save {name}: usable (checksum OK), hex length {} family {}, {done} of {total} done.",
                    checkpoint.n, checkpoint.family
                );
            }
            Err(err) => {
                println!("Save {name}: can't use it: {err}.");
                main_damaged |= candidate == path;
            }
        }
    }

    match best_save(checks) {
        Some((chosen, checkpoint)) => {
            if chosen != path {
                println!("Using {}, the usable save with the most progress.", file_label(&chosen));
            }
            let rebench = if checkpoint.bench.saved {
                !ask_keep_bench(&checkpoint)
            } else {
                println!("This save has no bench yet; running the startup sweeps.");
                true
            };
            if main_damaged {
                set_aside(path, "damaged");
            }
            return Some((Some(checkpoint), rebench));
        }
        None => {
            if let Some(checkpoint) = from_proof_log(proof) {
                println!(
                    "No save is usable, but the proof log shows the search had finished every job before \
                     hex length {} family {} ({} searched, {} hits).",
                    checkpoint.n,
                    checkpoint.family,
                    format_duration(checkpoint.searched_secs as f64),
                    checkpoint.hits
                );
                if ask("Resume from the start of that job? The unusable saves will be kept under new names. [Y/n]") {
                    for candidate in &candidates {
                        set_aside(candidate, "damaged");
                    }
                    let rebench = !checkpoint.bench.saved || !ask_keep_bench(&checkpoint);
                    return Some((Some(checkpoint), rebench));
                }
            }
            if !ask("Start a new search? The old saves will be kept under new names. [Y/n]") {
                return None;
            }
        }
    }
    for candidate in &candidates {
        keep_old_save(candidate);
    }
    Some((None, true))
}

/// Every copy of the save that exists, loaded and validated.
fn survey_saves(path: &Path) -> Vec<(PathBuf, io::Result<Checkpoint>)> {
    [path.to_path_buf(), temp_path(path), prev_path(path), hourly_path(path)]
        .into_iter()
        .filter(|candidate| candidate.exists())
        .map(|candidate| {
            let result = load_checkpoint(&candidate)
                .and_then(|checkpoint| validate_checkpoint(&checkpoint).map(|()| checkpoint));
            (candidate, result)
        })
        .collect()
}

/// The usable save with the most progress, preferring the main checkpoint on a tie.
fn best_save(checks: Vec<(PathBuf, io::Result<Checkpoint>)>) -> Option<(PathBuf, Checkpoint)> {
    checks
        .into_iter()
        .filter_map(|(path, result)| result.ok().map(|checkpoint| (path, checkpoint)))
        .rev()
        .max_by_key(|(_, checkpoint)| {
            (checkpoint.job_index, progress_in(&checkpoint.ranges).0, checkpoint.searched_secs)
        })
}

/// A save at the start of the next job, rebuilt from the proof log: every
/// family resumes after the longest length the log shows it finished, and its
/// job timings come from the log's job lines.
fn from_proof_log(proof: &ProofLog) -> Option<Checkpoint> {
    let entries = proof.entries();
    let since = entries
        .iter()
        .rposition(|entry| entry.kind == "new_search")
        .map_or(0, |at| at + 1);
    let mut schedule = Schedule::new();
    let mut last = None;
    let mut job_index = 0usize;
    for entry in &entries[since..] {
        if !matches!(entry.kind.as_str(), "job" | "skip" | "lblock") {
            continue;
        }
        let Some(family) = entry.get("fam").and_then(search::family_index) else {
            continue;
        };
        // A block line covers lengths up to its `to`; job and skip lines one length.
        let length = if entry.kind == "lblock" { entry.get_u64("to") } else { entry.get_u64("n") };
        let Some(n) = length else {
            continue;
        };
        let n = n as usize;
        if let Some(job) = entry.get_u64("job") {
            job_index = job_index.max(job as usize + 1);
        }
        last = Some(entry);
        let progress = &mut schedule.families[family];
        if entry.kind == "lblock" {
            progress.next = progress.next.max(n + 1);
            continue;
        }
        // A split length is cleared by its last part's line. A skip line
        // with `to` rules out parts `part..to`.
        let part = entry.get("part").and_then(|text| text.parse::<u128>().ok()).unwrap_or(0);
        let to = entry.get("to").and_then(|text| text.parse::<u128>().ok()).unwrap_or(part + 1);
        let parts = if FAMILIES[family].sparse || n > Schedule::max_len(family) { 1 } else { search::job_parts(family, n) };
        let after = if to >= parts { (n + 1, 0) } else { (n, to) };
        if after > (progress.next, progress.part) {
            (progress.next, progress.part) = after;
        }
        if parts > 1 {
            continue;
        }
        if let Some(secs) = entry.get("secs").and_then(|text| text.parse::<f64>().ok()) {
            progress.recent.retain(|&(len, _)| len != n);
            progress.recent.push((n, secs));
            progress.recent.sort_by_key(|&(len, _)| len);
            if progress.recent.len() > 2 {
                progress.recent.remove(0);
            }
        }
    }
    let last = last?;
    let sparse: Vec<SparseState> = SPARSE_FAMILIES
        .iter()
        .map(|&family| {
            let cleared = schedule.cleared(family);
            SparseState {
                cleared,
                block: sparse::BlockTally::starting(cleared + 1),
                reported: Vec::new(),
            }
        })
        .collect();
    let Some((family, n, part)) = schedule.next_job() else {
        let mut checkpoint = no_job_checkpoint(0, "rebuilt from the proof log", job_index, &schedule);
        checkpoint.searched_secs = last.get_u64("total_secs").unwrap_or(0);
        checkpoint.hits = last.get_u64("total_hits").unwrap_or(0);
        checkpoint.proof_head = proof.head().to_string();
        checkpoint.proof_lines = proof.lines();
        checkpoint.sparse = sparse;
        return Some(checkpoint);
    };
    let job = build_part(family, n, part);
    Some(Checkpoint {
        threads: 0,
        thread_note: "rebuilt from the proof log".to_string(),
        job_index,
        n,
        family: FAMILIES[family].name.to_string(),
        part,
        count: job.count,
        filter_desc: job.filter_desc.clone(),
        searched_secs: last.get_u64("total_secs").unwrap_or(0),
        hits: last.get_u64("total_hits").unwrap_or(0),
        ranges: vec![(0, job.count, 0)],
        segments: vec![SegmentTally::default(); segment_count(job.count)],
        hit_at: Vec::new(),
        proof_head: proof.head().to_string(),
        proof_lines: proof.lines(),
        fingerprint: String::new(),
        schedule,
        job_secs: 0.0,
        sparse,
        bench: search::BenchChoice::default(),
    })
}

/// Say if the save and the proof log disagree about how far the log had got.
fn check_proof_link(checkpoint: &Checkpoint, proof: &ProofLog) {
    let want = checkpoint.proof_lines;
    let have = proof.lines();
    if want == have && proof.head() == checkpoint.proof_head {
        return;
    }
    let matches_at = |line: u64| {
        line > 0
            && proof
                .entries()
                .get(line as usize - 1)
                .is_some_and(|entry| entry.hash == checkpoint.proof_head)
    };
    if want < have && matches_at(want) {
        println!(
            "The proof log has {} lines from after this save was written; work redone since then is logged again.",
            have - want
        );
    } else {
        println!(
            "Warning: this save expects the proof log to have {want} lines ending in hash {}, but {} has {have} \
             lines and doesn't match. Work recorded only in the missing part has no proof.",
            checkpoint.proof_head.get(..12).unwrap_or("?"),
            proof.path().display()
        );
    }
}

/// Rename a save with `-<label>-<stamp>` so that nothing is ever deleted.
fn set_aside(path: &Path, label: &str) {
    if !path.exists() {
        return;
    }
    let kept = tagged_path(path, &format!("-{label}-{}", local_stamp()));
    match fs::rename(path, &kept) {
        Ok(()) => println!("Kept {} as {}.", file_label(path), file_label(&kept)),
        Err(err) => {
            eprintln!(
                "Could not rename {} ({err}). Leaving it in place and stopping.",
                path.display()
            );
            std::process::exit(1);
        }
    }
}

fn keep_old_save(path: &Path) {
    if !path.exists() {
        return;
    }
    let kept = tagged_path(path, &format!("-{}", local_stamp()));
    match fs::rename(path, &kept) {
        Ok(()) => println!("Kept the old save as {}.", kept.display()),
        Err(err) => {
            eprintln!(
                "Could not rename {} ({err}). Leaving it in place and stopping.",
                path.display()
            );
            std::process::exit(1);
        }
    }
}

fn mark_new_search(path: &Path) {
    let has_entries = fs::metadata(path).is_ok_and(|meta| meta.len() > 0);
    if has_entries {
        append(path, &format!("--- New search started {} ---\n\n", local_date_time()));
    }
}

fn append(path: &Path, text: &str) {
    let written = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(text.as_bytes()));
    if let Err(err) = written {
        eprintln!("Could not write {}: {err}", path.display());
    }
}

const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(30);
const HOURLY_INTERVAL: Duration = Duration::from_secs(3600);
const FINAL_SAVE_ATTEMPTS: u32 = 5;

/// Writes the checkpoint, its backups and the proof log, and keeps retrying
/// when a write fails.
struct Saver {
    path: PathBuf,
    prior_secs: u64,
    session_started: Instant,
    last_write: Option<Instant>,
    last_write_label: String,
    last_hourly: Option<Instant>,
    failures: u32,
    failing_since: String,
    /// A message for the console about saving starting or stopping to fail.
    notice: Option<String>,
    proof: ProofLog,
}

impl Saver {
    fn new(path: PathBuf, prior_secs: u64, proof: ProofLog) -> Self {
        Self {
            path,
            prior_secs,
            session_started: Instant::now(),
            last_write: None,
            last_write_label: "--".to_string(),
            last_hourly: None,
            failures: 0,
            failing_since: String::new(),
            notice: None,
            proof,
        }
    }

    fn searched_secs(&self) -> f64 {
        self.prior_secs as f64 + self.session_started.elapsed().as_secs_f64()
    }

    /// Save at most every 30 seconds unless `force`; after a failure, try again
    /// on every call. Returns whether the checkpoint is now on disk.
    fn save(&mut self, mut checkpoint: Checkpoint, force: bool) -> bool {
        let recent = self
            .last_write
            .is_some_and(|at| at.elapsed() < CHECKPOINT_INTERVAL);
        if recent && !force && self.failures == 0 {
            return true;
        }
        checkpoint.searched_secs = self.searched_secs().round() as u64;
        match self.write(&mut checkpoint) {
            Ok(()) => {
                if self.failures > 0 {
                    self.notice = Some(format!(
                        "Saving works again after {} failed attempts since {}.",
                        self.failures, self.failing_since
                    ));
                }
                self.failures = 0;
                self.last_write = Some(Instant::now());
                self.last_write_label = local_hms();
                true
            }
            Err(err) => {
                if self.failures == 0 {
                    self.failing_since = local_hms();
                    self.notice = Some(format!(
                        "Warning: could not save {} ({err}). The last good save is untouched. \
                         Retrying every second while the search continues.",
                        self.path.display()
                    ));
                }
                self.failures += 1;
                self.last_write_label = format!("FAILED x{} since {}", self.failures, self.failing_since);
                false
            }
        }
    }

    /// The proof log first, so a save never claims proof lines that aren't on disk.
    fn write(&mut self, checkpoint: &mut Checkpoint) -> io::Result<()> {
        self.proof.flush()?;
        checkpoint.proof_head = self.proof.head().to_string();
        checkpoint.proof_lines = self.proof.lines();
        save_checkpoint(&self.path, checkpoint)?;
        let hourly_due = self.last_hourly.map_or(true, |at| at.elapsed() >= HOURLY_INTERVAL);
        if hourly_due {
            let text = checkpoint_text(checkpoint);
            if write_durable(&hourly_path(&self.path), text.as_bytes(), None).is_ok() {
                self.last_hourly = Some(Instant::now());
            }
        }
        Ok(())
    }

    /// The last save before exiting: retried a few times, and if every try fails
    /// the progress goes to a rescue file and the console instead.
    fn save_final(&mut self, checkpoint: Checkpoint) {
        for attempt in 1..=FINAL_SAVE_ATTEMPTS {
            if self.save(checkpoint.clone(), true) {
                return;
            }
            if let Some(notice) = self.notice.take() {
                eprintln!("{notice}");
            }
            if attempt < FINAL_SAVE_ATTEMPTS {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        let stamp = local_stamp();
        let mut checkpoint = checkpoint;
        checkpoint.searched_secs = self.searched_secs().round() as u64;
        checkpoint.proof_head = self.proof.head().to_string();
        checkpoint.proof_lines = self.proof.lines();
        let text = checkpoint_text(&checkpoint);
        let rescue = tagged_path(&self.path, &format!("-rescue-{stamp}"));
        eprintln!("Could not save after {FINAL_SAVE_ATTEMPTS} tries.");
        match fs::write(&rescue, &text) {
            Ok(()) => eprintln!(
                "The progress is in {} instead. Rename it to {} to resume from it.",
                rescue.display(),
                file_label(&self.path)
            ),
            Err(err) => eprintln!("Could not write {} either ({err}).", rescue.display()),
        }
        if self.proof.has_pending() {
            let rescue_log = tagged_path(self.proof.path(), &format!("-rescue-{stamp}"));
            match fs::write(&rescue_log, self.proof.pending_text()) {
                Ok(()) => eprintln!("Proof-log lines that weren't written are in {}.", rescue_log.display()),
                Err(err) => eprintln!("Could not write {} either ({err}).", rescue_log.display()),
            }
        }
        eprintln!("The checkpoint text is:\n{text}");
    }
}

fn report_stop(saver: &Saver, hits: u64) {
    println!();
    println!(
        "Stopped after {} of searching in total, with {hits} hits. Progress is in {}.",
        format_duration(saver.searched_secs()),
        saver.path.display()
    );
}

/// Print and append a hit to the hit file. Returns its decimal form.
/// Hex digits above which a hit's digits go to a file of their own instead
/// of the hit file, the console and the proof log.
const HIT_INLINE_MAX: usize = 100_000;

/// Print and append a hit to the hit file. Returns the proof-log fields that
/// identify the number: its hex and decimal, or for a very long hit the file
/// holding them and their SHA-256s.
fn record_hit(path: &Path, hit: &Hit, number: u64, searched_secs: f64) -> Vec<(&'static str, String)> {
    let decimal = &hit.decimal;
    let hex = &hit.hex;
    if hex.len() > HIT_INLINE_MAX {
        let name = format!("hit-{number}.txt");
        let file = path.parent().map_or_else(|| PathBuf::from(&name), |dir| dir.join(&name));
        let text = format!("hex {hex}\ndecimal {decimal}\n");
        if let Err(err) = write_durable(&file, text.as_bytes(), None) {
            note(format!("Could not write {} ({err}); the hit's digits are only in the proof log.", file.display()));
            return vec![("hex", hex.clone()), ("decimal", decimal.clone())];
        }
        let entry = format!(
            "Hit {number}: {} hex digits, {} decimal digits\n  search time: {}\n  digits:      {name}\n",
            hex.len(),
            decimal.len(),
            format_duration(searched_secs)
        );
        note_hit(entry.clone());
        append(path, &format!("{entry}\n"));
        return vec![
            ("file", name),
            ("hex_sha256", sha256::hex_digest(hex.as_bytes())),
            ("decimal_sha256", sha256::hex_digest(decimal.as_bytes())),
        ];
    }
    let binary = hit.binary();
    let entry = format!(
        "Hit {number}: {decimal}\n  search time: {}\n  decimal:     {decimal}\n  binary:      {binary}\n  hexadecimal: {hex}\n",
        format_duration(searched_secs)
    );
    note_hit(entry.clone());
    append(path, &format!("{entry}\n"));
    vec![("hex", hex.clone()), ("decimal", decimal.clone())]
}

/// Seconds of work-share samples the time-left estimate is taken over: long
/// enough to smooth over uneven subtrees, short enough to follow the GPU
/// joining or the PC getting busy.
const ETA_WINDOW_SECS: f64 = 120.0;
/// The estimate waits for this much of a window before showing.
const ETA_MIN_SECS: f64 = 3.0;

/// One job's speed history for the live stats.
struct JobClock {
    previous_nodes: u64,
    previous_mark: Instant,
    /// `(seconds into this run, share of the job's work done)`, oldest first.
    samples: VecDeque<(f64, f64)>,
}

impl JobClock {
    fn new() -> Self {
        Self { previous_nodes: 0, previous_mark: Instant::now(), samples: VecDeque::new() }
    }

    /// Seconds left from the share of the work done over the last
    /// `ETA_WINDOW_SECS`, or `None` until there is enough to go on.
    fn time_left(&mut self, secs: f64, work: f64) -> Option<f64> {
        self.samples.push_back((secs, work));
        while self.samples.len() > 2 && secs - self.samples[1].0 >= ETA_WINDOW_SECS {
            self.samples.pop_front();
        }
        let &(first_secs, first_work) = self.samples.front()?;
        let span = secs - first_secs;
        let rate = (work - first_work) / span.max(1e-9);
        (span >= ETA_MIN_SECS && rate > 0.0).then(|| (1.0 - work).max(0.0) / rate)
    }
}

/// The current job's progress and stats, for the dashboard or the status line.
fn job_view(
    paint: Paint,
    job: &Job,
    job_index: usize,
    tick: &Tick,
    clock: &mut JobClock,
    after_secs: Option<f64>,
) -> JobView {
    let (done, total) = progress_in(&tick.ranges);
    let covered = if total == 0 { 1.0 } else { done as f64 / total as f64 };
    let job_secs = tick.elapsed.as_secs_f64().max(1e-9);
    let average = tick.nodes as f64 / job_secs;
    let dt = clock.previous_mark.elapsed().as_secs_f64().max(1e-9);
    let instant = tick.nodes.saturating_sub(clock.previous_nodes) as f64 / dt;
    clock.previous_nodes = tick.nodes;
    clock.previous_mark = Instant::now();

    // The bar shows the work done when it is known, as candidates covered
    // run far ahead of it wherever pruning clears ranges near the top.
    let percent = tick.work.unwrap_or(covered) * 100.0;
    let part_left = match tick.work {
        Some(work) => clock.time_left(job_secs, work),
        None if covered >= 1.0 => Some(0.0),
        None => None,
    };
    let part_text = part_left.map_or("estimating".to_string(), format_duration);
    // A length split into parts also shows the rest of the length: this part's
    // time left, then the parts after it.
    let eta_len = if job.parts > 1 {
        let length = match (part_left, after_secs) {
            (Some(left), Some(after)) => format_duration(left + after),
            _ => "estimating".to_string(),
        };
        format!("{part_text} part / {length} length est.")
    } else {
        part_text
    };
    let family = FAMILIES[job.family_index].name;
    let part = if job.parts > 1 { format!(", part {} of {}", job.part + 1, job.parts) } else { String::new() };
    JobView {
        title: format!("Hex length {}, family {family}{part}", job.n),
        percent,
        speed: paint.value(&speed_text(instant, average)),
        rates: (instant, average),
        nodes: paint.value(&nodes_text(tick.nodes as f64)),
        time_left: paint.value(&eta_len),
        covered: paint.value(&format!("{} of {} candidates", count(done as f64), count(total as f64))),
        number: paint.value(&grouped((job_index + 1) as u64)),
    }
}

/// Tree nodes a second, now and on average: the one speed both kinds of family share.
fn speed_text(now: f64, average: f64) -> String {
    format!("{} nodes/s now, {} average", nodes_text(now), nodes_text(average))
}

/// A node count or rate, always in scientific notation so that both sections
/// read alike whatever their size.
fn nodes_text(value: f64) -> String {
    if value > 0.0 {
        format!("{value:.3e}")
    } else {
        "0".to_string()
    }
}

/// The status line for a console with no dashboard.
#[allow(clippy::too_many_arguments)]
fn draw_status(
    vt: bool,
    threads: &str,
    job: &Job,
    job_index: usize,
    tick: &Tick,
    searched_secs: f64,
    last_save: &str,
    hits: u64,
    sparse: &str,
    clock: &mut JobClock,
    after_secs: Option<f64>,
    status_rows: &mut usize,
) {
    let paint = Paint(vt);
    let view = job_view(paint, job, job_index, tick, clock, after_secs);
    let stats: Vec<Stat> = vec![
        ("Covered", view.covered),
        ("Speed", view.speed),
        ("Time left", view.time_left),
        ("Nodes tested", view.nodes),
        ("Job number", view.number),
        ("Total search time", paint.value(&format_duration(searched_secs))),
        ("Threads", paint.value(threads)),
        ("Families 1 and 3", paint.value(sparse)),
        ("Last save", save_value(paint, last_save)),
        ("Hits", hits_value(paint, hits)),
    ];
    render_status(vt, Some((&view.title, view.percent)), &stats, status_rows);
}

/// One line of the live stats: a heading and its value, already coloured.
type Stat = (&'static str, String);

/// A count for the live stats: grouped digits below ten million, then
/// scientific notation, as the counts run to 30 digits and more.
fn count(value: f64) -> String {
    if value < 1e7 {
        let digits = format!("{}", value.max(0.0).round() as u64);
        let mut out = String::new();
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i) % 3 == 0 {
                out.push(',');
            }
            out.push(c);
        }
        out
    } else {
        format!("{value:.3e}")
    }
}

/// The last save's time; red while saves are failing.
fn save_value(paint: Paint, last_save: &str) -> String {
    if last_save.starts_with("FAILED") {
        paint.wrap("1;31", last_save)
    } else {
        paint.value(last_save)
    }
}

/// The hit count; gold, like the hits among the events, once there is one.
fn hits_value(paint: Paint, hits: u64) -> String {
    if hits > 0 {
        paint.wrap(HIT_COLOUR, &count(hits as f64))
    } else {
        paint.value("0")
    }
}

/// Colours for the status rows, as ANSI escapes, or plain text when the
/// console can't show them.
#[derive(Clone, Copy)]
struct Paint(bool);

impl Paint {
    fn wrap(self, code: &str, text: &str) -> String {
        if self.0 {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    /// A heading, such as `Hits`.
    fn head(self, text: &str) -> String {
        self.wrap("36", text)
    }

    fn value(self, text: &str) -> String {
        self.wrap("97", text)
    }
}

/// `label [#####-----] 42.17%`, `width` characters wide. The share is of the
/// current job's candidates, counting those pruned away as done, so it moves
/// quickly through regions the tree rules out and slowly where it doesn't.
fn progress_bar(paint: Paint, label: &str, percent: f64, width: usize) -> String {
    let percent = percent.clamp(0.0, 100.0);
    let figure = format!("{percent:6.2}%");
    let inner = width.saturating_sub(label.chars().count() + 4 + figure.len()).max(10);
    let filled = ((percent / 100.0 * inner as f64).floor() as usize).min(inner);
    // Block characters where colours work; a plain console may not show them.
    let (full, empty) = if paint.0 { ('█', '░') } else { ('#', '-') };
    format!(
        "{} [{}{}] {}",
        paint.head(label),
        paint.wrap("32", &full.to_string().repeat(filled)),
        paint.wrap("90", &empty.to_string().repeat(inner - filled)),
        paint.wrap("1;33", &figure)
    )
}

/// Characters a status field takes on screen: colour escapes take none.
fn visible_len(text: &str) -> usize {
    let mut len = 0;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            len += 1;
        }
    }
    len
}

/// One line of the dashboard's list of recent events.
struct Notice {
    text: String,
    /// Part of a hit's report, shown in gold.
    hit: bool,
}

/// Messages for the dashboard's list of recent events: `Some` while the
/// dashboard is on screen, otherwise messages are printed as they come.
static EVENTS: std::sync::Mutex<Option<VecDeque<Notice>>> = std::sync::Mutex::new(None);
/// Events the dashboard keeps; it shows as many of the newest as fit.
const EVENTS_KEPT: usize = 200;
/// Bold gold, for hits.
const HIT_COLOUR: &str = "1;38;5;220";
const WAIT_COLOUR: &str = "1;38;5;208";

fn strip_ansi(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for next in chars.by_ref() {
                if next == 'm' {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn events() -> std::sync::MutexGuard<'static, Option<VecDeque<Notice>>> {
    EVENTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Tell the user something while the search runs: on the dashboard's list of
/// recent events, or printed when there is no dashboard.
pub fn note(message: impl Into<String>) {
    add_notice(message.into(), false);
}

/// `note` for a hit's report, which the dashboard shows in gold.
fn note_hit(message: impl Into<String>) {
    add_notice(message.into(), true);
}

fn add_notice(message: String, hit: bool) {
    let mut events = events();
    match events.as_mut() {
        Some(list) => {
            let time = local_hms();
            for line in message.lines().filter(|line| !line.trim().is_empty()) {
                list.push_back(Notice { text: format!("{time}  {line}"), hit });
            }
            while list.len() > EVENTS_KEPT {
                list.pop_front();
            }
        }
        None => {
            drop(events);
            // Off the end of a status line, if one is showing.
            println!("\n{message}");
        }
    }
}

/// The live stats as a fixed screen, redrawn in place, on the console's
/// alternate screen buffer. The startup text stays on the normal screen,
/// which comes back when the search stops.
struct Dashboard {
    on: bool,
}

impl Dashboard {
    /// The dashboard when the console can position the cursor, otherwise the
    /// status line and printed messages.
    fn open(vt: bool) -> Dashboard {
        if !vt || console_size().is_none() {
            return Dashboard { on: false };
        }
        *events() = Some(VecDeque::new());
        print!("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        let _ = io::stdout().flush();
        Dashboard { on: true }
    }

    /// Back to the normal screen. The events the dashboard listed are
    /// printed there, so they stay in the scrollback.
    fn close(&mut self) {
        if !std::mem::replace(&mut self.on, false) {
            return;
        }
        print!("\x1b[?25h\x1b[?1049l");
        let _ = io::stdout().flush();
        if let Some(list) = events().take() {
            if !list.is_empty() {
                println!("Events during the search:");
                for notice in list {
                    println!("  {}", notice.text);
                }
            }
        }
    }

    /// Redraw the whole screen from its top-left corner.
    fn draw(&self, view: &DashboardView) {
        let Some((width, height)) = console_size() else {
            return;
        };
        let lines = dashboard_lines(view, width.saturating_sub(1).max(20), height.max(4));
        let mut frame = String::from("\x1b[H");
        for (i, line) in lines.iter().enumerate() {
            if i > 0 {
                frame.push_str("\r\n");
            }
            frame.push_str(line);
            frame.push_str("\x1b[K");
        }
        frame.push_str("\x1b[J");
        let mut out = io::stdout().lock();
        let _ = write!(out, "{frame}");
        let _ = out.flush();
    }
}

impl Drop for Dashboard {
    fn drop(&mut self) {
        self.close();
    }
}

/// Families 5, 7, 9 and F's current job, as the dashboard shows it. The
/// values are coloured, ready to show.
struct JobView {
    title: String,
    percent: f64,
    speed: String,
    /// Tree nodes a second, now and on average this job, as `speed` shows them.
    rates: (f64, f64),
    nodes: String,
    /// Time left in this job's part; for a length split into parts, also the
    /// time left in the whole length, as `{part} part / {length} length est.`.
    time_left: String,
    covered: String,
    number: String,
}

/// Everything one dashboard frame shows.
struct DashboardView<'a> {
    /// `None` once families 5, 7, 9 and F are finished or paused; `idle` says which.
    job: Option<JobView>,
    idle: &'a str,
    schedule: &'a Schedule,
    dense_threads: usize,
    /// Threads feeding the GPUs that are running, on top of `dense_threads`.
    gpu_threads: usize,
    /// Levels each running GPU searches below each subtree.
    gpu_levels: Vec<usize>,
    sparse: &'a [SparseState],
    sparse_threads: usize,
    sparse_speed: SparseRates,
    /// Tree nodes a second across the whole search, CPU and GPUs, now and on
    /// average: the two sections' speeds added up, as they show them.
    total_speed: (f64, f64),
    searched_secs: f64,
    last_save: &'a str,
    hits: u64,
    /// The CPU's make and model, as it names itself.
    cpu_name: &'a str,
    /// Grey this section and show "waiting turn": the other side has the machine.
    dense_waiting: bool,
    sparse_waiting: bool,
}

/// How fast families 1 and 3 go, both families together: lengths cleared and
/// tree nodes tested a second, now and on average this run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct SparseRates {
    lengths_now: f64,
    lengths_average: f64,
    nodes_now: f64,
    nodes_average: f64,
}

/// The history `SparseRates` are worked out from.
struct SparseSpeed {
    started: Instant,
    start: (usize, u64),
    last: (usize, u64),
    last_at: Instant,
    rates: SparseRates,
}

impl SparseSpeed {
    fn new(states: &[SparseState], nodes: u64) -> Self {
        let lengths = states.iter().map(|state| state.cleared).sum();
        let now = Instant::now();
        Self { started: now, start: (lengths, nodes), last: (lengths, nodes), last_at: now, rates: SparseRates::default() }
    }

    fn update(&mut self, states: &[SparseState], nodes: u64) -> SparseRates {
        let lengths: usize = states.iter().map(|state| state.cleared).sum();
        let since = self.last_at.elapsed().as_secs_f64();
        if since >= 1.0 {
            self.rates.lengths_now = lengths.saturating_sub(self.last.0) as f64 / since;
            self.rates.nodes_now = nodes.saturating_sub(self.last.1) as f64 / since;
            self.last = (lengths, nodes);
            self.last_at = Instant::now();
        }
        let secs = self.started.elapsed().as_secs_f64().max(1e-9);
        self.rates.lengths_average = lengths.saturating_sub(self.start.0) as f64 / secs;
        self.rates.nodes_average = nodes.saturating_sub(self.start.1) as f64 / secs;
        self.rates
    }
}

/// A whole number with its digits grouped: `49,230,999`.
fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// The dashboard's rows, each at most `width` characters, at most `height` of them.
fn dashboard_lines(view: &DashboardView, width: usize, height: usize) -> Vec<String> {
    let paint = Paint(true);
    let section = |text: &str| paint.wrap("1;36", text);
    let mut lines = Vec::new();
    let (now, average) = view.total_speed;
    lines.push(format!(
        "{}    {} {}    {} {}    {} {}    {} {}",
        paint.wrap("1;91", "palsearch"),
        paint.head("Total search time"),
        paint.value(&format_duration(view.searched_secs)),
        paint.head("Hits"),
        hits_value(paint, view.hits),
        paint.head("Last save"),
        save_value(paint, view.last_save),
        paint.head("Speed"),
        paint.value(&format!("{}/s now, {}/s avg", nodes_text(now), nodes_text(average)))
    ));
    let gpu = search::gpu_status().unwrap_or_else(|| "not used".to_string());
    lines.push(format!(
        "{} {}    {} {}",
        paint.head("CPU"),
        paint.value(view.cpu_name.trim()),
        paint.head("GPU"),
        paint.value(&gpu)
    ));

    // Both sections have the same rows, so their headings and columns line up.
    let threads = |count: usize| paint.value(&format!("{count} on the CPU"));
    // The CPU threads that feed the GPUs, and the levels each GPU searches.
    let gpu_stat: Stat = (
        "GPU",
        paint.value(&match view.gpu_threads {
            0 => "not used".to_string(),
            feeding => {
                let levels: Vec<String> = view.gpu_levels.iter().map(|levels| levels.to_string()).collect();
                format!("{} levels & {feeding} CPU threads", levels.join(" / "))
            }
        }),
    );
    let dense_cleared: Vec<String> = (0..FAMILIES.len())
        .filter(|&family| !FAMILIES[family].sparse)
        .map(|family| format!("{}: {}", FAMILIES[family].name, view.schedule.cleared(family)))
        .collect();
    let dense_cleared: Stat = ("Cleared through", paint.value(&format!("{} hex digits", dense_cleared.join("   "))));
    let dense_pairs: Vec<(Stat, Stat)> = match &view.job {
        Some(job) => vec![
            (("Speed", job.speed.clone()), ("Nodes tested", job.nodes.clone())),
            (("Time left", job.time_left.clone()), ("Threads", threads(view.dense_threads))),
            (("Covered", job.covered.clone()), ("Job number", job.number.clone())),
        ],
        None => Vec::new(),
    };

    // The two families share the threads and keep within a few lengths of each
    // other, so the bar and the block's figures follow the one behind.
    let block = sparse::BLOCK as u64;
    let behind = view.sparse.iter().map(|state| state.block.lengths).min().unwrap_or(0);
    let rates = view.sparse_speed;
    let per_family = rates.lengths_average / view.sparse.len().max(1) as f64;
    let block_left = if per_family > 0.0 {
        format_duration(block.saturating_sub(behind) as f64 / per_family)
    } else {
        "estimating".to_string()
    };
    let block_number = view.sparse.iter().map(|state| state.block.from).min().map_or(1, |from| (from as u64 - 1) / block + 1);
    let block_nodes: u64 = view.sparse.iter().map(|state| state.block.nodes).sum();
    let sparse_cleared: Vec<String> = view
        .sparse
        .iter()
        .enumerate()
        .map(|(lane, state)| format!("{}: {}", FAMILIES[SPARSE_FAMILIES[lane]].name, grouped(state.cleared as u64)))
        .collect();
    let sparse_cleared: Stat = ("Cleared through", paint.value(&format!("{} hex digits", sparse_cleared.join("   "))));
    let sparse_pairs: Vec<(Stat, Stat)> = vec![
        (
            ("Speed", paint.value(&speed_text(rates.nodes_now, rates.nodes_average))),
            ("Nodes tested", paint.value(&nodes_text(block_nodes as f64))),
        ),
        (("Time left", paint.value(&block_left)), ("Threads", threads(view.sparse_threads))),
        (
            ("Covered", paint.value(&format!("{} of {} lengths", grouped(behind), grouped(block)))),
            ("Block number", paint.value(&grouped(block_number))),
        ),
    ];

    let head_width = [&dense_cleared, &sparse_cleared, &gpu_stat]
        .into_iter()
        .chain(dense_pairs.iter().chain(&sparse_pairs).flat_map(|(a, b)| [a, b]))
        .map(|(head, _)| head.len())
        .max()
        .unwrap_or(0);
    let cell = |(head, value): &Stat| format!("{}  {value}", paint.head(&format!("{head:<head_width$}")));
    let cell_width = dense_pairs
        .iter()
        .chain(&sparse_pairs)
        .flat_map(|(a, b)| [a, b])
        .map(|stat| visible_len(&cell(stat)))
        .max()
        .unwrap_or(0);
    let side_by_side = 2 * cell_width + STAT_GAP <= width;
    let section_rows = |pairs: &[(Stat, Stat)], whole: &[&Stat]| -> Vec<String> {
        let mut rows = Vec::new();
        for (a, b) in pairs {
            let (a, b) = (cell(a), cell(b));
            if side_by_side {
                rows.push(format!("{a}{}{b}", " ".repeat(cell_width - visible_len(&a) + STAT_GAP)));
            } else {
                rows.push(a);
                rows.push(b);
            }
        }
        rows.extend(whole.iter().map(|stat| cell(stat)));
        rows
    };

    lines.push(String::new());
    let mut dense_block = Vec::new();
    if view.dense_waiting {
        dense_block.push(format!(
            "{}  {}",
            paint.wrap("90", "Families 5, 7, 9 and F"),
            paint.wrap(WAIT_COLOUR, "waiting turn")
        ));
    } else {
        match &view.job {
            Some(job) => {
                dense_block.push(format!("{}  {}", section("Families 5, 7, 9 and F"), paint.value(&job.title)));
                dense_block.push(progress_bar(paint, "Current job", job.percent, width));
            }
            None => dense_block.push(format!("{}  {}", section("Families 5, 7, 9 and F"), paint.value(view.idle))),
        }
    }
    if view.job.is_some() {
        dense_block.extend(section_rows(&dense_pairs, &[&dense_cleared, &gpu_stat]));
    } else {
        dense_block.extend(section_rows(&dense_pairs, &[&dense_cleared]));
    }
    if view.dense_waiting {
        let title = dense_block.remove(0);
        dense_block = dense_block.into_iter().map(|row| paint.wrap("90", &strip_ansi(&row))).collect();
        dense_block.insert(0, title);
    }
    lines.extend(dense_block);

    lines.push(String::new());
    let mut sparse_block = Vec::new();
    if view.sparse_waiting {
        sparse_block.push(format!(
            "{}  {}",
            paint.wrap("90", "Families 1 and 3"),
            paint.wrap(WAIT_COLOUR, "waiting turn")
        ));
    } else {
        sparse_block.push(format!(
            "{}  {}",
            section("Families 1 and 3"),
            paint.value(&format!("logged in blocks of {} lengths", grouped(block)))
        ));
        sparse_block.push(progress_bar(paint, "Current block", behind as f64 * 100.0 / block as f64, width));
    }
    sparse_block.extend(section_rows(&sparse_pairs, &[&sparse_cleared]));
    if view.sparse_waiting {
        let title = sparse_block.remove(0);
        sparse_block = sparse_block.into_iter().map(|row| paint.wrap("90", &strip_ansi(&row))).collect();
        sparse_block.insert(0, title);
    }
    lines.extend(sparse_block);

    lines.push(String::new());
    lines.push(section("Recent events"));
    let room = height.saturating_sub(lines.len());
    let events = events();
    let list: Vec<&Notice> = events.as_ref().map(|list| list.iter().collect()).unwrap_or_default();
    if list.is_empty() && room > 0 {
        lines.push(paint.wrap("90", "none yet"));
    }
    // Newest last; walk back from the newest until the room is used.
    let mut shown: Vec<Vec<String>> = Vec::new();
    let mut used = 0;
    for notice in list.iter().rev() {
        let mut rows = wrap_event(&notice.text, width);
        if used + rows.len() > room {
            break;
        }
        used += rows.len();
        if notice.hit {
            rows = rows.iter().map(|row| paint.wrap(HIT_COLOUR, row)).collect();
        }
        shown.push(rows);
    }
    lines.extend(shown.into_iter().rev().flatten());
    drop(events);
    lines.truncate(height);
    lines.into_iter().map(|line| truncate(&line, width)).collect()
}

/// One event's rows on the dashboard: wrapped at spaces to `width`, later rows
/// indented under the text after the time, and at most three rows.
fn wrap_event(event: &str, width: usize) -> Vec<String> {
    const INDENT: usize = 10;
    const MAX_ROWS: usize = 3;
    let width = width.max(INDENT + 20);
    let mut rows: Vec<String> = Vec::new();
    let mut row = String::new();
    for word in event.split(' ') {
        let len = row.chars().count();
        let fresh = rows.is_empty() && row.is_empty() || len == INDENT && !rows.is_empty();
        if !fresh && len + 1 + word.chars().count() > width {
            rows.push(std::mem::replace(&mut row, " ".repeat(INDENT)));
        } else if !fresh {
            row.push(' ');
        }
        row.push_str(word);
    }
    rows.push(row);
    if rows.len() > MAX_ROWS {
        rows.truncate(MAX_ROWS);
        let last = &mut rows[MAX_ROWS - 1];
        let keep: String = last.chars().take(width.saturating_sub(3)).collect();
        *last = format!("{keep}...");
    }
    rows
}

/// Redraw the live stats in place: the progress bar for the current step, when
/// there is one, then the stats.
fn render_status(vt: bool, bar: Option<(&str, f64)>, stats: &[Stat], status_rows: &mut usize) {
    let mut out = io::stdout().lock();
    match console_width() {
        // Rows must stay narrower than the window: a row that wraps can't be
        // rewound by cursor movement, so the old frame would be left behind.
        Some(width) if vt => {
            let width = width.saturating_sub(1).max(20);
            let paint = Paint(true);
            let mut rows = Vec::new();
            if let Some((title, percent)) = bar {
                rows.push(truncate(&progress_bar(paint, title, percent, width), width));
            }
            rows.extend(stat_grid(paint, stats, width));
            let mut frame = String::new();
            if *status_rows > 1 {
                frame.push_str(&format!("\x1b[{}A", *status_rows - 1));
            }
            frame.push_str("\r\x1b[J");
            frame.push_str(&rows.join("\r\n"));
            *status_rows = rows.len();
            let _ = write!(out, "{frame}");
        }
        // A console that can't move the cursor gets one line, rewritten.
        Some(width) => {
            let width = width.saturating_sub(1).max(20);
            let line = truncate(&plain_line(bar, stats), width);
            let _ = write!(out, "\r{line:<width$}");
        }
        None => {
            let _ = writeln!(out, "{}", plain_line(bar, stats));
        }
    }
    let _ = out.flush();
}

/// Every stat on one line, for a console that can only rewrite a line.
fn plain_line(bar: Option<(&str, f64)>, stats: &[Stat]) -> String {
    let mut parts: Vec<String> = bar.map(|(title, percent)| format!("{title}: {percent:.2}%")).into_iter().collect();
    parts.extend(stats.iter().map(|(head, value)| format!("{head}: {value}")));
    parts.join(" | ")
}

/// Spaces between columns of stats.
const STAT_GAP: usize = 4;

/// The stats as an aligned grid of `heading  value` cells, in as many
/// columns as fit in `width`, row by row.
fn stat_grid(paint: Paint, stats: &[Stat], width: usize) -> Vec<String> {
    const GAP: usize = STAT_GAP;
    let head_width = stats.iter().map(|(head, _)| head.len()).max().unwrap_or(0);
    let cells: Vec<String> =
        stats.iter().map(|(head, value)| format!("{}  {value}", paint.head(&format!("{head:<head_width$}")))).collect();
    let cell_width = cells.iter().map(|cell| visible_len(cell)).max().unwrap_or(0);
    let columns = ((width + GAP) / (cell_width + GAP)).clamp(1, cells.len().max(1));
    cells
        .chunks(columns)
        .map(|row| {
            let mut line = String::new();
            for (i, cell) in row.iter().enumerate() {
                line.push_str(cell);
                if i + 1 < row.len() {
                    line.push_str(&" ".repeat(cell_width - visible_len(cell) + GAP));
                }
            }
            truncate(&line, width)
        })
        .collect()
}

/// The first `width` visible characters, keeping colour escapes, with the
/// colour reset if any were cut short.
fn truncate(text: &str, width: usize) -> String {
    if visible_len(text) <= width {
        return text.to_string();
    }
    let mut out = String::new();
    let mut len = 0;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            out.push(c);
            for c in chars.by_ref() {
                out.push(c);
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else if len < width {
            out.push(c);
            len += 1;
        }
    }
    if out.contains('\x1b') {
        out.push_str("\x1b[0m");
    }
    out
}

/// Visible width of the console window, or `None` when stdout is not a console.
fn console_width() -> Option<usize> {
    console_size().map(|(width, _)| width)
}

/// Visible `(width, height)` of the console window, or `None` when stdout is
/// not a console.
fn console_size() -> Option<(usize, usize)> {
    #![allow(dead_code)]
    #[repr(C)]
    struct Coord {
        x: i16,
        y: i16,
    }
    #[repr(C)]
    struct SmallRect {
        left: i16,
        top: i16,
        right: i16,
        bottom: i16,
    }
    #[repr(C)]
    struct ScreenBufferInfo {
        size: Coord,
        cursor: Coord,
        attributes: u16,
        window: SmallRect,
        max_window: Coord,
    }
    const STD_OUTPUT_HANDLE: i32 = -11;
    extern "system" {
        fn GetStdHandle(handle: i32) -> isize;
        fn GetConsoleScreenBufferInfo(handle: isize, info: *mut ScreenBufferInfo) -> i32;
    }
    unsafe {
        let handle = GetStdHandle(STD_OUTPUT_HANDLE);
        if handle == 0 || handle == -1 {
            return None;
        }
        let mut info = std::mem::zeroed::<ScreenBufferInfo>();
        if GetConsoleScreenBufferInfo(handle, &mut info) == 0 {
            return None;
        }
        let width = i32::from(info.window.right) - i32::from(info.window.left) + 1;
        let height = i32::from(info.window.bottom) - i32::from(info.window.top) + 1;
        let size = |n: i32| usize::try_from(n).ok().filter(|n| *n > 0);
        Some((size(width)?, size(height)?))
    }
}

#[allow(clippy::too_many_arguments)]
fn make_checkpoint(
    threads: usize,
    note: &str,
    job_index: usize,
    job: &Job,
    ranges: &[Row],
    segments: &[SegmentTally],
    hit_at: &[Index],
    hits: u64,
    schedule: &Schedule,
    job_secs: f64,
) -> Checkpoint {
    Checkpoint {
        threads,
        thread_note: note.to_string(),
        job_index,
        n: job.n,
        family: FAMILIES[job.family_index].name.to_string(),
        part: job.part,
        count: job.count,
        filter_desc: job.filter_desc.clone(),
        searched_secs: 0,
        hits,
        ranges: ranges.to_vec(),
        segments: segments.to_vec(),
        hit_at: hit_at.to_vec(),
        proof_head: String::new(),
        proof_lines: 0,
        fingerprint: FINGERPRINT.to_string(),
        schedule: schedule.clone(),
        job_secs,
        sparse: vec![SparseState::fresh(); SPARSE_FAMILIES.len()],
        bench: search::BenchChoice::default(),
    }
}

fn ask_keep_bench(checkpoint: &Checkpoint) -> bool {
    let (done, total) = progress_in(&checkpoint.ranges);
    let percent = if total == 0 {
        100.0
    } else {
        done as f64 * 100.0 / total as f64
    };
    println!(
        "Saved search: hex length {}, family {}, {done} of {total} candidates in this length ({percent:.2}%).",
        checkpoint.n, checkpoint.family
    );
    println!(
        "Time spent searching so far: {}, with {} hits.",
        format_duration(checkpoint.searched_secs as f64),
        checkpoint.hits
    );
    let levels = if checkpoint.bench.gpu_levels.is_empty() {
        "default".to_string()
    } else {
        checkpoint.bench.gpu_levels.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ")
    };
    let how = if checkpoint.bench.sparse_parallel {
        format!("{} threads in parallel", checkpoint.bench.sparse_threads)
    } else if checkpoint.bench.sparse_threads == 0 {
        "left out".to_string()
    } else {
        format!("bursts of {} threads", checkpoint.bench.sparse_threads)
    };
    println!(
        "Saved bench: {} dense threads, {} helpers per GPU, GPU levels {levels}, families 1 and 3 {how}.",
        checkpoint.threads,
        if checkpoint.bench.helpers == 0 { "default".to_string() } else { checkpoint.bench.helpers.to_string() }
    );
    if !checkpoint.thread_note.is_empty() {
        println!("Thread choice from that run: {}.", checkpoint.thread_note);
    }
    ask("Keep this bench? [Y/n]")
}

fn ask(prompt: &str) -> bool {
    let mut out = io::stdout().lock();
    loop {
        let _ = writeln!(out, "{prompt}");
        let _ = out.flush();
        drop(out);
        let mut line = String::new();
        if io::stdin().read_line(&mut line).is_err() {
            return false;
        }
        let answer = line.trim();
        if answer.is_empty() || answer.eq_ignore_ascii_case("y") || answer.eq_ignore_ascii_case("yes")
        {
            return true;
        }
        if answer.eq_ignore_ascii_case("n") || answer.eq_ignore_ascii_case("no") {
            return false;
        }
        out = io::stdout().lock();
        let _ = writeln!(out, "Please answer Y or n.");
    }
}

fn parse_args() -> Result<Config, String> {
    let mut config = Config {
        threads: None,
        helpers: None,
        checkpoint: PathBuf::from("checkpoint.txt"),
        hit: PathBuf::from("hit.txt"),
        proof: PathBuf::from("proof.txt"),
        verify: false,
        planted: false,
        weak_pal: false,
        samples: 3,
        gpu: GpuMode::Auto,
        gpu_int: None,
        gpu_levels: None,
        gpus: None,
        sparse_share: 5,
        priority: cpu::Priority::BelowNormal,
    };
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            "--threads" => config.threads = Some(take_usize(&mut args, "--threads")?),
            "--helpers" => {
                let n = take_usize(&mut args, "--helpers")?;
                if n == 0 {
                    return Err("--helpers must be at least 1".to_string());
                }
                config.helpers = Some(n);
            }
            "--checkpoint" => {
                config.checkpoint = PathBuf::from(take_string(&mut args, "--checkpoint")?)
            }
            "--hit" => config.hit = PathBuf::from(take_string(&mut args, "--hit")?),
            "--proof" => config.proof = PathBuf::from(take_string(&mut args, "--proof")?),
            "--verify" => config.verify = true,
            "--planted" => config.planted = true,
            "--weak-pal" => config.weak_pal = true,
            "--gpu" => {
                let text = take_string(&mut args, "--gpu")?;
                config.gpu = match text.to_ascii_lowercase().as_str() {
                    "auto" => GpuMode::Auto,
                    "on" => GpuMode::On,
                    "off" => GpuMode::Off,
                    _ => return Err(format!("--gpu must be auto, on or off, got {text}")),
                };
            }
            "--gpu-int" => {
                let text = take_string(&mut args, "--gpu-int")?;
                config.gpu_int = Some(match text.as_str() {
                    "32" => IntWidth::W32,
                    "64" => IntWidth::W64,
                    _ => return Err(format!("--gpu-int must be 32 or 64, got {text}")),
                });
            }
            "--gpu-levels" => {
                let levels = take_usize(&mut args, "--gpu-levels")?;
                if !(gpu::MIN_LEVELS..=gpu::MAX_LEVELS).contains(&levels) {
                    return Err(format!(
                        "--gpu-levels must be from {} to {}, got {levels}",
                        gpu::MIN_LEVELS,
                        gpu::MAX_LEVELS
                    ));
                }
                config.gpu_levels = Some(levels);
            }
            "--gpus" => {
                let text = take_string(&mut args, "--gpus")?;
                config.gpus = if text.eq_ignore_ascii_case("all") { None } else { Some(parse_gpu_list(&text)?) };
            }
            "--samples" => config.samples = take_usize(&mut args, "--samples")?,
            "--sparse-share" => {
                let percent = take_usize(&mut args, "--sparse-share")?;
                if percent > 100 {
                    return Err(format!("--sparse-share is a percentage from 0 to 100, got {percent}"));
                }
                config.sparse_share = percent as u32;
            }
            "--priority" => {
                let text = take_string(&mut args, "--priority")?;
                config.priority = cpu::Priority::parse(&text).ok_or_else(|| {
                    format!("--priority must be idle, below, normal, above or high, got {text}")
                })?;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if let Some(0) = config.threads {
        return Err("--threads must be at least 1".to_string());
    }
    Ok(config)
}

/// `--gpus`'s list of GPU numbers, such as `1,3`.
fn parse_gpu_list(text: &str) -> Result<Vec<usize>, String> {
    let numbers: Result<Vec<usize>, _> = text.split(',').map(|part| part.trim().parse::<usize>()).collect();
    match numbers {
        Ok(numbers) if !numbers.is_empty() && !numbers.contains(&0) => Ok(numbers),
        _ => Err(format!("--gpus needs GPU numbers from the startup list, such as 1 or 1,3, or all; got {text}")),
    }
}

fn take_usize(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<usize, String> {
    let text = take_string(args, flag)?;
    text.parse::<usize>()
        .map_err(|_| format!("{flag} needs a positive integer, got {text}"))
}

fn take_string(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} needs a value"))
}

fn print_help() {
    println!(
        "\
palsearch — search for numbers that are palindromes in base 2, base 10, and base 16

Usage:
  palsearch [--threads N] [--helpers N] [--gpu auto|on|off] [--gpu-int 32|64] [--gpus all|LIST]
            [--gpu-levels N] [--sparse-share PERCENT]
            [--priority idle|below|normal|above|high]
            [--checkpoint PATH] [--hit PATH] [--proof PATH]
  palsearch --verify [--proof PATH] [--samples N] [--threads N] [--priority ...]
  palsearch --planted [--threads N] [--priority ...]
  palsearch --weak-pal [--threads N] [--priority ...]

Switches:
  --threads N            CPU worker threads (at least 1). Skips the startup
                         thread test, which otherwise picks the fastest count
                         with the GPUs searching too.
  --helpers N            Helper threads per GPU (at least 1, no upper limit).
                         Default: the startup sweep, from 2 up by 2 until more
                         helpers stop making the search faster. The count is
                         kept in the save.
  --gpu auto|on|off      auto (default): use each GPU that makes the search at
                         least 10% faster in the startup test. on: use them
                         all without the test. off: search on the CPU only.
  --gpu-int 32|64        The GPU shaders' integer width. Default: whichever
                         the startup speed test finds faster on each GPU.
  --gpus all|LIST        Which GPUs to use, by their numbers in the startup
                         list, such as 1 or 1,3 (default all).
  --gpu-levels N         Levels each GPU searches below each subtree the CPU
                         hands it (20 to 30), kept for the whole run. Default:
                         the startup test picks it for each GPU, and it moves
                         a level when a job shows the GPU short of work or
                         its batches overflowing.
  --sparse-share PERCENT 0 leaves families 1 and 3 out. 100 searches only
                         them and pauses families 5, 7, 9 and F. Any other
                         value (default 5) lets the startup test choose
                         parallel threads beside the GPU, or bursts after each
                         hex length of the other families. The number is not
                         a split of the thread count.
  --priority LEVEL       CPU priority: idle, below (default), normal, above
                         or high.
  --checkpoint PATH      The save file (default checkpoint.txt).
  --hit PATH             Where hits are written (default hit.txt).
  --proof PATH           The proof log (default proof.txt).
  --verify               Check the proof log instead of searching.
  --samples N            With --verify: how many random segments and blocks
                         to search again and compare (default 3).
  --planted              Run planted-solution controls on the CPU and, when a
                         GPU is present, on both shader widths. Does not search.
  --weak-pal             Run pruned-vs-unpruned and brute-force agreement on
                         small lengths. Does not search.
  --help, -h             Show this text.

What it is for:
  palsearch looks for numbers that read the same forwards and backwards in
  binary, decimal and hexadecimal all at once. Only a handful are known, and
  it hunts for more. It checks every length in turn, from 1 hex digit up, and
  never stops on its own. To keep the work feasible it never tests most
  numbers one by one: it builds each candidate as a hex and binary palindrome,
  digit pair by digit pair, and drops whole branches as soon as the decimal
  digits can no longer form a palindrome. The CPU and GPU share the work,
  progress is saved every 30 seconds so it can be stopped and resumed at any
  time, and a hash-chained proof log records every length it has cleared so
  the result can be checked later.

How it works:

The search fixes hex digits from the outside in. Once the outer digits are
fixed, a number's leading decimal digits and its low bits are known, and a
decimal palindrome must end in its leading digits reversed; any subtree where
that fails mod 2^m is dropped whole. Residue bitmaps (built once per length,
using up to a quarter of the RAM and at most 7 GB) drop subtrees whose
remaining digits can't make the ending work mod 5^j. Families 5, 7, 9 and F
reach 254 hex digits; past 128, each length is searched in parts (4 at 129 hex
digits, 4 times as many every 2 digits more), each its own job in the save and
the proof log; a run of parts already ruled out by their fixed leading digits
is skipped on one line. The GPUs take every length, with their shaders built in
four sizes so that each length uses the smallest that holds its numbers. If
a GPU fails, its work goes back to the other workers and it is reopened after a
minute (then 2, 4, ... up to 30 minutes between tries).

Families 1 and 3 have no length limit and run on the CPU only. Two choices per
free hex digit, against about 1.2 bits of 2-adic constraint per level, shrink
their tree to about 0.87 children per level, so a whole length is a few nodes:
nothing to split into parts, and nothing for the GPU or the residue tables.
Past 2000 hex digits only the leading digits (to a few hundred digits, with
every rounding pushed outwards) and the low bits are worked out, so a length
costs about the same however long it is. --sparse-share 0 leaves them out.
--sparse-share 100 gives them every thread and pauses families 5, 7, 9 and F.
Any other value, including the default 5, follows the startup test. If some
CPU threads leave the GPU's rate within 5%, families 1 and 3 use those threads
beside the GPU, at the lowest priority inside this process. If every extra CPU
thread slows the GPU, they keep one such thread beside it, and after each hex
length of families 5, 7, 9 and F they take the CPU for 2% of the time that
length took. The thread counts are chosen by the startup tests and kept in
the save.

Each GPU (Vulkan, or DX12) searches the bottom levels of each subtree (28 to
start with) with 32-bit or 64-bit integer shaders; every leaf it returns is
re-checked on the CPU. More levels give the GPU more work for each subtree its
helper threads prepare: the startup test picks the count for each GPU, and a
job where the GPU waited for its helpers adds a level for the next.
Every GPU found is listed and numbered at startup, dedicated cards first. Each
has both shader widths timed on its own and keeps the faster. The helper
count is then swept from 2 up by 2 with no upper limit, and with no dense CPU threads, until more
helpers stop making the search faster. The dense-thread test runs at that
count, so a CPU worker is added only when it does not slow those helpers, and
a GPU is kept only if the search is at least 10% faster with it than without, so a slow built-in GPU is
normally left out. --gpu on keeps every GPU without testing, --gpu off uses no
GPU, --gpus picks which to use, and --gpu-int picks the shader width. All the
GPUs and CPU threads share each job, taking work from
one another as they run out, and each GPU holds its own copy of the residue
bitmaps in its memory. The threads that feed the GPUs run one step above the
CPU workers, so a GPU is never left waiting for them. If a GPU fails mid-run,
its work goes back to the other workers and the rest carry on.

The search starts at 1 hex digit and never ends on its own. Families 5, 7, 9
and F stay level with each other: whichever is furthest behind in hex length
goes next. Every hit is added to hit.txt with its search time and its decimal,
binary and hexadecimal forms (a hit over 100000 hex digits goes to its own
hit-N.txt), and the search keeps going.

At startup it prints the CPU, its architecture and the instruction sets it found.
If the save already holds a bench, it asks whether to keep that bench; Enter or Y
starts searching with the saved thread count, GPU levels and families 1 and 3
thread choice. n runs the sweeps again and stores the new choices in the same
save. A save with no bench, or a new search, runs the sweeps once. The dense
sweep times the CPU and GPUs together. The families 1 and 3 sweep times their
search alone. --threads N and --gpu-levels N skip the part of the sweep they set.

The search runs at below-normal priority, so programs in normal use get the CPU
first and it takes what is left; on an otherwise idle PC it runs at full speed.
--priority idle gives way to background tasks too, --priority normal competes
equally with other programs, and above or high put it ahead of them (high can
make the desktop slow to respond while every thread is busy). Realtime is not
offered. It applies to the CPU only; the GPU's work is scheduled by its driver.
While searching, Windows is told to keep the system awake so sleep cannot pause
the run; the display may still turn off.

Progress, total search time and the hit count are saved to checkpoint.txt every
30 seconds and on every hit. Each save ends in a SHA-256 checksum, is flushed to
disk and read back before it replaces the old one, and the save it replaces is
kept as checkpoint.prev.txt; checkpoint.hourly.txt is refreshed about once an
hour. At startup every copy is checked and the usable one with the most progress
is offered. A failed save is retried every second while the search continues.
Saves are never deleted; starting over renames them instead. Ctrl+C saves and exits.

proof.txt is an append-only log with one line per finished job and segment,
and one line per block of a million lengths of families 1 and 3, each
hash-chained to the line before, recording a fingerprint of the numbers that
reached the decimal test. --verify checks the chain, rechecks every logged hit,
and re-runs --samples random segments and blocks (default 3) to compare
fingerprints."
    );
}

fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "--".to_string();
    }
    let whole = secs.round() as u64;
    let hours = whole / 3600;
    let minutes = (whole % 3600) / 60;
    let seconds = whole % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

#[repr(C)]
#[allow(dead_code)]
struct LocalTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    millis: u16,
}

fn local_time() -> LocalTime {
    extern "system" {
        fn GetLocalTime(time: *mut LocalTime);
    }
    unsafe {
        let mut time = std::mem::zeroed::<LocalTime>();
        GetLocalTime(&mut time);
        time
    }
}

fn local_hms() -> String {
    let time = local_time();
    format!("{:02}:{:02}:{:02}", time.hour, time.minute, time.second)
}

fn local_date_time() -> String {
    let time = local_time();
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        time.year, time.month, time.day, time.hour, time.minute, time.second
    )
}

fn local_stamp() -> String {
    let time = local_time();
    format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        time.year, time.month, time.day, time.hour, time.minute, time.second
    )
}

fn enable_virtual_terminal() -> bool {
    const STD_OUTPUT_HANDLE: i32 = -11;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    extern "system" {
        fn GetStdHandle(handle: i32) -> isize;
        fn GetConsoleMode(handle: isize, mode: *mut u32) -> i32;
        fn SetConsoleMode(handle: isize, mode: u32) -> i32;
    }
    unsafe {
        let handle = GetStdHandle(STD_OUTPUT_HANDLE);
        if handle == 0 || handle == -1 {
            return false;
        }
        let mut mode = 0u32;
        if GetConsoleMode(handle, &mut mode) == 0 {
            return false;
        }
        SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
    }
}

fn install_ctrl_handler() {
    extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }
    unsafe extern "system" fn handler(ctrl: u32) -> i32 {
        if ctrl <= 2 {
            STOP.store(true, Ordering::SeqCst);
            1
        } else {
            0
        }
    }
    unsafe {
        SetConsoleCtrlHandler(Some(handler), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use search::build_job;

    /// A save `1 / done_fraction` of the way through family 5 at 40 hex digits.
    fn saved_at(job_index: usize, done_fraction: u128, searched_secs: u64) -> Checkpoint {
        let (family, n) = (2, 40);
        let job = build_job(family, n);
        let cursor = job.count / done_fraction;
        let mut checkpoint = make_checkpoint(
            16,
            "test",
            job_index,
            &job,
            &[(0, job.count, cursor)],
            &vec![SegmentTally::default(); segment_count(job.count)],
            &[],
            0,
            &Schedule::at(family, n),
            0.0,
        );
        checkpoint.searched_secs = searched_secs;
        checkpoint
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("palsearch-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn recovery_uses_the_usable_save_with_the_most_progress() {
        let dir = temp_dir("recover");
        let path = dir.join("checkpoint.txt");

        // Three saves in a row: the second becomes .prev, the third the main file.
        save_checkpoint(&path, &saved_at(300, 4, 10)).unwrap();
        save_checkpoint(&path, &saved_at(300, 2, 20)).unwrap();
        save_checkpoint(&path, &saved_at(301, 4, 30)).unwrap();
        let best = best_save(survey_saves(&path)).unwrap();
        assert_eq!(best.0, path);
        assert_eq!(best.1.searched_secs, 30);

        // A damaged main file falls back to the previous save.
        let mut bytes = fs::read(&path).unwrap();
        bytes[30] ^= 0x04;
        fs::write(&path, &bytes).unwrap();
        let checks = survey_saves(&path);
        assert!(checks.iter().any(|(p, r)| p == &path && r.is_err()));
        let best = best_save(checks).unwrap();
        assert_eq!(best.0, prev_path(&path));
        assert_eq!(best.1.searched_secs, 20);

        // A complete .tmp left by a crash between writing and replacing is newer still.
        fs::write(temp_path(&path), checkpoint_text(&saved_at(302, 2, 40))).unwrap();
        let best = best_save(survey_saves(&path)).unwrap();
        assert_eq!(best.0, temp_path(&path));

        // A cut-short .tmp is ignored.
        let text = checkpoint_text(&saved_at(303, 2, 50));
        fs::write(temp_path(&path), &text[..text.len() / 2]).unwrap();
        let best = best_save(survey_saves(&path)).unwrap();
        assert_eq!(best.1.searched_secs, 20);

        // With every copy unusable, the proof log rebuilds every family's progress.
        let proof_path = dir.join("proof.txt");
        let (mut proof, _) = ProofLog::open(&proof_path, "now", "x").unwrap();
        let line = |job: usize, fam: &str, n: usize, secs: &str| {
            vec![
                ("job", job.to_string()),
                ("fam", fam.to_string()),
                ("n", n.to_string()),
                ("secs", secs.to_string()),
                ("total_secs", "77".to_string()),
                ("total_hits", "5".to_string()),
            ]
        };
        let mut job = 0;
        for n in 1..=40 {
            proof.record("job", &line(job, "1", n, "0.0010"));
            job += 1;
        }
        for n in 1..=3 {
            proof.record("job", &line(job, "5", n, "0.0020"));
            job += 1;
        }
        proof.record("skip", &[("job", job.to_string()), ("fam", "5".to_string()), ("n", "4".to_string())]);
        job += 1;
        proof.record("job", &line(job, "5", 5, "0.0040"));
        let rebuilt = from_proof_log(&proof).unwrap();
        assert_eq!(rebuilt.job_index, job + 1);
        assert_eq!(rebuilt.schedule.cleared(0), 40);
        assert_eq!(rebuilt.schedule.cleared(2), 5);
        assert_eq!(rebuilt.schedule.families[2].recent, vec![(3, 0.002), (5, 0.004)]);
        assert_eq!(rebuilt.schedule.cleared(1), 0);
        // Families 1 and 3 resume on their own threads from the lengths they cleared.
        assert_eq!(rebuilt.sparse[0].cleared, 40);
        assert_eq!(rebuilt.sparse[0].block.from, 41);
        // Family 7 has done nothing yet, so its first length is the cheapest.
        assert_eq!((rebuilt.family.as_str(), rebuilt.n), ("7", 1));
        assert_eq!(rebuilt.searched_secs, 77);
        assert_eq!(rebuilt.hits, 5);
        validate_checkpoint(&rebuilt).unwrap();
        proof.record("new_search", &[("at", "later".to_string())]);
        assert!(from_proof_log(&proof).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    /// The live stats as the search shows them, for the layout tests.
    fn sample_stats(paint: Paint) -> Vec<Stat> {
        vec![
            ("Covered", paint.value("1.278e32 of 3.245e32 candidates")),
            ("Speed", paint.value("8.010e7/s now, 7.900e7/s average")),
            ("Step time left", paint.value("1:02:03")),
            ("Nodes tested", paint.value("1.234e9")),
            ("Total search time", paint.value("5:12:33")),
            ("Job number", paint.value("418")),
            ("Threads", paint.value("24 main + 6 for families 1 and 3")),
            ("Families 1 and 3", paint.value("both cleared through 9,696,958")),
            ("Last save", save_value(paint, "FAILED x2 since 04:05:06")),
            ("Hits", hits_value(paint, 5)),
        ]
    }

    #[test]
    fn the_stats_grid_fits_the_window_and_lines_up() {
        for paint in [Paint(false), Paint(true)] {
            let stats = sample_stats(paint);
            for width in [20, 40, 80, 119, 400] {
                let rows = stat_grid(paint, &stats, width);
                assert!(rows.iter().all(|row| visible_len(row) <= width), "width {width}: {rows:?}");
            }
            // A normal window shows two columns; every value starts in the
            // same place as the one above it.
            let rows = stat_grid(paint, &stats, 119);
            assert_eq!(rows.len(), 5, "{rows:?}");
            let plain: Vec<String> = stat_grid(Paint(false), &sample_stats(Paint(false)), 119);
            assert!(plain[0].starts_with("Covered            1.278e32"), "{}", plain[0]);
            let second = plain[0].find("Speed").unwrap();
            assert!(plain.iter().all(|row| row.get(second..second + 1).is_some_and(|c| c != " ")), "{plain:?}");
            // Too narrow for two, one column.
            assert_eq!(stat_grid(paint, &stats, 60).len(), stats.len());
        }
        assert_eq!(count(5.0), "5");
        assert_eq!(count(9_696_958.0), "9,696,958");
        assert_eq!(count(123_456.0), "123,456");
        assert_eq!(count(12_345_678.0), "1.235e7");
    }

    #[test]
    fn the_dashboard_fits_the_window_and_shows_every_section() {
        let paint = Paint(true);
        let schedule = Schedule::new();
        let mut sparse = vec![SparseState::fresh(); 2];
        sparse[0].cleared = 49_230_999;
        sparse[0].block.lengths = 230_999;
        sparse[1].cleared = 49_230_997;
        sparse[1].block.lengths = 230_997;
        for state in &mut sparse {
            state.block.from = 49_000_001;
            state.block.nodes = 2_500_000;
        }
        let view = DashboardView {
            job: Some(JobView {
                title: "Hex length 129, family 5, part 3 of 4".to_string(),
                percent: 42.17,
                speed: paint.value(&speed_text(1.13e8, 1.1e8)),
                rates: (1.13e8, 1.1e8),
                nodes: paint.value(&count(3.145e10)),
                time_left: paint.value("1:02:03 part / 2:14:03 length est."),
                covered: paint.value("2.682e34 of 8.308e34 candidates"),
                number: paint.value("473"),
            }),
            idle: "",
            schedule: &schedule,
            dense_threads: 15,
            gpu_threads: 9,
            gpu_levels: vec![27],
            sparse: &sparse,
            sparse_threads: 1,
            sparse_speed: SparseRates { lengths_now: 35_201.0, lengths_average: 36_000.0, nodes_now: 4.5e6, nodes_average: 4.4e6 },
            total_speed: (3.391e8, 3.302e8),
            searched_secs: 18_000.0,
            last_save: "05:33:15",
            hits: 5,
            cpu_name: "AMD Ryzen 7 5800X3D 8-Core Processor            ",
            dense_waiting: false,
            sparse_waiting: false,
        };
        for (width, height) in [(119, 40), (80, 30), (200, 12), (60, 8)] {
            let lines = dashboard_lines(&view, width, height);
            assert!(lines.len() <= height, "{width}x{height}: {} lines", lines.len());
            assert!(lines.iter().all(|line| visible_len(line) <= width), "{width}x{height}: {lines:?}");
        }
        let plain: Vec<String> = dashboard_lines(&view, 119, 40).iter().map(|line| strip(line)).collect();
        let has = |text: &str| plain.iter().any(|line| line.contains(text));
        assert!(has("Families 5, 7, 9 and F  Hex length 129, family 5, part 3 of 4"), "{plain:#?}");
        assert!(has("Current job [") && has("42.17%"));
        assert!(has("Current block [") && has("23.10%"));
        assert!(!has("Family 1 block") && !has("Family 3 block"));
        assert!(has("1: 49,230,999   3: 49,230,997 hex digits"));
        assert!(has("Recent events"));
        assert!(plain[1].starts_with("CPU AMD Ryzen 7 5800X3D 8-Core Processor    GPU "), "{plain:#?}");
        assert!(plain[0].ends_with("Last save 05:33:15    Speed 3.391e8/s now, 3.302e8/s avg"), "{plain:#?}");
        // Both sections: the same rows in the same order, side by side, in the same columns.
        let rows_of = |title: &str| -> Vec<String> {
            let from = plain.iter().position(|line| line.starts_with(title)).unwrap() + 2;
            plain[from..].iter().take_while(|line| !line.is_empty()).cloned().collect()
        };
        let (dense, sparse) = (rows_of("Families 5, 7, 9 and F"), rows_of("Families 1 and 3"));
        let heads = |rows: &[String]| -> Vec<(String, Option<usize>)> {
            rows.iter()
                .map(|row| (row.split("  ").next().unwrap().to_string(), row.find("Nodes tested").or(row.find("Threads"))))
                .collect()
        };
        assert_eq!(dense.len(), 5, "{dense:#?}");
        assert_eq!(heads(&dense)[..2], heads(&sparse)[..2], "{dense:#?}\n{sparse:#?}");
        assert!(dense[0].starts_with("Speed") && dense[0].contains("nodes/s now") && dense[0].contains("Nodes tested"));
        assert!(sparse[0].starts_with("Speed") && sparse[0].contains("nodes/s now") && !sparse[0].contains("lengths/s"));
        // A length split into parts: the part's time left and the rest of the length share one cell.
        assert!(dense[1].starts_with("Time left") && dense[1].contains("1:02:03 part / 2:14:03 length est."), "{dense:#?}");
        assert!(dense[1].contains("Threads") && dense[1].ends_with("15 on the CPU"), "{dense:#?}");
        assert!(dense[4].starts_with("GPU ") && dense[4].ends_with("27 levels & 9 CPU threads"), "{dense:#?}");
        assert_eq!(dense[4].find("27 levels"), dense[3].find("5: "), "the GPU row's value lines up: {dense:#?}");
        assert!(sparse[1].ends_with("1 on the CPU"), "{sparse:#?}");
        assert!(dense[2].starts_with("Covered") && dense[2].contains("Job number"));
        assert!(sparse[2].starts_with("Covered") && sparse[2].contains("230,997 of 1,000,000 lengths"));
        assert!(sparse[2].contains("Block number     50"), "{sparse:#?}");
        assert_eq!(dense[2].find("Job number"), sparse[2].find("Block number"));
        assert!(dense[3].starts_with("Cleared through") && sparse[3].starts_with("Cleared through"));
        assert!(!plain.iter().any(|line| line.contains("Step time left")));
        if std::env::var_os("PALSEARCH_SHOW").is_some() {
            for line in dashboard_lines(&view, 119, 34) {
                println!("{}", strip(&line));
            }
        }
    }

    #[test]
    fn helper_sweep_stops_when_more_helpers_stop_helping() {
        let rates = [1.0e9, 1.20e9, 1.21e9, 1.05e9];
        let mut calls = 0usize;
        let (picked, tried) = sweep_helpers(|n, _retest| {
            let index = n / 2 - 1;
            calls += 1;
            Some(rates[index])
        })
        .unwrap();
        // 4 is 20% faster than 2, so it is kept. 6 is not 5% faster than 4, so
        // it is timed twice and the climb stops. 8 is never tried.
        assert_eq!(picked, 4, "{tried:?}");
        assert_eq!(tried.iter().map(|&(n, _)| n).collect::<Vec<_>>(), vec![2, 4, 6]);
        assert_eq!(calls, 4, "the flat step is timed twice");
        // No cap at 16: a climb that is still 10% faster at each step continues.
        let (picked, tried) = sweep_helpers(|n, _retest| Some(if n <= 20 { n as f64 } else { 20.0 })).unwrap();
        assert_eq!(picked, 20, "{tried:?}");
        assert_eq!(tried.last().map(|&(n, _)| n), Some(22));
    }

    #[test]
    fn time_left_counts_down_with_steady_work() {
        let mut clock = JobClock::new();
        // 1% of the work a second, starting from 20% done in an earlier session.
        assert_eq!(clock.time_left(1.0, 0.20), None);
        assert_eq!(clock.time_left(2.0, 0.21), None);
        let left = clock.time_left(5.0, 0.24).unwrap();
        assert!((left - 76.0).abs() < 1e-6, "{left}");
        let later = clock.time_left(6.0, 0.25).unwrap();
        assert!((left - later - 1.0).abs() < 1e-6, "{left} then {later}");
        // After two minutes of steady work, a 10 s stall moves the estimate by
        // about a twelfth, not by a second a second.
        let mut clock = JobClock::new();
        for second in 0..=120 {
            clock.time_left(second as f64, second as f64 * 0.002);
        }
        let before = clock.time_left(121.0, 0.242).unwrap();
        let stalled = clock.time_left(131.0, 0.242).unwrap();
        assert!(stalled > before && stalled < before * 1.12, "{before} then {stalled}");
        // Old samples leave the window, so a speed-up shows within it.
        let mut clock = JobClock::new();
        for second in 0..=300 {
            let secs = second as f64;
            let work = if second <= 150 { secs * 0.001 } else { 0.15 + (secs - 150.0) * 0.003 };
            if let Some(left) = clock.time_left(secs, work) {
                if second == 300 {
                    let expect = (1.0 - work) / 0.003;
                    assert!((left - expect).abs() < 1.0, "{left} vs {expect}");
                }
            }
        }
    }

    /// Not a check: what the live stats would have said about one job's time
    /// left, beside how long it really had left. 16 CPU threads, no GPU.
    /// `PALSEARCH_JOB=family,n` (default `4,100`).
    /// `cargo test --release time_left_on_a_real_job -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn time_left_on_a_real_job() {
        let (family, n) = std::env::var("PALSEARCH_JOB")
            .ok()
            .and_then(|text| {
                let (f, n) = text.split_once(',')?;
                Some((f.parse().ok()?, n.parse().ok()?))
            })
            .unwrap_or((4usize, 100usize));
        let job = search::build_job(family, n);
        let mut samples: Vec<(f64, Option<f64>, f64, f64)> = Vec::new();
        let started = Instant::now();
        execute_job(&job, &[(0, job.count, 0)], &[], 16, |tick| {
            let (done, total) = progress_in(&tick.ranges);
            let secs = tick.elapsed.as_secs_f64();
            let average = tick.checked as f64 / secs.max(1e-9);
            let old = if average > 0.0 { total.saturating_sub(done) as f64 / average } else { f64::NAN };
            samples.push((secs, tick.work, old, done as f64 / total.max(1) as f64));
        });
        let total = started.elapsed().as_secs_f64();
        println!("family {} n={n}: {total:.1}s", FAMILIES[family].name);
        println!("  at       work   covered   new estimate   old estimate   really left");
        let mut clock = JobClock::new();
        let mut last_print = -10.0;
        for (secs, work, old, covered) in samples {
            let new = work.and_then(|work| clock.time_left(secs, work));
            if secs - last_print >= total / 25.0 {
                last_print = secs;
                let show = |value: Option<f64>| value.map_or("--".to_string(), format_duration);
                println!(
                    "  {:>6}  {:>6}  {:>7.2}%  {:>13}  {:>13}  {:>12}",
                    format_duration(secs),
                    work.map_or("--".to_string(), |w| format!("{:.2}%", w * 100.0)),
                    covered * 100.0,
                    show(new),
                    show(Some(old).filter(|old| old.is_finite())),
                    format_duration(total - secs)
                );
            }
        }
    }

    /// Not a check: the startup benchmark as a launch with default settings
    /// runs it, then the CPU-only sweep for comparison. Uses the GPUs:
    /// `cargo test --release startup_benchmark_runs -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn startup_benchmark_runs() {
        let config = Config {
            threads: None,
            helpers: None,
            checkpoint: PathBuf::from("unused-checkpoint.txt"),
            hit: PathBuf::from("unused-hit.txt"),
            proof: PathBuf::from("unused-proof.txt"),
            verify: false,
            samples: 3,
            gpu: GpuMode::Auto,
            gpu_int: None,
            gpu_levels: None,
            gpus: None,
            sparse_share: 5,
            priority: cpu::Priority::BelowNormal,
        };
        let cpu = cpu::detect();
        let started = Instant::now();
        let gpus = open_gpus(&config);
        let settings = choose_settings(&config, &cpu, gpus, None, true).unwrap();
        println!("== combined: {} threads, {} GPU(s), in {:.1}s", settings.threads, settings.gpus.len(), started.elapsed().as_secs_f64());
        search::set_gpus(Vec::new());
        let started = Instant::now();
        let alone = cpu_settings(&config, &cpu).unwrap();
        println!("== CPU only: {} threads, in {:.1}s", alone.threads, started.elapsed().as_secs_f64());
    }

    /// Not a check: combined `bench.rate` for helpers 8 vs 6 at 3 threads, and
    /// threads 4 vs 3 at helpers 8. Adopt a change only when this is higher.
    /// `cargo test --release combined_a4_a5_probe -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn combined_a4_a5_probe() {
        let cpu = cpu::detect();
        for (helpers, threads) in [(8usize, 3usize), (6, 3), (8, 4)] {
            let config = Config {
                threads: Some(threads),
                helpers: Some(helpers),
                checkpoint: PathBuf::from("unused-checkpoint.txt"),
                hit: PathBuf::from("unused-hit.txt"),
                proof: PathBuf::from("unused-proof.txt"),
                verify: false,
                samples: 3,
                gpu: GpuMode::On,
                gpu_int: None,
                gpu_levels: Some(28),
                gpus: None,
                sparse_share: 5,
                priority: cpu::Priority::BelowNormal,
            };
            let gpus = open_gpus(&config);
            assert!(!gpus.is_empty(), "need a GPU");
            let settings = choose_settings(&config, &cpu, gpus, None, true).unwrap();
            println!("== probe helpers={helpers} threads={threads} picked {}", settings.threads);
            search::set_gpus(Vec::new());
        }
    }

    /// Not a check: forced `--helpers 7 --threads 4` skips both sweeps.
    /// `cargo test --release startup_forced_overrides -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn startup_forced_overrides() {
        let cpu = cpu::detect();
        let config = Config {
            threads: Some(4),
            helpers: Some(7),
            checkpoint: PathBuf::from("unused-checkpoint.txt"),
            hit: PathBuf::from("unused-hit.txt"),
            proof: PathBuf::from("unused-proof.txt"),
            verify: false,
            samples: 3,
            gpu: GpuMode::On,
            gpu_int: None,
            gpu_levels: Some(28),
            gpus: None,
            sparse_share: 5,
            priority: cpu::Priority::BelowNormal,
        };
        let gpus = open_gpus(&config);
        assert!(!gpus.is_empty(), "need a GPU");
        let settings = choose_settings(&config, &cpu, gpus, None, true).unwrap();
        assert_eq!(settings.threads, 4, "forced --threads 4");
        assert!(!settings.gpus.is_empty(), "GPUs kept");
        assert_eq!(settings.gpus[0].0.helpers(), 7, "forced --helpers 7");
        assert_eq!(settings.gpus[0].0.levels(), 28, "forced --gpu-levels 28");
        println!("forced 7 helpers / 4 threads / 28 levels: ok");
        search::set_gpus(Vec::new());
    }

    #[test]
    fn gpu_lists_parse() {
        assert_eq!(parse_gpu_list("1"), Ok(vec![1]));
        assert_eq!(parse_gpu_list("1,3"), Ok(vec![1, 3]));
        assert_eq!(parse_gpu_list(" 2 , 1 "), Ok(vec![2, 1]));
        assert!(parse_gpu_list("0").is_err());
        assert!(parse_gpu_list("1,,2").is_err());
        assert!(parse_gpu_list("first").is_err());
    }

    /// The sweep on a made-up rate curve: the counts it tries, in order, and its pick.
    fn sweep(start: usize, limit: usize, rate: impl Fn(usize) -> f64) -> (Vec<usize>, usize) {
        sweep_steps(&quarter_steps(start, limit), rate)
    }

    fn sweep_steps(steps: &[usize], rate: impl Fn(usize) -> f64) -> (Vec<usize>, usize) {
        let results = sweep_threads(steps, |threads, _| Some(rate(threads))).unwrap();
        let tried = results.iter().map(|&(threads, _)| threads).collect();
        (tried, best_trial(&results).0)
    }

    #[test]
    fn the_thread_sweep_finds_a_peak_between_its_big_steps() {
        let peak_at = |peak: usize| move |t: usize| 1000.0 - ((t as f64) - peak as f64).powi(2);
        // Up a quarter at a time: 8, 10, 13, 17, 22. 17 ties 13 and 22 is slower,
        // so back to 13 and up one at a time: 14, 15, then 16 is lower.
        assert_eq!(sweep(8, 32, peak_at(15)), (vec![8, 10, 13, 17, 22, 14, 15, 16], 15));
        // A peak on a big step: 17 is slower, back to 10, and 11, 12, 13 (known), 14 falls.
        assert_eq!(sweep(8, 32, peak_at(13)), (vec![8, 10, 13, 17, 11, 12, 14], 13));
        // Slower from the first step: try the counts between, stop at the first fall.
        assert_eq!(sweep(8, 32, |t| 1000.0 - t as f64), (vec![8, 10, 9], 8));
        // Still rising at the limit: the limit.
        assert_eq!(sweep(8, 32, |t| t as f64), (vec![8, 10, 13, 17, 22, 28, 32], 32));
        // Hundreds of cores, peaking at 300: about a dozen big steps, then the fine climb.
        let (tried, best) = sweep(128, 1024, peak_at(300));
        assert_eq!(best, 300);
        assert!(tried.len() < 110, "{} trials", tried.len());
    }

    #[test]
    fn the_level_test_climbs_while_more_levels_keep_up_and_breaks_ties_shallower() {
        let run = |rate: &dyn Fn(usize) -> f64| {
            let (pick, tried) = sweep_levels(26, |count| Some(rate(count))).unwrap();
            (pick, tried.iter().map(|&(count, _)| count).collect::<Vec<_>>())
        };
        // Peaks at 28: climb to 29, which falls away, and keep 28.
        assert_eq!(run(&|c| 100.0 - ((c as f64) - 28.0).powi(2) * 3.0), (28, vec![26, 27, 28, 29]));
        // Flat within the tie from 26 to 28, then falling: the fewest levels that tie.
        assert_eq!(run(&|c| if c <= 28 { 100.0 - (c as f64 - 26.0) * 0.5 } else { 80.0 }), (26, vec![26, 27, 28, 29]));
        // More levels are slower: try fewer while each is clearly faster.
        assert_eq!(run(&|c| 100.0 - (c as f64 - 23.0).powi(2) * 5.0), (23, vec![26, 27, 25, 24, 23, 22]));
        // A count within the tie of the fastest: the fewest levels win.
        assert_eq!(run(&|c| 100.0 - (c as f64 - 23.0).powi(2) * 2.0), (22, vec![26, 27, 25, 24, 23, 22]));
        // Fewer is no better either: stay.
        assert_eq!(run(&|c| 100.0 - (c as f64 - 26.0).abs() * 5.0), (26, vec![26, 27, 25]));
        // Rising all the way: stop at the most there can be.
        let (pick, tried) = sweep_levels(26, |count| Some(count as f64 * 10.0)).unwrap();
        assert_eq!((pick, tried.last().unwrap().0), (gpu::MAX_LEVELS, gpu::MAX_LEVELS));
        // Ctrl+C mid-test stops it.
        assert!(sweep_levels(26, |count| (count < 28).then_some(1.0)).is_none());
    }

    #[test]
    fn with_gpus_the_sweep_steps_by_a_fifth_of_the_threads() {
        // 16 threads: 3.2, 6.4, 9.6, 12.8, 16, ... rounded, up to twice as many.
        assert_eq!(fifth_steps(16, 32), vec![3, 6, 10, 13, 16, 19, 22, 26, 29, 32]);
        assert_eq!(fifth_steps(8, 16), vec![2, 3, 5, 6, 8, 10, 11, 13, 14, 16]);
        // Few threads: at least one, no count twice.
        assert_eq!(fifth_steps(2, 4), vec![1, 2, 3, 4]);
        assert_eq!(fifth_steps(1, 1), vec![1]);
        let peak_at = |peak: usize| move |t: usize| 1000.0 - ((t as f64) - peak as f64).powi(2);
        // 13 is slower than 10: back to 6, then 7, 8, 9, 10 (known), 11, and 12 falls.
        assert_eq!(sweep_steps(&fifth_steps(16, 32), peak_at(11)), (vec![3, 6, 10, 13, 7, 8, 9, 11, 12], 11));
        // A peak at one thread: 6 is slower, so 4 and 5 are tried and the first step wins.
        assert_eq!(sweep_steps(&fifth_steps(16, 32), |t| 1000.0 - t as f64), (vec![3, 6, 4], 3));
    }

    #[test]
    fn the_thread_sweep_retests_a_drop_before_believing_it() {
        let mut calls: Vec<(usize, bool)> = Vec::new();
        // 13 measures low the first time only: the retest saves the sweep.
        let results = sweep_threads(&quarter_steps(8, 17), |threads, retest| {
            calls.push((threads, retest));
            Some(match (threads, retest) {
                (13, false) => 1.0,
                _ => threads as f64,
            })
        })
        .unwrap();
        assert!(calls.contains(&(13, true)), "{calls:?}");
        assert_eq!(best_trial(&results), (17, 17.0));
    }

    #[test]
    fn hits_show_in_gold_among_the_events() {
        let schedule = Schedule::new();
        let sparse = vec![SparseState::fresh(); 2];
        let view = DashboardView {
            job: None,
            idle: "paused",
            schedule: &schedule,
            dense_threads: 0,
            gpu_threads: 0,
            gpu_levels: Vec::new(),
            sparse: &sparse,
            sparse_threads: 1,
            sparse_speed: SparseRates::default(),
            total_speed: (0.0, 0.0),
            searched_secs: 0.0,
            last_save: "-",
            hits: 1,
            cpu_name: "CPU",
            dense_waiting: false,
            sparse_waiting: false,
        };
        *events() = Some(VecDeque::new());
        note("Family 1 cleared through 1,000 hex digits.");
        note_hit("Hit 6: 12345678987654321\n  search time: 1:00");
        let lines = dashboard_lines(&view, 119, 40);
        *events() = None;
        let row = |text: &str| lines.iter().find(|line| strip(line).contains(text)).unwrap().clone();
        assert!(row("Hit 6: 12345678987654321").contains(HIT_COLOUR));
        assert!(row("search time: 1:00").contains(HIT_COLOUR));
        assert!(!row("Family 1 cleared").contains(HIT_COLOUR));
    }

    #[test]
    fn long_events_wrap_under_their_text() {
        let short = "06:03:46  Family 1 cleared through 56,000,000 hex digits (1,000,000 lengths in 0:32).";
        assert_eq!(wrap_event(short, 119), vec![short.to_string()]);
        let rows = wrap_event(short, 50);
        assert_eq!(rows[0], "06:03:46  Family 1 cleared through 56,000,000 hex");
        assert_eq!(rows[1], "          digits (1,000,000 lengths in 0:32).");
        let long = format!("06:03:46  {}", "word ".repeat(100));
        let rows = wrap_event(long.trim_end(), 60);
        assert_eq!(rows.len(), 3);
        assert!(rows.iter().all(|row| row.chars().count() <= 60), "{rows:?}");
        assert!(rows[2].ends_with("..."));
    }

    /// The text of a line without its colours.
    fn strip(line: &str) -> String {
        let mut out = String::new();
        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                for c in chars.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn the_progress_bar_fills_its_width() {
        let plain = Paint(false);
        assert_eq!(progress_bar(plain, "n=9", 50.0, 30), "n=9 [########--------]  50.00%");
        assert_eq!(progress_bar(plain, "n=9", 0.0, 30), "n=9 [----------------]   0.00%");
        assert_eq!(progress_bar(plain, "n=9", 100.0, 30), "n=9 [################] 100.00%");
        for paint in [Paint(false), Paint(true)] {
            for width in [60, 119, 240] {
                let bar = progress_bar(paint, "Hex length 129, family 5, part 3 of 4", 42.17, width);
                assert_eq!(visible_len(&bar), width, "{bar}");
            }
        }
    }

    #[test]
    fn colours_take_no_room_on_screen() {
        let paint = Paint(true);
        let value = paint.value("1.278e32 of 3.245e32");
        assert_eq!(visible_len(&value), "1.278e32 of 3.245e32".len());
        // Cutting a coloured value short still resets the colour.
        let cut = truncate(&value, 8);
        assert_eq!(visible_len(&cut), 8);
        assert!(cut.ends_with("\x1b[0m"));
    }
}