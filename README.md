# palsearch

**Author:** Mark Williams

Assisted by Cursor/Grok

palsearch (Palindrome Search) is a program I developed over several weeks to try and push the boundary of where we've searched for palindrome matches in base 2, 10 and 16 numbers. I was inspired by the podcast [*The Rest Is Science*, "Is 100 Better Than 101?"](https://www.youtube.com/watch?v=mvUSeUl29d0) (1 November 2026, Michael Stevens and Hannah Fry) and upon hearing it had been 16 years since the last search, and having dabbled with AI coding recently, I thought I'd try my hand at seeing if I could find a match, or at the very least push the boundary further of what's been searched.

It seems I wasn't the only one inspired to search further, as three more results came out while this project was in development:

- [Parikshit Misra](https://blog.perryizgr8.com/projects/maths/2026/11/04/searching-for-a-palindrome-in-three-bases.html), 4 November 2026, cleared 109 hex digits, with the 110-digit leading-5 family left open.
- [Mudit Atrey](https://atrey.app/writeups/palindromes-base-2-10-16), November 2026, cleared 118 hex digits (nothing new below 2^472).
- [mtschoen/multibase-palindrome-search](https://github.com/mtschoen/multibase-palindrome-search), 2 November 2026, cleared families 1, 3, 5 and 7 through 64 hex digits and families 9 and F through 63, which together is every integer below 2^255.

Whereas some of those were about trying to form a mathematical proof, or just seeing what they could achieve, my palsearch started life as a "just see how far we can get" project and soon turned into something of a mini computer science project, as I attempted to increase its efficiency and speed over the course of its development, so I could maximise how far my PC could search within a reasonable time frame.

In the end, after exploring culling techniques and self-tuning methods, right down to trying to maximise the use of the Infinity Cache on my GPU to speed up random memory searches (which unfortunately proved unfruitful), I managed to achieve an 832% speedup.

However, at hex lengths beyond 142, at least on my system, you're starting to look at days to increase a family length by 1. So I stopped the search at a fairly round 3 days of wall time.

palsearch searches for integers that are palindromes in base 2, base 10, and base 16 at once. The single-digit examples are 1, 3, 5, 7, and 9. This program generates only the numbers that are already palindromes in both base 2 and base 16, then drops whole branches as soon as the decimal digits cannot form a palindrome.

The run published here stopped on 10 December 2026 after 73 hours 38 minutes of search time. Families 5, 7, 9, and F have all been cleared through 142 hexadecimal digits. Families 1 and 3 have been cleared through 5,150,289,922 hexadecimal digits. The only hits are the five single-digit numbers above.

Check the proof before trusting that bound: `palsearch --verify`.

palsearch was programmed and designed for anyone else to pick it up and continue the search, either from scratch or from where I've left off. Simply download `palsearch.exe` from the [releases page](https://github.com/erad84/palsearch/releases/tag/v0.4.0) as well as the 3 txt files found in the `run` folder. Choosing "n" on first start will allow palsearch to benchmark your system and configure itself optimally for best speed on your system before picking up where the checkpoint left off. Subsequent launches will allow you to skip the test as the configuration for your system is saved to the checkpoint when exited correctly (Ctrl + C at the terminal).

![A palsearch screenshot while the search was running](assets/palsearch-screenshot.png)
*A palsearch screenshot while the search was running.*

## Abstract

Every positive integer that is a palindrome in both base 2 and base 16 falls into one of six families, named by its leading hex digit: 1, 3, 5, 7, 9, and F. Families 5, 7, 9, and F have four choices for each free hex digit. They are searched by a pruning tree on the CPU and, when it helps, on a GPU. Families 1 and 3 have two choices. Their trees die out within a few levels, so they are searched on the CPU alone, with no length limit.

On an AMD Ryzen 7 5800X3D, 32 GB of RAM, and an AMD Radeon RX 9070 XT, the published run cleared every candidate of families 5, 7, 9, and F with at most 142 hex digits, and carried families 1 and 3 past five billion hex digits. No multi-digit hit was found. The hash-chained log of that run is in [`run/proof.txt`](run/proof.txt). The save to resume from is [`run/checkpoint.txt`](run/checkpoint.txt).

## How it was written

palsearch is written in Rust. Mark Williams directed the work inside Cursor (now Grok Build). An AI coding assistant wrote and revised the code under that direction. The assistant is not the author.

The search that produced this repository's proof log is version 0.3.0. The current release binary is 0.4.0 (same search engine, with `--planted` and `--weak-pal` verification switches added). The binary is built for AMD Zen 3 (`target-cpu=znver3`). A normal build does not need that flag:

```
cargo build --release
```

## Minimum machine

A 64-bit Windows PC. The published build needs AVX2, BMI2, and FMA, which is Intel Core 4th generation (Haswell, 2013) and later, or AMD Zen 1 and later. One CPU core is enough. A GPU is optional. If one is present it is used through Vulkan, or through DirectX 12 when Vulkan is not available, and it is kept only when the startup test shows that it helps.

Residue tables use a quarter of installed RAM, then stop at 7 GB. A 32 GB machine gets the largest table. A 16 GB machine leaves that table out and still runs. Less RAM still runs, with fewer tables. From 28 GB upward the budget is the same 7 GB. Linux and macOS are not claimed: the Windows-only calls have fallbacks, and this program has not been run there.

## The six families

Hex digits are fixed from the outside in. A number that is a palindrome in both base 2 and base 16 can use only the digits that equal their own bit reversal.

| Family | Alphabet | Length limit | Where it runs |
| --- | --- | --- | --- |
| 1 | `{0,1}` | none | CPU, `long` |
| 3 | `{0,3}` | none | CPU, `long` |
| 5, 7 | `{0,2,5,7}` | 254 hex digits | CPU and GPU, `prune` |
| 9, F | `{0,6,9,F}` | 254 hex digits | CPU and GPU, `prune` |

Families 5, 7, 9, and F past 128 hex digits are split into parts, because a 128-bit index cannot number every candidate. Length 142 has 16,384 parts. Length 143 has 65,536.

## Two search paths

**Families 5, 7, 9, and F** walk the pruning tree in `src/prune.rs`, on the CPU and the GPU. They use the 2-adic suffix test, 5-adic residue bitmaps and Bloom filters, an exact check modulo 5^j at each leaf, and a filter on the first decimal digit modulo 110.

**Families 1 and 3** do not take that path. `src/sparse.rs` sends every length to `src/long.rs`. That search uses only the 2-adic suffix test, with no 128-bit cap on the low bits, and a full decimal check on any leaf that survives. It does not use the 5-adic tables, the Bloom filters, the modulo-110 filter, or the GPU.

They are quick because each free hex digit has two choices, while each level of the tree still adds about 1.2 bits of 2-adic constraint. The tree shrinks to about 0.87 children per level and dies within a few levels, at any length. A whole length is a handful of nodes: nothing to split into parts, nothing to hand to a GPU, and nothing for a residue table to pay for. Past 2,000 hex digits the search stops keeping the whole integer. It keeps outward-rounded leading digits of 16^(n−1), and doubles the precision only if a branch needs it. The cost of one length then stays about flat. In this run a million lengths took 26.4 seconds for family 1 and 26.2 seconds for family 3.

## How branches are dropped

Once the outer hex digits are fixed, every number below that node shares its leading decimal digits and its low bits. A decimal palindrome has to end in those leading digits reversed. If the reversed prefix and the known low bits disagree modulo 2^m, the whole subtree is dropped. That is the 2-adic suffix test.

The dense families also drop a subtree when the free hex digits cannot reach the required residue modulo 5^j. Those reachable residues are stored as bitmaps, or as Bloom filters on long jobs. A separate filter drops a part whose possible first decimal digits cannot occur in a decimal palindrome of that length. A part whose fixed leading places already fail the suffix test is skipped before any search, and a run of such parts is one line in the proof log.

The shrinkage measured for this method, and written in the pruning code, is about 4 children per level down to about 1.74 for families 5, 7, 9, and F, and about 2 children down to about 0.87 for families 1 and 3. That is a description of this search. It is not offered as a new theorem.

## Residue tables and the 7 GB cap

`cut_memory` takes a quarter of installed RAM and then stops at 7 GB. The cap is a constant. It holds the tables worth keeping: the 3.8 GB bitmap modulo 5^15, three 763 MB bitmaps modulo 5^14, and the smaller layers. On a long job, Bloom filters of up to 4 GB replace the largest bitmaps.

A 16 GB machine gets a 4 GB budget, so the 5^15 bitmap is left out. A 128 GB machine still gets 7 GB. The next exact bitmap, modulo 5^16, is 19 GB and is not in the layer list. A 4 GB filter tried in its place, at 17 free places, spent as much time on lookups as it saved in nodes, so it was not kept. The GPU holds its own copy of the tables in video memory, sized from the card. Spare system RAM is not used.

## CPU, GPU, and threads

The GPU, through wgpu, searches the bottom of each subtree. Every leaf it returns is checked again on the CPU, so a faulty GPU can only waste time. Families 5, 7, 9, and F stay level: whichever is furthest behind in hex length goes next.

Three kinds of thread do different work:

- **Dense threads** search families 5, 7, 9, and F, sharing each job with the GPU.
- **Helper threads** only prepare subtrees for the GPU. There is no fixed count.
- **Families 1 and 3** never use the dense workers. They run at the lowest priority inside the process, either beside the GPU or in a burst after a dense length finishes.

Threads are not pinned to cores. Cores the startup test did not ask for stay idle.

## Startup test

Helpers are chosen first, then dense workers.

With the GPU searching and no dense workers, the helper count starts at 2 and climbs by 2, with no upper limit. A step is kept only when it is more than 5% faster than the last step kept. A step that misses that mark is timed twice, and the climb stops if the better of the two is still flat. A weak GPU therefore stops at 2 or 4. A CPU with hundreds of cores can keep climbing. Each helper gets its own slice of the work.

The dense sweep then runs at that helper count, from 0 workers up, in steps of about a fifth of the logical cores, to twice the logical core count. One result is kept, using a 5% band against the GPU and its helpers alone:

- Some count is more than 5% faster. The fastest such count joins the dense search.
- No count is faster, but some stay within 5%. Dense workers stay at 0, and the largest such count is given to families 1 and 3, in parallel, at the lowest priority.
- Every count of one or more is slower. Dense workers stay at 0. Families 1 and 3 keep one lowest-priority thread beside the GPU. A separate test, with the GPU idle, chooses how many threads their bursts use. After each hex length of families 5, 7, 9, and F, they take the CPU for 2% of the time that length took.

This machine took the third case: 0 dense threads, 4 helpers, bursts of 16 threads, and one lowest-priority thread beside the GPU. The saved bench was 2.26×10^9 tree nodes per second at 28 GPU levels with 64-bit shaders. Adding dense workers made the GPU slower, so the test left them out.

A GPU is kept only when the sweep is at least 10% faster with it than without it. On different hardware, answer `n` when asked whether to keep a saved bench. Both sweeps then run again. Keeping this machine's bench on a weaker GPU leaves the dense pool at 0.

## After the bench, and a starved GPU

The helper count, the dense count, the GPU levels, and the shader width are stored in the checkpoint. The next launch on the same machine can keep them and skip the sweeps. `--helpers` overrides the saved helper count.

During the search, a job of at least 20 seconds that waited on its helpers for more than 3% of the time, on a shader larger than the 20-limb one, adds 2 helpers for the next job. There is no ceiling. After three such jobs, the next one adds a GPU level instead. One more level is about 1.7 times the work in each subtree the helpers already packed, so the helpers do less per GPU node. A level increase does not return a thread to the dense pool. A helper increase does: the next job drops the same number of dense workers, and will not go below zero. On this machine the dense pool was already 0. `--gpu-levels` fixes the level count and turns this adjustment off.

## Switches

| Switch | What it does |
| --- | --- |
| `--threads N` | Dense CPU workers. Skips the dense sweep. |
| `--helpers N` | Helper threads per GPU, at least 1, no upper limit. Skips the helper sweep. The count is kept in the save. |
| `--gpu auto\|on\|off` | Default `auto`: keep a GPU only if it adds at least 10%. |
| `--gpu-int 32\|64` | Shader integer width. Default: whichever the bench finds faster on that GPU. |
| `--gpus all\|LIST` | Which GPUs, by their numbers in the startup list. |
| `--gpu-levels N` | Levels each GPU searches below a subtree, from 20 to 30. |
| `--sparse-share PERCENT` | Default 5. `0` leaves families 1 and 3 out. `100` searches only them and pauses the others. Any other value lets the bench choose parallel threads or bursts. The number is not a split of the thread count. |
| `--priority LEVEL` | `idle`, `below` (default), `normal`, `above`, or `high`. |
| `--checkpoint PATH` | Save file. Default `checkpoint.txt`. |
| `--hit PATH` | Hit list. Default `hit.txt`. |
| `--proof PATH` | Proof log. Default `proof.txt`. |
| `--verify` | Check the proof log instead of searching. |
| `--samples N` | With `--verify`, how many segments and blocks to search again. Default 3. |
| `--planted` | Run planted-solution controls on the CPU and, when a GPU is present, on both shader widths. Does not search. |
| `--weak-pal` | Run pruned-vs-unpruned and brute-force agreement on small lengths. Does not search. |

`palsearch --help` prints the same list.

## What was measured and left off

After noticing the GPU was only reaching about 84% utilisation, I used AMD's Radeon GPU Analyzer 2.15 (for the RX 9070 XT's gfx1201 chip) and palsearch's own per-level GPU timers to determine the bottleneck. The analyzer found no register or spill limit, and the timers showed that the probe of the 4 GiB table at depth 54 took about 46% of GPU time. It was determined that the main bottleneck to reaching full performance was the GPU worker threads waiting on lots of random reads from VRAM. This prompted me to try to exercise the card's 64 MB of Infinity Cache more.

Bucketed probing of the GPU's Infinity Cache was faster in a small probe but slower on the full search. In the standalone 4 GiB microbenchmark (`bench_bucketed_bloom`, 256M probes), random GDDR6 probing ran at 2.29 billion probes per second (117.2 ms), whereas bucketed Infinity Cache probing with an LDS radix scatter finished in 61.1 ms (1.92× faster overall, with the probe phase itself reaching 5.97 billion probes per second, 2.6× faster). On the full search, however, a fixed slice of family F at 120 hex digits fell from about 2.1×10^9 nodes per second to about 1.5×10^9. That probing is off. This is not a claim that the current shader is optimal. However, after many rounds of trying to increase search speed on the GPU, memory bandwidth and latency on the card ultimately became the bottleneck for further progression. Though at about 84% usage, the GPU was pretty much maxed out as is.

A dual-lattice certificate published by Mudit Atrey is implemented as `DualWindow` in `src/prune.rs` and left off. On family 5 at 72 hex digits it rejected 414 nodes the bitmap had kept, about 0.6% fewer nodes, in the same time frame, thus no speedup was gained, so it was not put in the GPU shader. See Credits.

## The proof

`run/proof.txt` is append-only. Every line ends with the SHA-256 of the line before it and the SHA-256 of itself. Editing, removing, or reordering a line breaks every hash after it. The log has 36,985 lines. Its last hash, which the checkpoint records as `proof_head`, is

```
b2e089a71ad0506df6df278c6139416f10fd41664081f4299efbd4e6583d459a
```

The checkpoint's own trailer is

```
sha256 e5cb9365fe23caa60820f536b3b5177c73d5c8d31714b780d2f1a68c69ca170f
```

`palsearch --verify` checks the chain, recomputes every logged hit, and searches sample segments and blocks again. Do that before trusting the bound. The fingerprint recorded for numbers that reached the decimal test is `prune-2adic`.

### How the search is verified

The release binary can run the same controls without building from source:

- `palsearch --planted` — plants known decimal palindromes (via an additive offset \(c = P_0 - N_0\)) across all four dense families (5, 7, 9, F) at lengths 20, 40, 80, 100, 120, and 142 hex digits on the CPU (24 cases), and at lengths 40, 80, 120, and 142 through both GPU shader widths when a GPU is present (16 cases). Both suites were run and passed (24/24 on CPU, 16/16 on GPU).
- `palsearch --weak-pal` — checks that adding 5-adic bitmaps and Bloom cuts produces the exact same leaves and hits as the unpruned search on lengths 8, 10, 12, and 14 across all four dense families, and matches an independent brute-force scan over shifted candidates. This was run and passed.

`cargo test` covers the same planted and weak-palindrome runners, plus:

- **CPU vs. GPU exactness:** tests in `src/gpu.rs` (`gpu_matches_cpu_exactly`, `gpu_matches_cpu_at_every_memory_budget`, `gpu_matches_cpu_with_every_bitmap_buffer`, `gpu_matches_cpu_with_the_bloom_layers`, `gpu_matches_cpu_with_every_shader_size`) verify that the GPU shaders and GPU-built Bloom filters match the CPU bit-for-bit.
- **Sparse path and proof log:** tests in `src/long.rs` (including `sparse_bounds_never_reject_exact_length_around_threshold` across lengths 1998–2050, which was run and passed) verify exact and outward-rounded bounds; tests in `src/proof.rs` and `src/verify.rs` check the SHA-256 chain and segment verification.

Run `cargo test --release` for the unit suite, or `palsearch --planted` / `palsearch --weak-pal` on the release binary.

### Why each pruning step is sound

- **Dense path (families 5, 7, 9, and F through 142 hex digits):** every pruning test uses exact integer arithmetic—no floating-point rounding. Once the leading \(m\) decimal digits of a subtree are locked (identical between the subtree's minimum and maximum), the reversed leading digits must match the known low bits modulo \(2^m\) and the reachable residues modulo \(5^j\). Both the exact 5-adic bitmaps and the Bloom filters are built from the exact set of reachable residues; a Bloom filter can only produce false positives (keeping an extra node to inspect), never false negatives. Leaves are checked exactly modulo \(5^j\) and then against the full decimal representation.
- **Sparse path (families 1 and 3 in `src/long.rs`):** uses exact integer arithmetic through `EXACT_MAX_HEX = 2000`. Past 2000 hex digits, it bounds \(16^{n-1}\) with outward-rounded intervals (`lo <= exact <= hi`), which can only lock fewer leading digits and keep extra nodes, never reject a valid palindrome.

### Independent verification

To verify the published bound with the release binary (no Rust toolchain required):

1. Download `palsearch.exe` from the [releases page](https://github.com/erad84/palsearch/releases/tag/v0.4.0) and the three files in `run/`.
2. Run `palsearch --planted` and `palsearch --weak-pal` to confirm the planted-solution and pruned-vs-unpruned controls pass.
3. Run `palsearch --verify --proof run/proof.txt --samples 10` (or any sample count) to check the SHA-256 chain, confirm `proof_head` matches `run/checkpoint.txt`, and re-search random proven segments and blocks.
4. Spot-check small lengths against an independent implementation (such as a short Python brute-force script or another published engine like Mudit Atrey's `tripal`).

To verify by building from source with Rust:

1. Clone this repository, inspect `src/`, and build with `cargo build --release` (on Windows with spaces in the path, build via a junction without spaces, as noted above).
2. Run the unit suite with `cargo test --release`. That includes the same planted-solution and weak-palindrome runners as the CLI switches, plus CPU-vs-GPU exactness, sparse-bound, and proof-log tests.
3. Optionally run the ignored GPU planted-solution test with `cargo test --release gpu_finds_planted_solutions_at_full_size -- --ignored` on a machine with a supported GPU.
4. Run the built binary with `--planted`, `--weak-pal`, and `--verify` as above.

## This run

| | |
| --- | --- |
| Machine | AMD Ryzen 7 5800X3D, 32 GB RAM, AMD Radeon RX 9070 XT, Windows |
| Priority | below normal |
| Dense threads | 0 |
| Helpers | 4 |
| GPU | 28 levels, 64-bit shaders, 2.26×10^9 nodes/s on the saved bench |
| Families 1 and 3 | bursts of 16 threads, plus one lowest-priority thread |
| Search time | 265,084 seconds (73 hours 38 minutes) |
| Stopped | 10 December 2026, 14:41:32, at job 2090 |
| Hits | 1, 3, 5, 7, and 9 |

Where each family stood when the run stopped:

| Family | Cleared through | Position at the stop |
| --- | --- | --- |
| 1 | 5,150,289,922 hex digits | inside the next block of a million lengths |
| 3 | 5,150,289,922 hex digits | inside the next block of a million lengths |
| 5 | 142 hex digits | length 143, part index 51,173 of 65,536 |
| 7 | 142 hex digits | length 143, part index 43,028 of 65,536 |
| 9 | 142 hex digits | length 143, part index 19,605 of 65,536 |
| F | 143 hex digits | length 144, part index 0 |

The proof's last finished blocks for families 1 and 3 end at 5,150,000,000 hex digits. The checkpoint also records 289,922 further lengths of each family, not yet enough to fill another million-length block. Those lengths are in the save. They are not yet a block line in the proof.

Family F's length 143 was cleared entirely by skips. Families 5, 7, and 9 were still inside length 143. Family 5 had spent 3,520 seconds on the parts of that length finished so far. That is not the time for the whole length.

The five hits, from `run/hit.txt`, are the single digits. Each was found at the start of the search.

## Time spent on each dense length

Hours below are the sum of `secs` on `job` lines in the proof, for that family and hex length. A skip is a length the proof ruled out without a search. `0` is a logged job whose recorded time rounds to nothing. Lengths before 130 are in the proof; they are shorter than these.

| Hex digits | Family 5 | Family 7 | Family 9 | Family F | Total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 130 | 0.07 | 0.01 | 0 | 0.14 | 0.22 |
| 131 | 0.27 | skip | 0.09 | 0.43 | 0.79 |
| 132 | 0 | 0 | 0.46 | skip | 0.46 |
| 133 | skip | skip | 0.21 | 0.98 | 1.19 |
| 134 | skip | skip | 0.73 | skip | 0.73 |
| 135 | 0.88 | 0.34 | skip | 0.40 | 1.62 |
| 136 | 0.29 | skip | 2.56 | 1.34 | 4.19 |
| 137 | 1.08 | skip | 2.21 | 1.11 | 4.40 |
| 138 | 0.73 | skip | 0.55 | 2.85 | 4.13 |
| 139 | 5.84 | skip | 1.05 | skip | 6.89 |
| 140 | 2.79 | 2.46 | skip | 0.32 | 5.57 |
| 141 | 4.00 | skip | 4.35 | skip | 8.35 |
| 142 | skip | skip | 21.17 | 5.70 | 26.87 |

A skipped length can be a single line in the log. The next searched length of the same family can be many hours. The column is not a smooth curve. At 142 hex digits, family 5 was skipped because its fixed leading places fail, and family 7 was skipped because of an even first digit. Family 9, at 21.17 hours, is the long search at that length. Family F, at 5.70 hours, was partly skipped and partly searched.

## Extrapolation

These are not measurements. For each dense family the growth per extra hex digit is taken from its last two lengths that actually took time, the same rule as `Schedule::length_estimate`: the ratio of those times, raised to `1 / (difference in length)`, then clamped between 1 and 3. The projection below assumes the next length is searched in full. A skipped length costs about nothing, and this run skipped many of them. Do not read the large totals as a calendar forecast.

| Family | Last two searched lengths | Growth per digit |
| --- | --- | --- |
| 5 | 140 at 2.79 h, 141 at 4.00 h | 1.43 |
| 7 | 135 at 0.34 h, 140 at 2.46 h | 1.48 |
| 9 | 141 at 4.35 h, 142 at 21.17 h | 4.86, clamped to 3 |
| F | 140 at 0.32 h, 142 at 5.70 h | 4.21, clamped to 3 |

Projected hours if that many further digits are each searched in full, starting from the later of those two lengths:

| Steps ahead | Family 5 | Family 7 | Family 9 | Family F | Total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.7 | 3.6 | 63.5 | 17.1 | 89.9 |
| 2 | 8.2 | 5.4 | 191 | 51 | 256 |
| 3 | 11.8 | 8.0 | 572 | 154 | 746 |
| 4 | 16.9 | 11.9 | 1,715 | 461 | 2,205 |
| 5 | 24.1 | 17.6 | 5,144 | 1,384 | 6,570 |
| 6 | 34.6 | 26.1 | 15,431 | 4,152 | 19,644 |
| 7 | 49.6 | 38.7 | 46,294 | 12,455 | 58,837 |
| 8 | 71.0 | 57.3 | 138,882 | 37,366 | 176,376 |
| Sum of the eight | 222 | 169 | 208,292 | 56,040 | 264,723 |

Family 5's one-step projection, 5.7 hours for length 142, is an example of the difference. Length 142 of family 5 was skipped. The projection is what a searched length would have cost.

Families 1 and 3 do not use this ratio. Past a couple of thousand hex digits their cost per length stays about flat, which is what `src/long.rs` is built to do. Family 1's first block of a million lengths took 24.2 seconds. Its last finished block, ending at 5,150,000,000 hex digits, took 26.2 seconds. The mean over 5,150 blocks is 26.42 seconds. Family 3's mean is 26.16 seconds, and its last block took 26.0 seconds. The proof records 37.79 hours of that per-length time for family 1 and 37.42 hours for family 3.

At the same rate, another billion lengths is 7.34 hours of per-length time for family 1 and 7.27 hours for family 3. Calendar time is longer. On this machine they had one lowest-priority thread beside the GPU, plus a burst of 16 threads for 2% of each dense length, and they waited out the dense families between bursts.

## Development history

About five and a half weeks, from 2 November 2026 to this publication. The proof log of the published run was created on 13 November 2026, after an earlier CPU-only campaign was discarded so the log would cover the search from the first digit.

- **2 November.** The program did not exist yet.
- **3 November.** CPU search, stop and resume, a running search-time total, hits written out. A bounded CPU run reached hex length 80 for families 1 and 3 in 2 hours 14 minutes and found no multi-digit hit, at 9.04×10^8 candidates per second. That unit is candidates, not tree nodes.
- **10–12 November.** Startup thread sweep, CPU tuning for this Zen 3 chip, then SHA-256 on the checkpoint and the hash-chained proof log. The search was started again from scratch so the log would cover every digit.
- **13 November.** First GPU session in the proof log: 64-bit shaders, 8 dense threads, and a 20% share for families 1 and 3. Dashboard, below-normal priority, and the 5% sparse setting. Measured that day, in tree nodes: 2.34×10^8 per second, then 3.39×10^8 after two batches were kept in flight, then 3.70×10^8.
- **17 November.** Combined CPU and GPU bench measured 1.43×10^9 nodes per second (1.28×10^9 during the sweep). A GPU-only slice of family F at 120 hex digits measured 1.57×10^9 at 29 levels and 1.61×10^9 at 28. The bench on this machine moved toward 0 dense CPU threads beside the GPU.
- **8–10 December.** Shader tuning on the RX 9070 XT. A fixed slice of family F at 120 hex digits measured 2.14×10^9 to 2.18×10^9 nodes per second. The saved bench on 10 December recorded 2.19×10^9 with 0 dense threads, and the live search that day was about 2.0×10^9. Bucketed Infinity Cache probing was tried and left off. One lowest-priority thread for families 1 and 3 was added beside the GPU. The startup bench gained the helper sweep described above, and a starved GPU was allowed to add helpers with no fixed ceiling, giving the same number of dense workers back on the next job.
- **12 December.** Planted-solution and weak-palindrome verification controls were added, exposed as `--planted` and `--weak-pal` on the release binary as well as through `cargo test`, and published as v0.4.0. The search bound and proof log were left unchanged.

From the first GPU measurement on 13 November, 2.34×10^8 nodes per second, to 2.18×10^9 on 10 December, the search became 9.3 times as fast, a gain of 832%. Both of those figures count tree nodes. The 3 November figure counts candidates, so it is not part of that comparison.

## Continuing the search

Copy `run/checkpoint.txt`, `run/proof.txt`, and `run/hit.txt` into the working directory, or pass `--checkpoint`, `--proof`, and `--hit`. Build a release binary and start `palsearch`. On a different machine, answer `n` when asked whether to keep the saved bench. That runs the startup tests again, so palsearch can configure its threads and GPU for the best search speed on that system. The search does not stop on its own. Ctrl+C saves and exits.

## Credits

This search was started because of *The Rest Is Science*, “Is 100 Better Than 101?” (1 November 2026), Michael Stevens and Hannah Fry. The six families come from Rick Regan. The cuts the program runs come from Parikshit Misra, adapting Eshed Schacham. Mudit Atrey's certificate was measured and left off. The program uses Rust, wgpu, the MinGW/LLVM linker for the Windows build, and AMD Radeon GPU Analyzer for shader inspection. It was written with AI coding assistance under Mark Williams's direction.

- *The Rest Is Science*, “Is 100 Better Than 101?” (1 November 2026), Michael Stevens and Hannah Fry. [YouTube](https://www.youtube.com/watch?v=mvUSeUl29d0). The video that led Mark Williams to try. It is not a source of the method.
- Rick Regan, [In Search of Decimal/Binary/Hexadecimal Palindromes](https://www.exploringbinary.com/in-search-of-decimal-binary-hexadecimal-palindromes/) (14 April 2010). How the program started: generate only numbers already palindromic in binary and hex, which fall into six families, then test the decimal. His bounds were families 1 and 3 through 64 hex digits, and families 5, 7, 9, and F through 32. The run of about 60 hours in that article was on an Intel Core Duo.
- Parikshit Misra, [Searching for a palindrome in three number systems](https://blog.perryizgr8.com/projects/maths/2026/11/04/searching-for-a-palindrome-in-three-bases.html) (4 November 2026). Shaped the working search. The outside-in 2-adic suffix test and the 5-adic residue tables are the cuts this program runs, adapting Eshed Schacham's 2022 binary/decimal search. Misra's lattice cut was looked at on 12 November and not added. His published complete bound is 109 hex digits, with the 110-digit leading-5 family left open.
- Mudit Atrey, [Nothing New Below 2^472](https://atrey.app/writeups/palindromes-base-2-10-16) (November 2026). His dual-lattice certificate is in the source as `DualWindow` and is off in this run, for the reason given above. His published bound is nothing below 2^472 except 0, 1, 3, 5, 7, and 9.
- [mtschoen/multibase-palindrome-search](https://github.com/mtschoen/multibase-palindrome-search) was checked against the history of this project. Nothing in the source takes a method from it. That search enumerates bit orbits. This one walks a pruning tree. It is listed here only as another published bound: nothing below 2^255, with the 64-digit families 9 and F left incomplete.
- OEIS [A007632](https://oeis.org/A007632), Numbers that are palindromic in bases 2 and 10. The sequence of known base-2/10 double palindromes; Mudit Atrey's comment there records that no term above 9 below 2^472 is also a palindrome in base 16.

## License

MIT. See [LICENSE](LICENSE).
