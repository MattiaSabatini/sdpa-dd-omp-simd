# Performance

All timings below come from one machine: an Intel Core i7-1065G7 laptop (4 cores / 8 threads,
AVX-512), Ubuntu under WSL2, GCC 9.4, measured on 2026-12-02. Every solver was built from source
with its own default recipe. The problems are SDPLIB instances, bundled in
[`SDPLIB/data/`](../SDPLIB/data/), solved with the bundled [`param.sdpa`](../param.sdpa). Raw rows,
with every run, are in [`bench/repro/results/`](../bench/repro/results/), described in its
[README](../bench/repro/results/README.md).

The clock of a laptop varies with temperature, so every comparison interleaves the builds round by
round and reports medians or minima. To measure on your own machine, use
[`bench/repro/speed_bench.sh`](../bench/repro/speed_bench.sh), which does the same.

## Full solves, 4 threads

Commit 8 (the SIMD code, before the threading [below](#threaded-step-length-eigenvalues)), three
interleaved rounds per solver and problem; median wall time, with the speed-up relative to
sdpa-dd-omp. The AVX2 rows are the same binary run with `SDPA_SIMD=2`, which is what a CPU without
AVX-512 runs. With the bundled `param.sdpa` (`epsilonStar = 1e-30`) these problems stop at
`pFEAS`, so this is a fixed-tolerance comparison:

| Solver | theta2 (m = 498) | truss8 (m = 496) | theta3 (m = 1106) |
|---|---:|---:|---:|
| nakatamaho/sdpa-dd `6eaad8d` | 10.91 s (0.58×) | 15.68 s (0.61×) | 77.41 s (0.86×) |
| sdpa-dd-omp `ba78286` | 6.36 s (1.00×) | 9.63 s (1.00×) | 66.40 s (1.00×) |
| **sdpa-dd-omp-simd**, generic build, AVX2 | **2.45 s (2.60×)** | **4.36 s (2.21×)** | **22.51 s (2.95×)** |
| **sdpa-dd-omp-simd**, generic build, AVX-512 | **2.20 s (2.89×)** | **3.68 s (2.62×)** | **18.71 s (3.55×)** |
| **sdpa-dd-omp-simd**, FMA build, AVX2 | **2.20 s (2.89×)** | **3.83 s (2.51×)** | **19.77 s (3.36×)** |
| **sdpa-dd-omp-simd**, FMA build, AVX-512 | **1.81 s (3.51×)** | **3.24 s (2.97×)** | **14.40 s (4.61×)** |

The gain grows with the size of the Schur complement: `theta3` runs 3.0–4.6× faster.

| Solver | Iterations (3 runs) | Final state |
|---|---|---|
| nakatamaho/sdpa-dd `6eaad8d` | theta2: 60, 52, 55 · truss8: 58, 59, 55 · theta3: 59, 58, 60 | **different on every run**: three different primal objectives per problem |
| sdpa-dd-omp `ba78286` | theta2: 56 · truss8: 59 · theta3: 68 | one digest per problem: `f4ce0681…`, `076da6c8…`, `0f23e701…` |
| **sdpa-dd-omp-simd**, every build and path | the same | **the same digests** |

The original nakatamaho/sdpa-dd is threaded but not reproducible: its threaded runs take a
different path every time, so its wall times are not a like-for-like comparison. Raw rows, with
the full-precision objective of every run:
[`full_solves.tsv`](../bench/repro/results/full_solves.tsv).

## AVX-512 against AVX2

The same binary of commit 8 was run at its default level (AVX-512) and with `SDPA_SIMD=2` (AVX2),
in 5 interleaved rounds of 10 iterations. Median wall time, and the solver's own timers for the
Schur-complement assembly (F3) and the Cholesky factorisation. A ratio above 1 means AVX-512 is
faster; "wins" counts the rounds in which it was:

| Build, problem, threads | Total | F3 assembly | Cholesky | Total wins |
|---|---:|---:|---:|:---:|
| generic, theta2, 1 | 1.30× | 1.33× | 1.52× | 5/5 |
| generic, theta2, 4 | 1.15× | 1.37× | 1.16× | 3/5 |
| generic, truss8, 1 | 1.16× | 1.17× | 1.36× | 5/5 |
| generic, truss8, 4 | 1.13× | 1.23× | 1.17× | 3/5 |
| generic, theta3, 1 | 1.27× | 1.18× | 1.36× | 5/5 |
| generic, theta3, 4 | 1.47× | 1.29× | 1.64× | 5/5 |
| FMA, theta2, 1 | 1.32× | 1.16× | 1.61× | 5/5 |
| FMA, theta2, 4 | 1.22× | 1.16× | 1.50× | 4/5 |
| FMA, truss8, 1 | 1.22× | 1.22× | 1.50× | 5/5 |
| FMA, truss8, 4 | 1.25× | 1.38× | 1.45× | 5/5 |
| FMA, theta3, 1 | 1.51× | 1.34× | 1.58× | 5/5 |
| FMA, theta3, 4 | 1.74× | 1.42× | 1.91× | 5/5 |

The theta2 and truss8 runs at 4 threads take well under a second, so their ratios are the noisiest.
Raw rows: [`avx512_vs_avx2.tsv`](../bench/repro/results/avx512_vs_avx2.tsv).

## Effect of each commit

Every commit was built on its own and run on two SDPLIB problems, 10 iterations, in 4 interleaved
rounds (minimum wall time per cell; speed-up relative to commit 1, which runs the code of
`ba78286`):

| After commit | theta2, 1 thread | theta2, 4 threads | truss8, 1 thread | truss8, 4 threads |
|---|---:|---:|---:|---:|
| 1 digest (= sdpa-dd-omp `ba78286`) | 2.00 s (1.00×) | 1.13 s (1.00×) | 3.15 s (1.00×) | 1.68 s (1.00×) |
| 2 fp-contract fix, QD target flags | 2.10 s (0.95×) | 1.20 s (0.94×) | 3.05 s (1.03×) | 1.67 s (1.01×) |
| 3 ±1 shortcut | 2.01 s (0.99×) | 1.12 s (1.01×) | 2.70 s (1.17×) | 1.65 s (1.02×) |
| 4 AVX2 `Rgemm`/`Rsyrk` | 0.99 s (2.02×) | 0.62 s (1.81×) | 1.85 s (1.70×) | 1.05 s (1.60×) |
| 5 AVX2 `Rtrsm` | 0.82 s (2.43×) | 0.51 s (2.23×) | 1.72 s (1.83×) | 1.01 s (1.66×) |
| 6 four-lane F3 | 0.74 s (2.71×) | 0.46 s (2.47×) | 1.23 s (2.56×) | 0.73 s (2.29×) |
| 7 AVX-512 Cholesky kernels | 0.60 s (3.33×) | 0.42 s (2.66×) | 1.09 s (2.88×) | 0.72 s (2.34×) |
| 8 eight-lane F3 | 0.62 s (3.22×) | 0.44 s (2.54×) | 0.99 s (3.17×) | 0.80 s (2.10×) |
| 8, FMA build | 0.52 s (3.84×) | 0.32 s (3.54×) | 0.88 s (3.56×) | 0.56 s (2.99×) |

Commit 2 leaves the machine code of the default build byte-for-byte identical to commit 1, so its
row shows the measurement noise of these short runs, about ±6%. Commit 3 saves work only for ±1
coefficients; such coefficients dominate dense moment relaxations, which are the case it was
written for. The large, consistent steps are commits 4, 5, 6 and 7; commit 8 helps most where F3
dominates (truss8 at 1 thread), and theta3 shows its effect more clearly in the AVX-512 table
above. The runs were made on 2026-12-02 with builds whose machine instructions are identical to
those of these commits (only symbol names and addresses differ). Raw rows:
[`per_commit.tsv`](../bench/repro/results/per_commit.tsv).

## Threaded step-length eigenvalues

Measured on 2026-12-05, same machine, GCC 9.4, the generic build at its default level (AVX-512).
*Before* is the code documented above, *after* the code with the threading. Four threads, one per
physical core (`taskset -c 0,2,4,6`, `OMP_PLACES={0},{2},{4},{6}`), 15 interleaved rounds, minimum
wall time; the phase times are SDPA's own timers from the output file, minimum over the rounds:

| Problem | SDP blocks | Full solve, before | after | Speed-up | Eigenvalues, before → after | Cholesky, before → after |
|---|---|---:|---:|---:|---:|---:|
| truss5 | 34 blocks | 0.82 s | 0.63 s | **1.29×** | 0.24 → 0.07 s | 0.12 → 0.12 s |
| truss8 | 34 blocks | 4.18 s | 3.77 s | **1.11×** | 0.83 → 0.27 s | 1.03 → 1.03 s |
| mcp124-1 | 1 block | 1.06 s | 0.89 s | **1.19×** | 0.46 → 0.29 s | 0.03 → 0.03 s |
| theta2 | 1 block | 2.57 s | 2.32 s | **1.11×** | 0.44 → 0.29 s | 1.00 → 0.94 s |
| control2 | 2 blocks | 0.23 s | 0.18 s | **1.27×** | 0.04 → 0.02 s | 0.02 → 0.01 s |
| theta3 | 1 block | 18.59 s | 17.97 s | **1.03×** | 0.93 → 0.59 s | 12.19 → 12.08 s |

The eigenvalues gain most where there are many blocks to share out (`truss5`, `truss8`); with one
block only the primal and the dual side run side by side. The Cholesky phase, whose code did not
change, stays within the noise. Raw rows:
[`threading/phases.tsv`](../bench/repro/results/threading/phases.tsv).

## Register tiles in the Cholesky update

The trailing update of the blocked Cholesky (`Rgemm_NT_omp`) used to run one column at a time:
for every column and every `l`, one dd axpy over the whole column, which reads and writes the
column again for each `l`. It now keeps a tile of 4 rows × 4 columns in AVX2 registers for the
whole `l` loop, with the rows of `A` packed once per tile. Each element still receives the same
operations in the same order, so the results do not change; `SDPA_GEMM_TILES=0` turns the tiles
off. An AVX-512 tile of 8 rows was also tried and was slower than the AVX2 tile on this laptop,
whose AVX-512 runs on one fused unit at a lower clock.

On the update sequence of a Cholesky factorisation of order 3687 (block 64, 4 threads), the tiles
take 4.97 s against 7.15 s for the AVX-512 axpy: 1.44×. Full solves, measured on 2026-12-06 with
the generic build at its default level (AVX-512), the same binary with `SDPA_GEMM_TILES=0`
(*before*) and without it (*after*), four threads (`taskset -c 0,2,4,6`), runs interleaved in the
order before, after, after, before, two rounds, minimum wall time and SDPA's own phase timers:

| Problem | Full solve, before | after | Speed-up | Cholesky, before → after |
|---|---:|---:|---:|---:|
| theta2 (m = 498) | 2.67 s | 2.65 s | 1.01× | 1.10 → 1.10 s |
| theta3 (m = 1106) | 17.57 s | 16.72 s | **1.05×** | 11.92 → 11.36 s |
| theta4 (m = 1949) | 73.61 s | 69.64 s | **1.06×** | 61.24 → 56.79 s |

The gain grows with the order of the Schur matrix; at m = 498 the update is too short to show it.
The timings of single runs varied by up to 2× on this laptop, so only the minima are compared.
Raw rows: [`tiles/phases.tsv`](../bench/repro/results/tiles/phases.tsv).

## Where the gain comes from, and where it stops

- The changes target the two regions that dominate dense problems: the Schur-complement
  assembly (formula F3) and the dense Cholesky factorisation. Sparse-route problems were
  checked for identical results (`crossblock`) but not benchmarked.
- At 4 threads on this laptop the dense Cholesky is limited by memory and synchronisation, so
  the kernels gain most at low thread counts and on the largest problem.
- Running more threads than physical cores was 2–3× slower here; set `OMP_NUM_THREADS` to the
  number of physical cores.
