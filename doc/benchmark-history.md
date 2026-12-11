# NPA benchmarks and per-change tests

These measurements compare specific revisions. They are not cumulative speedups over upstream. For the historical upstream comparison, see [Performance](performance.md#full-solves-4-threads).

### Additional gains on the i9-13900K workstation (2026-12-11)

Compared with `ea5ab87`, the solver groups independent SIMD F3 entries by sparse
length, packs Cholesky update coefficients in four-column panels, and uses the
existing double-double SIMD subtraction kernel in forward substitution. Each
output element accumulates its terms in the same order as before.

On a 763-variable NPA instance (blocks `-40, 83`), both builds reached
`pdOPT` in 35 iterations with final-state digest `4f603b2b99054436`.
Times below are solver process wall times with the SDP input already generated.

| OpenMP threads | Baseline `ea5ab87` | Updated solver | Time saved |
|---:|---:|---:|---:|
| 1 | 2.823 s | 2.614 s | 7.4% |
| 4 | 0.934 s | 0.867 s | 7.2% |
| 8 | 0.613 s | 0.569 s | 7.2% |
| 16 | 0.732 s | 0.700 s | 4.5% |

Both binaries used GCC 9.4 and the FMA build on an Intel Core i9-13900K.
Each cell is the median of four alternating pairs after one warm-up pair.
Runs used one thread per performance core up to eight, adding eight efficiency
cores for the 16-thread measurement. Eight threads gave the shortest NPA time.

Across 15 inputs (the 13 reproducibility cases, NPA and `theta3`) and four
thread counts, all 60 comparisons matched on final-state digest, iteration
count, phase, printed objectives and feasibility errors. Speed varied by input:
at one thread, 10 cases had a lower median and five had a higher median
(0.24–0.42% slower). Four pairs give limited resolution for these small
differences. See the [complete timing table](../bench/repro/results/qrng-scaling.tsv)
for both medians and the number of pairs won by the updated solver.

### Partial row tiles in the Cholesky update

The tiled AVX2 update now handles its final one to three rows in the same
OpenMP loop as full tiles. Unused lanes repeat a valid row; only real rows
are written back. The per-element reduction order is unchanged.

On the i9-13900K ( GCC 9.4, FMA, pinned P-cores), the 763-variable NPA
solve took the following median wall times against `d9543dd`. Five
alternating pairs followed one warm-up pair; times exclude model generation.

| Threads | Previous | Row-tail update | Time saved |
|---:|---:|---:|---:|
| 1 | 2.613 s | 2.551 s | 2.4% |
| 2 | 1.463 s | 1.412 s | 3.5% |
| 4 | 0.862 s | 0.837 s | 2.9% |
| 8 | 0.563 s | 0.534 s | 5.3% |

Both binaries reached `pdOPT` in 35 iterations, with identical objectives,
feasibility errors and final-state digest `4f603b2b99054436`. The updated
binary won all 20 pairs. At eight threads the six-iteration theta3 and theta4
runs took 5.3% and 4.7% less time. On arch0, control4 and gpp100 differences
were small and not consistently favourable. See the [complete paired
medians](../bench/repro/results/qrng-row-tail.tsv); negative changes mean less
time. All 13 reproducibility fixtures matched their reference digests. The
new kernel regression checks both DD words and column padding.
