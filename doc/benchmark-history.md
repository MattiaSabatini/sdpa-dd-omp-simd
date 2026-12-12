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

### Four-column DD backward substitution

The AVX2/FMA kernel updates four column sums in a transposed lower-triangular
solve (`Rtrsv`). Each lane processes the same terms in descending order as
the scalar loop. Terms within a group and the diagonal divisions remain
scalar. The original loop remains in use for sizes below 64, non-unit
strides, and when SIMD is disabled or unavailable.

Against `35e6655` on the 763-variable NPA instance, using GCC 9.4 and the
FMA build on an i9-13900K, the following process wall times exclude model
generation. Threads were pinned to separate performance cores. Eight
alternating pairs followed one warm-up pair; the new kernel won all pairs.

| Threads | Previous median | Updated median | Median paired saving |
|---:|---:|---:|---:|
| 1 | 2.560 s | 2.526 s | 1.4% |
| 2 | 1.423 s | 1.386 s | 2.5% |
| 4 | 0.836 s | 0.794 s | 5.5% |
| 8 | 0.538 s | 0.496 s | 8.0% |

Both builds reached `pdOPT` in 35 iterations with identical objectives,
feasibility errors and final-state digest `4f603b2b99054436`. Six-iteration
SDPLIB checks also matched numerically. At eight threads, paired savings
ranged from 0.5% on `arch0` to 8.9% on `theta3`. At one thread, runs can
be sensitive to launch order: 48 paired retests with balanced blocks and
a 100 ms delay per invocation showed no measurable change for `control4`
or `gpp100` (median paired changes of -0.13% and +0.07% in time).
The scalar-reference regression checks both DD words across 192 cases.
