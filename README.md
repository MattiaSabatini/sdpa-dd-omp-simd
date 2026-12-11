# sdpa-dd-omp-simd

A faster build of the double-double SDP solver **sdpa-dd**. It returns the same results as
[sdpa-dd-omp](https://github.com/Canonical111/sdpa-dd-omp), the reproducible OpenMP fork it is
built on: every final iterate is identical, at any thread count. sdpa-dd-omp, in turn, gives
the same optimal values as the original [nakatamaho/sdpa-dd](https://github.com/nakatamaho/sdpa-dd),
but not identical iterates: the original's threaded runs change from run to run in the last
digits.

On full solves of SDPLIB problems it is **2.2–3.0×** faster than sdpa-dd-omp on CPUs with AVX2
and **2.6–3.6×** on CPUs with AVX-512, and up to **4.6×** with the FMA build. The gain grows with
problem size.

The speed comes from SIMD (AVX2 and AVX-512) kernels for the two regions that dominate dense
problems: the Schur-complement assembly (formula F3) and the dense Cholesky factorisation. Each
vector lane repeats QD's scalar double-double operations on its own element, so no rounding
changes. Dense moment relaxations, whose constraint coefficients are almost all ±1, gain the
most.

The sibling repositories [sdpa-qd-omp-simd](https://github.com/MattiaSabatini/sdpa-qd-omp-simd)
and [sdpa-gmp-omp-inline](https://github.com/MattiaSabatini/sdpa-gmp-omp-inline) do the same for
the quad-double and the arbitrary-precision (GMP) solvers. The quad-double one uses SIMD
kernels, as this one does; the GMP one cannot, because GMP numbers have no fixed size, so it
inlines GMP's arithmetic instead.

[sdpa-dd-omp-simd-cuda](https://github.com/MattiaSabatini/sdpa-dd-omp-simd-cuda) is this solver
with optional support for NVIDIA GPUs: the dense Cholesky factorisations can be shared between
the CPU and the GPU, which is used only when it measures at least as fast as the CPU. On the one
GPU tested so far, a laptop GeForce MX350, it gave no clear gain.

## Lineage

| | Repository | What it adds |
|---|---|---|
| 1 | [nakatamaho/sdpa-dd](https://github.com/nakatamaho/sdpa-dd) `6eaad8d` | SDPA in double-double arithmetic (QD library, ~32 significant digits) |
| 2 | [Canonical111/sdpa-dd-omp](https://github.com/Canonical111/sdpa-dd-omp) `ba78286` | Threads the dominant regions with results independent of the thread count; input, exit-status and robustness fixes. Its documentation is kept unchanged in [README.sdpa-dd-omp.md](README.sdpa-dd-omp.md), [INSTALL.md](INSTALL.md), [BENCHMARKS.md](BENCHMARKS.md) and [doc/technical.pdf](doc/technical.pdf). |
| 3 | **this repository** | The SIMD kernels and the other changes below |

## Installation

### Requirements

| Component | Debian/Ubuntu package | Tested versions | Notes |
|---|---|---|---|
| GCC (C and C++, with OpenMP) and GNU make | `build-essential` | GCC 9.4, 13.3 and 15.2 (15.2 on Ubuntu 26.04, CI); make 4.2.1 | Clang builds it too; the results were checked with GCC only |
| Autotools: autoconf, automake, libtool | `autoconf automake libtool` | autoconf 2.69, automake 1.16.1, libtool 2.4.6 (Ubuntu 20.04); Ubuntu 26.04's (CI) | This repository ships no `configure`; `autoreconf -fi` generates it |
| QD 2.3.23 | bundled | — | Built automatically by `configure` |
| SPOOLES 2.2 | bundled | — | Built automatically |
| xz, Python 3 (optional) | `xz-utils`, `python3` | xz 5.2.4, Python 3.8 | Only for the [reproducibility check](#reproducibility) |

### Quick install (Debian/Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y build-essential autoconf automake libtool
git clone https://github.com/MattiaSabatini/sdpa-dd-omp-simd.git
cd sdpa-dd-omp-simd
bash .claude/skills/install-sdpa-omp/scripts/install.sh
```

The script checks that every tool is there, runs `autoreconf`, configures with OpenMP, builds,
solves `example1` and checks that the OpenMP runtime is linked. It ends with `DONE`, or with
`FATAL` and the log of the step that failed. It makes the generic build described below; the
binary is `./sdpa_dd`. Options: `--prefix DIR` also copies it to `DIR/bin`; `--serial` builds
without OpenMP.

### The same build by hand

Generic binary, for any machine sdpa-dd-omp supports. On x86-64 it picks the AVX-512 or AVX2
kernels at run time when the CPU has them:

```bash
autoreconf -fi
./configure --enable-openmp=yes --enable-fp-contract=off
make -j"$(nproc)"
```

- `autoreconf -fi` generates `configure`. Run it again after every `git pull`.
- `--enable-openmp=yes` builds the threaded solver.
- `--enable-fp-contract=off` (already the default here) stops the compiler from fusing
  multiplications and additions in the double-double code. Some compilers do that by default
  (GCC 15 on Ubuntu 26.04 targets x86-64-v3); with `=fast` or `=default` the results would
  depend on the compiler.
- `make -j"$(nproc)"` compiles on all cores. It has nothing to do with the number of threads
  the solver uses (see [Usage](#usage)).

Fastest build: **x86-64 with FMA only** (Intel Haswell 2013+, AMD Piledriver 2012+). On a CPU
without FMA it stops with an illegal-instruction error; it never gives a different answer. On
aarch64 use the generic build, which already uses FMA there.

```bash
autoreconf -fi
./configure --enable-openmp=yes --enable-fp-contract=off --enable-qd-fma=gnu \
            CXXFLAGS="-g -O2 -mfma" CFLAGS="-g -O2 -mfma"
make -j"$(nproc)"
```

`--enable-qd-fma=gnu` and `-mfma` let the bundled QD and the solver use the CPU's FMA
instruction where QD's algorithms call for one. If you override `CXXFLAGS` or `CFLAGS` in other
ways, see [custom compiler flags](doc/verification.md#custom-compiler-flags).

### Check the installation

```bash
./sdpa_dd -ds example1.dat-s -o example1.out -p param.sdpa
grep -E 'phase.value|objValPrimal' example1.out     # pdOPT and -4.1899999999999999e+01
ldd sdpa_dd | grep gomp                             # a libgomp line: OpenMP is linked
nm -C sdpa_dd | grep -c 'dd_simd::.*avx2'           # more than 0: the SIMD kernels are compiled in
```

If the last line prints 0, the build runs the scalar loops: the same results, without the
speed-up. Whether the CPU can use the kernels is decided at run time. To check that the results
are identical, see [Reproducibility](#reproducibility).

### macOS and other notes

- **macOS:** `brew install gcc autoconf automake libtool`, then the same script; it uses
  Homebrew's GCC, because Apple clang has no OpenMP. The script was verified on Apple Silicon
  for sdpa-dd-omp; the changes of this repository have not been run on macOS. The SIMD kernels
  are x86-64 only, so Apple Silicon runs the scalar loops.
- [INSTALL.md](INSTALL.md) is sdpa-dd-omp's installation guide, kept unchanged, with
  troubleshooting and the choice of thread count. Its "short version" clones sdpa-dd-omp: to
  install this repository, clone it as above; the rest applies as written.

## Usage

```bash
OMP_NUM_THREADS=4 ./sdpa_dd -ds problem.dat-s -o problem.out -p param.sdpa
```

Input, output and parameter files are as for sdpa-dd-omp. Set `OMP_NUM_THREADS` to the number of physical
cores; more threads were slower in our tests. Optional environment variables:

| Variable | Effect |
|---|---|
| `SDPA_SIMD=0` | Use the original scalar loops (same results, slower) |
| `SDPA_SIMD=2` | Use AVX2 at most, even on an AVX-512 CPU |
| `SDPA_GEMM_TILES=0` | Compute the Cholesky trailing update one column at a time, without register tiles (same results, slower) |
| `SDPA_STATE_DIGEST=1` | Print a 64-bit hash of every bit of the final iterate, to compare runs and builds |
| `SDPA_F3_CHECK=1` | Recompute every SIMD-computed F3 entry with the scalar code and abort on any difference (slow; for testing) |

## Changes

On top of sdpa-dd-omp `ba78286`; the source explains, next to each change, why it cannot alter a
result:

- `SDPA_STATE_DIGEST` and a reproducibility battery in [`bench/repro/`](bench/repro/).
- Bug fix: keep `-ffp-contract=off` when flags are overridden at make time; configure passes
  target flags such as `-mfma` to the bundled QD.
- Exact shortcut in `calF3` for ±1 constraint coefficients.
- AVX2 kernel for the double-double axpy in the Cholesky updates (`Rgemm`, `Rsyrk`).
- AVX2 kernels for the Cholesky panel solve (`Rtrsm`).
- Dense F3 Schur-complement entries computed four at a time with AVX2.
- AVX-512 versions of the Cholesky kernels.
- Dense F3 entries computed eight at a time with AVX-512.
- Step-length eigenvalues computed on several threads, one (side, block) pair per thread.
- Cholesky trailing update (`Rgemm`) computed by register tiles of 4 rows × 4 columns with AVX2.

The last two items are new in `v7.1.3-omp.4-simd.2` (2026-12-06); the others were in
`v7.1.3-omp.4-simd.1` (2026-12-03).

All SIMD code is chosen at run time, so one binary runs on any x86-64 CPU. The accumulation
order is exactly that of sdpa-dd-omp; the parts threaded beyond it never split a sum.

## Results

### Additional gains on the QRNG workstation (2026-12-11)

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
differences. See the [complete timing table](bench/repro/results/qrng-scaling.tsv)
for both medians and the number of pairs won by the updated solver.

### Partial row tiles in the Cholesky update

The tiled AVX2 update now handles its final one to three rows in the same
OpenMP loop as full tiles. Unused lanes repeat a valid row; only real rows
are written back. The per-element reduction order is unchanged.

On QRNG (i9-13900K, GCC 9.4, FMA, pinned P-cores), the 763-variable NPA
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
medians](bench/repro/results/qrng-row-tail.tsv); negative changes mean less
time. All 13 reproducibility fixtures matched their reference digests. The
new kernel regression checks both DD words and column padding.

### Earlier SDPLIB benchmarks

Full solves at 4 threads, median of 3 interleaved runs, Intel Core i7-1065G7 (AVX-512). The AVX2
rows are the same binary with `SDPA_SIMD=2`, which is what a CPU without AVX-512 runs:

| Solver | theta2 (m = 498) | truss8 (m = 496) | theta3 (m = 1106) |
|---|---:|---:|---:|
| nakatamaho/sdpa-dd `6eaad8d` | 10.91 s | 15.68 s | 77.41 s |
| sdpa-dd-omp `ba78286` | 6.36 s | 9.63 s | 66.40 s |
| **sdpa-dd-omp-simd**, generic build, AVX2 | **2.45 s (2.60×)** | **4.36 s (2.21×)** | **22.51 s (2.95×)** |
| **sdpa-dd-omp-simd**, generic build, AVX-512 | **2.20 s (2.89×)** | **3.68 s (2.62×)** | **18.71 s (3.55×)** |
| **sdpa-dd-omp-simd**, FMA build, AVX-512 | **1.81 s (3.51×)** | **3.24 s (2.97×)** | **14.40 s (4.61×)** |

Speed-ups are relative to sdpa-dd-omp. nakatamaho/sdpa-dd is not reproducible when threaded: its
iteration count and final objective change from run to run. Details, the FMA build with AVX2, the
effect of each commit and the AVX-512 measurements: [doc/performance.md](doc/performance.md).

The table was measured before the step-length eigenvalues were threaded; that change gains a
further 1.03–1.29× on full solves at 4 threads
([measurements](doc/performance.md#threaded-step-length-eigenvalues)). The register tiles in the
Cholesky update gain another 1.05–1.06× on theta3 and theta4
([measurements](doc/performance.md#register-tiles-in-the-cholesky-update)).

## Reproducibility

On 13 problems (11 from SDPLIB plus two fixtures), at 1, 2 and 4 threads with repeated runs, the
generic build on every SIMD path (scalar, AVX2, AVX-512) and the FMA build on AVX2 and AVX-512
give the same final-state digest as sdpa-dd-omp `ba78286`. `SDPA_F3_CHECK` compared the 80.2 million
SIMD-computed F3 entries of 11 SDPLIB problems with the scalar code, at both vector widths: no
difference. To check a build on your own machine:

```bash
bench/repro/repro_check.sh ./sdpa_dd mine.tsv
python3 bench/repro/compare_digests.py bench/repro/results/ref.tsv mine.tsv
```

When you report results, record the commit of this repository and the build (generic or FMA).
Because the results are the same, a run can be reproduced with either build, and with
sdpa-dd-omp itself.

Why each change leaves the results unchanged, the full tables, platform support and limits:
[doc/verification.md](doc/verification.md).

## Licence

This is free software, distributed under the GNU General Public License, version 3 or (at your
option) any later version ([LICENSE](LICENSE)). It comes with **no warranty**; see the licence
texts.

| Component | Licence | Where |
|---|---|---|
| Files added by this repository: `sdpa_f3simd.inc`, `mplapack/dd_simd.h`, `tests/dd_simd_check.cpp`, `bench/repro/` | GNU GPL, version 3 or (at your option) any later version | [LICENSE](LICENSE) and each file's header |
| SDPA sources (`sdpa_*.cpp/.h`) and the other scripts in `bench/` and `tests/` | GNU GPL, version 2 or (at your option) any later version, which allows distribution under version 3 | [COPYING](COPYING) (text of version 2) and each file's header |
| MPLAPACK (`mplapack/`) | 2-clause BSD | each file's header |
| QD 2.3.23 (bundled source archive, built at configure time) | BSD-LBNL | `COPYING` inside `external/qd/download/qd-2.3.23.tar.gz` |
| SPOOLES 2.2 (bundled source archive) | public domain | inside `external/spooles/download/` |
| SDPLIB test problems (`SDPLIB/`): test data only, not linked into the solver | GNU GPL version 3 | [SDPLIB/LICENSE](SDPLIB/LICENSE) |

As GPLv2 §2(a) requires, every source file changed here carries a dated notice naming its own
licence; sdpa-dd-omp's checker (`bash .github/check_notices.sh .`) enforces this in CI. Copyright
in the original code stays with the SDPA Project, Maho Nakata and the sdpa-dd-omp authors.
Changes to existing files are contributed under the licence of the file they are in.
