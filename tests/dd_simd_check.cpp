/* dd_simd_check.cpp -- the dd_simd kernels against QD's scalar dd_real statements, bit
   for bit.  A test, not part of the solver build.

   Copyright (c) 2026 Mattia Sabatini.  Offered under the GNU General Public License version 3
   or later; see LICENSE. */
/* NEW FILE (GPLv3 or later), 2026-12-02, sdpa-dd-omp-simd: no upstream file corresponds to it.

   Build (after make, against the bundled QD the solver uses):
     g++ -O2 -ffp-contract=off -I mplapack -I external/i/QD/include tests/dd_simd_check.cpp \
         -L external/i/QD/lib -lqd -o dd_simd_check
   -ffp-contract=off matters: the scalar statements below are the reference, and a compiler
   that targets FMA by default would otherwise fuse them.

   Run it once per SIMD path: as is (the widest the CPU has), SDPA_SIMD=2 (AVX2), SDPA_SIMD=0.
   Each of axpy, axmy and scale runs on vectors of every length 0..49 (the
   vector loops and every scalar tail), from operands drawn to reach the corner cases of QD's
   sloppy dd_real arithmetic: zero components, signed zeros, sums that cancel exactly, small
   integers, mixed magnitudes, infinities and NaN.  The output must equal the scalar loop's
   in every bit, with one exception: IEEE 754 does not fix which NaN an operation on two NaNs
   returns, so any NaN matches any NaN.  The 4 x nr register tile of Rgemm_NT_omp (added
   2026-12-06) is compared the same way with the scalar statement it replaces, on every
   k in 1..40 and nr in 1..4, with zero entries of B skipped.  A self-test first proves that
   a one-ulp change in the low component is detected.  Exit status 0 only if every case
   agrees. */
#include <qd/dd_real.h>
#include "dd_simd.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937_64 rng(20261203);
static double U() { return std::uniform_real_distribution<double>(-1.0, 1.0)(rng); }
static int I(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static dd_real draw() {
    switch (I(0, 10)) {
    case 0: return dd_real(0.0);
    case 1: return dd_real(-0.0, -0.0);
    case 2: return dd_real((double)I(-9, 9));                               // low component zero
    case 3: return dd_real(U()) / dd_real((double)I(1, 9));                  // full double-double
    case 4: return sqrt(dd_real(std::fabs(U()) + 0.1)) * std::ldexp(1.0, I(-40, 40));
    case 5: return dd_real(U(), U() * 1e-17);
    case 6: return dd_real(std::ldexp(1.0, I(-5, 5)), std::ldexp(-1.0, I(-60, -54)));
    case 7: return dd_real(U()) + dd_real(U()) * 1e-20;
    case 8: return dd_real(U(), -0.0);
    case 9: return I(0, 40) == 0 ? dd_real(I(0, 1) ? HUGE_VAL : -HUGE_VAL) : dd_real(U() * 3.0);
    default: return I(0, 60) == 0 ? dd_real(std::nan(""), 0.0) : dd_real(U()) * dd_real(U());
    }
}

static long cases = 0, failures = 0;
static bool quiet = false;

static bool same(const dd_real &a, const dd_real &b) {
    for (int c = 0; c < 2; ++c) {
        if (std::isnan(a.x[c]) && std::isnan(b.x[c])) continue;
        if (std::memcmp(&a.x[c], &b.x[c], sizeof(double)) != 0) return false;
    }
    return true;
}

static void check(const char *what, long m, const std::vector<dd_real> &got, const std::vector<dd_real> &want) {
    ++cases;
    for (long i = 0; i < m; i++) {
        if (same(got[i], want[i])) continue;
        if (++failures <= 10 && !quiet)
            std::fprintf(stderr, "DIFF %s m=%ld i=%ld: kernel (%a %a) scalar (%a %a)\n", what, m, i,
                         got[i].x[0], got[i].x[1], want[i].x[0], want[i].x[1]);
        return;
    }
}

int main() {
    // Self-test: the comparison must see a one-ulp change in the low component.
    {
        std::vector<dd_real> a(1, dd_real(1.0, 1e-17)), b = a;
        b[0].x[1] = std::nextafter(b[0].x[1], 1.0);
        const long before = failures;
        quiet = true;
        check("self-test", 1, a, b);
        quiet = false;
        if (failures != before + 1) { std::fprintf(stderr, "FAIL: self-test not detected\n"); return 1; }
        failures = before;
        cases = 0;
        std::printf("self-test: a one-ulp change in the low component is detected\n");
    }
#if DD_SIMD_HAVE_AVX2
    const int level = dd_simd::level();
#else
    const int level = 0;
#endif
    std::printf("SIMD level %d\n", level);
    if (level == 0) std::printf("note: no SIMD path on this machine/build; the scalar loops are compared with themselves\n");

    for (int rep = 0; rep < 20000; ++rep) {
        const long m = rep % 50;
        std::vector<dd_real> A(m), C(m);
        for (long i = 0; i < m; i++) { A[i] = draw(); C[i] = draw(); }
        const dd_real temp = draw();
        // C + temp*A cancels when C = -(temp*A)
        for (long i = 0; i < m; i++)
            if (I(0, 7) == 0) C[i] = -(temp * A[i]);

        std::vector<dd_real> got = C, want = C;
        dd_simd::axpy(m, temp, A.data(), got.data());
        for (long i = 0; i < m; i++) want[i] += temp * A[i];
        check("axpy", m, got, want);

        // B - temp*X cancels when B = temp*X
        for (long i = 0; i < m; i++)
            if (I(0, 7) == 0) C[i] = temp * A[i];
        got = C; want = C;
        dd_simd::axmy(m, temp, A.data(), got.data());
        for (long i = 0; i < m; i++) want[i] = want[i] - temp * A[i];
        check("axmy", m, got, want);

        got = C; want = C;
        dd_simd::scale(m, temp, got.data());
        for (long i = 0; i < m; i++) want[i] = temp * want[i];
        check("scale", m, got, want);
    }
#if DD_SIMD_HAVE_AVX2
    // Added 2026-12-06: the 4 x nr register tile of Rgemm_NT_omp against the scalar statement
    // C[i + c*ldc] += t(l, c) * A(i, l) for l = 0, 1, ..., k-1, skipping the zero entries of B.
    if (level >= 2) {
        for (int rep = 0; rep < 4000; ++rep) {
            const long k = 1 + rep % 40, ldc = 4 + I(0, 3), ldt = 4 + I(0, 2);
            const int nr = 1 + rep % 4;
            std::vector<dd_real> A(4 * k), C(ldc * 4);
            std::vector<double> Ap(8 * k), T(2 * ldt * k);
            std::vector<unsigned char> M(ldt * k);
            for (long l = 0; l < k; l++) {
                for (int r = 0; r < 4; r++) {
                    A[r + 4 * l] = draw();
                    Ap[8 * l + r] = A[r + 4 * l].x[0];
                    Ap[8 * l + 4 + r] = A[r + 4 * l].x[1];
                }
                for (long c = 0; c < ldt; c++) {
                    const dd_real t = draw();
                    M[c + l * ldt] = I(0, 4) != 0;
                    T[2 * (c + l * ldt)] = t.x[0];
                    T[2 * (c + l * ldt) + 1] = t.x[1];
                }
            }
            for (auto &x : C) x = draw();
            std::vector<dd_real> got = C, want = C;
            dd_simd::gemm_nt_tile_avx2(k, Ap.data(), T.data(), M.data(), ldt, got.data(), ldc, nr);
            for (int c = 0; c < nr; c++)
                for (long l = 0; l < k; l++)
                    if (M[c + l * ldt])
                        for (int r = 0; r < 4; r++)
                            want[r + c * ldc] += dd_real(T[2 * (c + l * ldt)], T[2 * (c + l * ldt) + 1]) * A[r + 4 * l];
            check("gemm_nt_tile", ldc * 4, got, want);
        }
    }
#endif
    std::printf("%ld cases, %ld different\n", cases, failures);
    return failures != 0;
}
