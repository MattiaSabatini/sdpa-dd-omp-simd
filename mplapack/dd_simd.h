/* -------------------------------------------------------------

This file is part of sdpa-dd-omp-simd.
Copyright (C) 2026 Mattia Sabatini

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

------------------------------------------------------------- */
/* NEW FILE (GPLv3 or later), 2026-11-30, sdpa-dd-omp-simd: no upstream file corresponds to
   it.

   AVX2 version of the dd_real "axpy" statement

        C[i] += temp * A[i]          for i in [0, m)

   that forms the innermost loop of Rgemm_NN/NT and Rsyrk (lower, no transpose), i.e. the
   update kernels of the blocked Cholesky.

   SAME RESULTS.  Every lane executes exactly the IEEE binary64 operations, in the same
   order, that the bundled QD 2.3.23 executes for the scalar statement under this project's
   configuration (QD_SLOPPY_MUL, no QD_IEEE_ADD, -ffp-contract=off):

     dd_real * dd_real (sloppy):   p1 = two_prod(a0, b0, p2)
                                   p2 += (a0*b1 + a1*b0)       two roundings, then one add
                                   p1 = quick_two_sum(p1, p2, p2)
     dd_real += dd_real (sloppy):  s = two_sum(x0, a0, e); e += x1; e += a1;
                                   x0 = quick_two_sum(s, e, x1)

   The only substitution is inside two_prod: QD computes the product error with Dekker's
   split, this kernel with one fused multiply-subtract.  Both return the EXACT error of the
   binary64 product (Dekker: Shewchuk 1997, Thm. 18; FMA: by definition), so the bits are
   identical for every product that neither overflows nor underflows into the subnormal range
   -- the same argument this project already relies on for its aarch64 QD_FMS build.
   Nothing else is fused: the cross terms use separate multiplies and an add.

   DISPATCH.  The kernel is compiled for AVX2+FMA with a function target attribute and chosen
   at run time, so the binary stays generic x86-64.  SDPA_SIMD=0 forces the original scalar
   loop; comparing SDPA_STATE_DIGEST with and without it on one machine checks the claim.

   OUT OF LINE.  The kernel entry points are noinline.  When the default target already has
   AVX2/FMA (GCC 15 on Ubuntu targets x86-64-v3) the compiler may otherwise inline them into
   their callers; the code is the same, but the intended fmsub then sits under the caller's
   symbol, where the CI contraction guard cannot tell it from an unwanted fusion.  Keeping them
   separate keeps every kernel instruction attributable to the kernel. */
#ifndef DD_SIMD_H
#define DD_SIMD_H

#include <cstdlib>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(SDPA_NO_SIMD)
#define DD_SIMD_HAVE_AVX2 1
#include <immintrin.h>
#endif

namespace dd_simd {

#if DD_SIMD_HAVE_AVX2
/* Run-time SIMD level: 0 = scalar, 2 = AVX2+FMA, 5 = AVX-512F (added 2026-12-02).
   SDPA_SIMD=0 forces the scalar loops, SDPA_SIMD=2 caps the level at AVX2, so one machine
   can run all three paths and compare their SDPA_STATE_DIGEST. */
__attribute__((unused)) static inline int level() {
    static int state = -1;          // benign race: every thread computes the same value
    if (state < 0) {
        const char *e = getenv("SDPA_SIMD");
        __builtin_cpu_init();
        int l = 0;
        if (!(e != NULL && e[0] == '0') && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            l = 2;
            if (!(e != NULL && e[0] == '2') && __builtin_cpu_supports("avx512f"))
                l = 5;
        }
        state = l;
    }
    return state;
}
__attribute__((unused)) static inline bool enabled() { return level() >= 2; }
__attribute__((unused)) static inline bool enabled512() { return level() >= 5; }

__attribute__((target("avx2,fma"), optimize("fp-contract=off"), unused, noinline)) static void axpy_avx2(long m, const dd_real &temp, const dd_real *A, dd_real *C) {
    const __m256d th = _mm256_set1_pd(temp.x[0]);
    const __m256d tl = _mm256_set1_pd(temp.x[1]);
    long i = 0;
    for (; i + 3 < m; i += 4) {
        // load 4 dd_real (hi,lo interleaved) and deinterleave into hi / lo vectors
        const double *pa = A[i].x;
        const __m256d a01 = _mm256_loadu_pd(pa), a23 = _mm256_loadu_pd(pa + 4);
        const __m256d ah = _mm256_permute4x64_pd(_mm256_unpacklo_pd(a01, a23), 0xd8);
        const __m256d al = _mm256_permute4x64_pd(_mm256_unpackhi_pd(a01, a23), 0xd8);
        double *pc = C[i].x;
        const __m256d c01 = _mm256_loadu_pd(pc), c23 = _mm256_loadu_pd(pc + 4);
        const __m256d ch = _mm256_permute4x64_pd(_mm256_unpacklo_pd(c01, c23), 0xd8);
        const __m256d cl = _mm256_permute4x64_pd(_mm256_unpackhi_pd(c01, c23), 0xd8);

        // P = temp * A[i]   (QD sloppy dd*dd; a = temp, b = A[i])
        __m256d p1 = _mm256_mul_pd(th, ah);
        __m256d p2 = _mm256_fmsub_pd(th, ah, p1);                       // exact err of th*ah
        const __m256d cross = _mm256_add_pd(_mm256_mul_pd(th, al),       // a0*b1
                                            _mm256_mul_pd(tl, ah));      // + a1*b0
        p2 = _mm256_add_pd(p2, cross);
        __m256d s = _mm256_add_pd(p1, p2);                              // quick_two_sum
        p2 = _mm256_sub_pd(p2, _mm256_sub_pd(s, p1));
        p1 = s;

        // C += P   (QD sloppy +=; x = C, a = P)
        const __m256d s1 = _mm256_add_pd(ch, p1);                       // two_sum(x0, a0)
        const __m256d bb = _mm256_sub_pd(s1, ch);
        __m256d e = _mm256_add_pd(_mm256_sub_pd(ch, _mm256_sub_pd(s1, bb)), _mm256_sub_pd(p1, bb));
        e = _mm256_add_pd(e, cl);                                       // e += x1
        e = _mm256_add_pd(e, p2);                                       // e += a1
        const __m256d rh = _mm256_add_pd(s1, e);                        // quick_two_sum
        const __m256d rl = _mm256_sub_pd(e, _mm256_sub_pd(rh, s1));

        // re-interleave and store
        const __m256d lo_pair = _mm256_unpacklo_pd(rh, rl), hi_pair = _mm256_unpackhi_pd(rh, rl);
        _mm256_storeu_pd(pc, _mm256_permute2f128_pd(lo_pair, hi_pair, 0x20));
        _mm256_storeu_pd(pc + 4, _mm256_permute2f128_pd(lo_pair, hi_pair, 0x31));
    }
    for (; i < m; i++)
        C[i] += temp * A[i];
}

/* Added 2026-12-02: the two inner statements of Rtrsm's Right/Lower/Transpose branch (the
   panel solve of the lower blocked Cholesky):

        B[i] = B[i] - temp * X[i]      dd_real * dd_real (sloppy, as above), then
                                       dd_real - dd_real (sloppy, no QD_IEEE_ADD):
                                         s = two_diff(a0, b0, e); e += a1; e -= b1;
                                         s = quick_two_sum(s, e, e)
                                       with two_diff(a, b): s = a - b; bb = s - a;
                                         e = (a - (s - bb)) - (b + bb)
        B[i] = temp * B[i]             dd_real * dd_real (sloppy, as above)

   Same lane-by-lane transcription and the same single substitution (exact two_prod error by
   fmsub) as axpy_avx2. */
__attribute__((target("avx2,fma"), optimize("fp-contract=off"), unused, noinline)) static void axmy_avx2(long m, const dd_real &temp, const dd_real *X, dd_real *B) {
    const __m256d th = _mm256_set1_pd(temp.x[0]);
    const __m256d tl = _mm256_set1_pd(temp.x[1]);
    long i = 0;
    for (; i + 3 < m; i += 4) {
        const double *px = X[i].x;
        const __m256d x01 = _mm256_loadu_pd(px), x23 = _mm256_loadu_pd(px + 4);
        const __m256d xh = _mm256_permute4x64_pd(_mm256_unpacklo_pd(x01, x23), 0xd8);
        const __m256d xl = _mm256_permute4x64_pd(_mm256_unpackhi_pd(x01, x23), 0xd8);
        double *pb = B[i].x;
        const __m256d b01 = _mm256_loadu_pd(pb), b23 = _mm256_loadu_pd(pb + 4);
        const __m256d bh = _mm256_permute4x64_pd(_mm256_unpacklo_pd(b01, b23), 0xd8);
        const __m256d bl = _mm256_permute4x64_pd(_mm256_unpackhi_pd(b01, b23), 0xd8);

        // P = temp * X[i]   (QD sloppy dd*dd; a = temp, b = X[i])
        __m256d p1 = _mm256_mul_pd(th, xh);
        __m256d p2 = _mm256_fmsub_pd(th, xh, p1);                       // exact err of th*xh
        const __m256d cross = _mm256_add_pd(_mm256_mul_pd(th, xl),       // a0*b1
                                            _mm256_mul_pd(tl, xh));      // + a1*b0
        p2 = _mm256_add_pd(p2, cross);
        __m256d s = _mm256_add_pd(p1, p2);                              // quick_two_sum
        p2 = _mm256_sub_pd(p2, _mm256_sub_pd(s, p1));
        p1 = s;

        // R = B - P   (QD sloppy dd - dd; a = B, b = P)
        const __m256d s1 = _mm256_sub_pd(bh, p1);                       // two_diff(a0, b0)
        const __m256d bb = _mm256_sub_pd(s1, bh);
        __m256d e = _mm256_sub_pd(_mm256_sub_pd(bh, _mm256_sub_pd(s1, bb)), _mm256_add_pd(p1, bb));
        e = _mm256_add_pd(e, bl);                                       // e += a1
        e = _mm256_sub_pd(e, p2);                                       // e -= b1
        const __m256d rh = _mm256_add_pd(s1, e);                        // quick_two_sum
        const __m256d rl = _mm256_sub_pd(e, _mm256_sub_pd(rh, s1));

        const __m256d lo_pair = _mm256_unpacklo_pd(rh, rl), hi_pair = _mm256_unpackhi_pd(rh, rl);
        _mm256_storeu_pd(pb, _mm256_permute2f128_pd(lo_pair, hi_pair, 0x20));
        _mm256_storeu_pd(pb + 4, _mm256_permute2f128_pd(lo_pair, hi_pair, 0x31));
    }
    for (; i < m; i++)
        B[i] = B[i] - temp * X[i];
}

__attribute__((target("avx2,fma"), optimize("fp-contract=off"), unused, noinline)) static void scale_avx2(long m, const dd_real &temp, dd_real *B) {
    const __m256d th = _mm256_set1_pd(temp.x[0]);
    const __m256d tl = _mm256_set1_pd(temp.x[1]);
    long i = 0;
    for (; i + 3 < m; i += 4) {
        double *pb = B[i].x;
        const __m256d b01 = _mm256_loadu_pd(pb), b23 = _mm256_loadu_pd(pb + 4);
        const __m256d bh = _mm256_permute4x64_pd(_mm256_unpacklo_pd(b01, b23), 0xd8);
        const __m256d bl = _mm256_permute4x64_pd(_mm256_unpackhi_pd(b01, b23), 0xd8);

        // R = temp * B[i]   (QD sloppy dd*dd; a = temp, b = B[i])
        __m256d p1 = _mm256_mul_pd(th, bh);
        __m256d p2 = _mm256_fmsub_pd(th, bh, p1);
        const __m256d cross = _mm256_add_pd(_mm256_mul_pd(th, bl), _mm256_mul_pd(tl, bh));
        p2 = _mm256_add_pd(p2, cross);
        const __m256d rh = _mm256_add_pd(p1, p2);
        const __m256d rl = _mm256_sub_pd(p2, _mm256_sub_pd(rh, p1));

        const __m256d lo_pair = _mm256_unpacklo_pd(rh, rl), hi_pair = _mm256_unpackhi_pd(rh, rl);
        _mm256_storeu_pd(pb, _mm256_permute2f128_pd(lo_pair, hi_pair, 0x20));
        _mm256_storeu_pd(pb + 4, _mm256_permute2f128_pd(lo_pair, hi_pair, 0x31));
    }
    for (; i < m; i++)
        B[i] = temp * B[i];
}

/* Added 2026-12-06: register tile of the Rgemm_NT update, for 4 rows and up to 4 columns,

        C(r, c) += T(c, l) * A(r, l)      for l = 0, 1, ..., k-1 with M(c, l) != 0

   with T(c, l) = alpha * B(c, l) computed by the caller exactly as Rgemm_NT_omp's loop
   computes its "temp", and M(c, l) = (B(c, l) != 0).  Ap holds the 4 rows of A packed per l
   (4 high words, then 4 low words); T and M are stored per l with leading dimension ldt.

   Each element of C is updated with the operations of axpy_avx2, in the same order of l, so
   the result is the same as that loop's.  The difference is where C lives: here the 4 x 4
   block stays in registers for the whole l loop, instead of being loaded and stored once per
   l, and each A value is loaded once for 4 columns. */
__attribute__((target("avx2,fma"), optimize("fp-contract=off"), unused, noinline)) static void gemm_nt_tile_avx2(long k, const double *Ap, const double *T, const unsigned char *M, long ldt, dd_real *C, long ldc, int nr) {
    __m256d ch[4], cl[4];
    #pragma GCC unroll 4
    for (int c = 0; c < 4; c++) {
        if (c < nr) {
            const double *pc = C[c * ldc].x;
            const __m256d c01 = _mm256_loadu_pd(pc), c23 = _mm256_loadu_pd(pc + 4);
            ch[c] = _mm256_permute4x64_pd(_mm256_unpacklo_pd(c01, c23), 0xd8);
            cl[c] = _mm256_permute4x64_pd(_mm256_unpackhi_pd(c01, c23), 0xd8);
        } else {
            ch[c] = cl[c] = _mm256_setzero_pd();
        }
    }
    for (long l = 0; l < k; l++) {
        const __m256d ah = _mm256_loadu_pd(Ap + 8 * l), al = _mm256_loadu_pd(Ap + 8 * l + 4);
        const double *t = T + 2 * l * ldt;
        const unsigned char *mk = M + l * ldt;
        #pragma GCC unroll 4
        for (int c = 0; c < 4; c++) {
            if (c < nr && mk[c]) {
                // P = temp * A[r]   (QD sloppy dd*dd; a = temp, b = A[r])
                const __m256d th = _mm256_broadcast_sd(t + 2 * c), tl = _mm256_broadcast_sd(t + 2 * c + 1);
                const __m256d p1 = _mm256_mul_pd(th, ah);
                __m256d p2 = _mm256_fmsub_pd(th, ah, p1);                         // exact err of th*ah
                const __m256d cross = _mm256_add_pd(_mm256_mul_pd(th, al),         // a0*b1
                                                    _mm256_mul_pd(tl, ah));        // + a1*b0
                p2 = _mm256_add_pd(p2, cross);
                const __m256d ph = _mm256_add_pd(p1, p2);                         // quick_two_sum
                const __m256d pl = _mm256_sub_pd(p2, _mm256_sub_pd(ph, p1));
                // C += P   (QD sloppy +=; x = C, a = P)
                const __m256d s1 = _mm256_add_pd(ch[c], ph);                      // two_sum(x0, a0)
                const __m256d bb = _mm256_sub_pd(s1, ch[c]);
                __m256d e = _mm256_add_pd(_mm256_sub_pd(ch[c], _mm256_sub_pd(s1, bb)), _mm256_sub_pd(ph, bb));
                e = _mm256_add_pd(e, cl[c]);                                      // e += x1
                e = _mm256_add_pd(e, pl);                                         // e += a1
                const __m256d rh = _mm256_add_pd(s1, e);                          // quick_two_sum
                cl[c] = _mm256_sub_pd(e, _mm256_sub_pd(rh, s1));
                ch[c] = rh;
            }
        }
    }
    #pragma GCC unroll 4
    for (int c = 0; c < nr; c++) {
        double *pc = C[c * ldc].x;
        const __m256d lo_pair = _mm256_unpacklo_pd(ch[c], cl[c]), hi_pair = _mm256_unpackhi_pd(ch[c], cl[c]);
        _mm256_storeu_pd(pc, _mm256_permute2f128_pd(lo_pair, hi_pair, 0x20));
        _mm256_storeu_pd(pc + 4, _mm256_permute2f128_pd(lo_pair, hi_pair, 0x31));
    }
}

/* Added 2026-12-02: eight-lane AVX-512F versions of the three kernels above. Each lane runs
   the same binary64 sequence as the AVX2 lanes (and hence as QD's scalar code); only the
   vector width and the (de)interleaving shuffles differ. */
#define DD_SIMD_AVX512 __attribute__((target("avx512f"), optimize("fp-contract=off"), unused))
struct dd8 {
    __m512d h, l;
};
DD_SIMD_AVX512 static inline dd8 load8(const dd_real *p) { // 8 dd_real -> hi and lo vectors
    const double *d = p[0].x;
    const __m512d a = _mm512_loadu_pd(d), b = _mm512_loadu_pd(d + 8);
    dd8 r;
    r.h = _mm512_permutex2var_pd(a, _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0), b);
    r.l = _mm512_permutex2var_pd(a, _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1), b);
    return r;
}
DD_SIMD_AVX512 static inline void store8(dd_real *p, const dd8 &v) {
    double *d = p[0].x;
    _mm512_storeu_pd(d, _mm512_permutex2var_pd(v.h, _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0), v.l));
    _mm512_storeu_pd(d + 8, _mm512_permutex2var_pd(v.h, _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4), v.l));
}
DD_SIMD_AVX512 static inline dd8 mul8(const dd_real &t, const dd8 &b) { // QD sloppy t*b
    const __m512d th = _mm512_set1_pd(t.x[0]), tl = _mm512_set1_pd(t.x[1]);
    const __m512d p1 = _mm512_mul_pd(th, b.h);
    __m512d p2 = _mm512_fmsub_pd(th, b.h, p1);                                            // exact err
    p2 = _mm512_add_pd(p2, _mm512_add_pd(_mm512_mul_pd(th, b.l), _mm512_mul_pd(tl, b.h))); // a0*b1 + a1*b0
    dd8 r;
    r.h = _mm512_add_pd(p1, p2); // quick_two_sum
    r.l = _mm512_sub_pd(p2, _mm512_sub_pd(r.h, p1));
    return r;
}
DD_SIMD_AVX512 __attribute__((noinline)) static void axpy_avx512(long m, const dd_real &temp, const dd_real *A, dd_real *C) {
    long i = 0;
    for (; i + 7 < m; i += 8) {
        const dd8 c = load8(C + i);
        const dd8 p = mul8(temp, load8(A + i));
        const __m512d s = _mm512_add_pd(c.h, p.h); // C += P (QD sloppy +=; x = C, a = P)
        const __m512d bb = _mm512_sub_pd(s, c.h);
        __m512d e = _mm512_add_pd(_mm512_sub_pd(c.h, _mm512_sub_pd(s, bb)), _mm512_sub_pd(p.h, bb));
        e = _mm512_add_pd(e, c.l);
        e = _mm512_add_pd(e, p.l);
        dd8 r;
        r.h = _mm512_add_pd(s, e);
        r.l = _mm512_sub_pd(e, _mm512_sub_pd(r.h, s));
        store8(C + i, r);
    }
    for (; i < m; i++)
        C[i] += temp * A[i];
}
DD_SIMD_AVX512 __attribute__((noinline)) static void axmy_avx512(long m, const dd_real &temp, const dd_real *X, dd_real *B) {
    long i = 0;
    for (; i + 7 < m; i += 8) {
        const dd8 b = load8(B + i);
        const dd8 p = mul8(temp, load8(X + i));
        const __m512d s = _mm512_sub_pd(b.h, p.h); // B - P (QD sloppy dd - dd; a = B, b = P)
        const __m512d bb = _mm512_sub_pd(s, b.h);
        __m512d e = _mm512_sub_pd(_mm512_sub_pd(b.h, _mm512_sub_pd(s, bb)), _mm512_add_pd(p.h, bb));
        e = _mm512_add_pd(e, b.l);
        e = _mm512_sub_pd(e, p.l);
        dd8 r;
        r.h = _mm512_add_pd(s, e);
        r.l = _mm512_sub_pd(e, _mm512_sub_pd(r.h, s));
        store8(B + i, r);
    }
    for (; i < m; i++)
        B[i] = B[i] - temp * X[i];
}
DD_SIMD_AVX512 __attribute__((noinline)) static void scale_avx512(long m, const dd_real &temp, dd_real *B) {
    long i = 0;
    for (; i + 7 < m; i += 8)
        store8(B + i, mul8(temp, load8(B + i)));
    for (; i < m; i++)
        B[i] = temp * B[i];
}
#undef DD_SIMD_AVX512
#endif

/* B[i] = B[i] - temp * X[i], i in [0, m), with the same results as that loop on every path. */
static inline void axmy(long m, const dd_real &temp, const dd_real *X, dd_real *B) {
#if DD_SIMD_HAVE_AVX2
    if (m >= 16 && enabled512()) {
        axmy_avx512(m, temp, X, B);
        return;
    }
    if (m >= 8 && enabled()) {
        axmy_avx2(m, temp, X, B);
        return;
    }
#endif
    for (long i = 0; i < m; i++)
        B[i] = B[i] - temp * X[i];
}

/* B[i] = temp * B[i], i in [0, m), with the same results as that loop on every path. */
static inline void scale(long m, const dd_real &temp, dd_real *B) {
#if DD_SIMD_HAVE_AVX2
    if (m >= 16 && enabled512()) {
        scale_avx512(m, temp, B);
        return;
    }
    if (m >= 8 && enabled()) {
        scale_avx2(m, temp, B);
        return;
    }
#endif
    for (long i = 0; i < m; i++)
        B[i] = temp * B[i];
}

/* C[i] += temp * A[i], i in [0, m), with the same results as that loop on every path. */
static inline void axpy(long m, const dd_real &temp, const dd_real *A, dd_real *C) {
#if DD_SIMD_HAVE_AVX2
    if (m >= 16 && enabled512()) {
        axpy_avx512(m, temp, A, C);
        return;
    }
    if (m >= 8 && enabled()) {
        axpy_avx2(m, temp, A, C);
        return;
    }
#endif
    for (long i = 0; i < m; i++)
        C[i] += temp * A[i];
}

} // namespace dd_simd

#endif
