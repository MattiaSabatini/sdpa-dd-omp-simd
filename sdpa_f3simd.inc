/* -------------------------------------------------------------

This file is a component of SDPA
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
/* NEW FILE (GPLv3 or later), 2026-12-02, sdpa-dd-omp-simd: no upstream file corresponds to it.

   Dense F3 Schur-complement entries, one entry per SIMD lane: four entries at a time with AVX2 (f3simd::avx2::calF3x4) and eight with AVX-512F (f3simd::avx512::calF3x8).
   Included by sdpa_newton.cpp right after calF3 and the unitKind/unitTimes helpers it shares
   with it; compiled only where mplapack/dd_simd.h provides the SIMD paths. */

/* Four F3 entries at once (AVX2).

   In compute_bMat_dense_SDP every entry (i, j) of one row i is an F3 contraction against the
   SAME sparse Ai: calF3's inner loop runs over Ai's nonzeros and only the outer loop (Aj's
   nonzeros alpha, beta, value1) and the gathered operands depend on j. calF3x4 computes the
   entries of four different j's together, one per AVX2 lane:
     - the inner loop over Ai is shared (gamma, delta, value2 and its unit kind are broadcast);
     - each lane gathers its own invZ[delta + n*beta] and X[alpha + n*gamma];
     - lanes whose Aj is shorter are masked: their accumulator is left untouched;
     - the second pass (alpha != beta) is masked per lane in the same way.

   SAME RESULTS. Each lane performs, for its own entry, exactly the operation sequence of
   calF3 above: sum starts at (0,0); every term is (unitTimes(kind2, z) or value2*z) * x with
   QD's sloppy dd*dd (a = left operand); sum += term with QD's sloppy +=; then
   ret += (unitTimes(kind1, sum) or value1*sum); passes and terms in calF3's order. unitTimes
   is reproduced with a sign-bit XOR (exactly unary minus) and "+ 0.0". The only substitution
   is the one documented in mplapack/dd_simd.h: the exact error of a binary64 product by
   one fmsub instead of Dekker's split. Nothing is summed across lanes. SDPA_F3_CHECK=1 makes
   every batch recompute each entry with calF3 and abort on the first differing bit. */
#if DD_SIMD_HAVE_AVX2
namespace f3simd {
namespace avx2 {
#define F3_TARGET __attribute__((target("avx2,fma"), optimize("fp-contract=off")))
struct v4dd {
    __m256d h, l;
};
F3_TARGET static inline v4dd mul(const v4dd &a, const v4dd &b) { // QD sloppy a*b
    const __m256d p1 = _mm256_mul_pd(a.h, b.h);
    __m256d p2 = _mm256_fmsub_pd(a.h, b.h, p1);                                           // exact err
    p2 = _mm256_add_pd(p2, _mm256_add_pd(_mm256_mul_pd(a.h, b.l), _mm256_mul_pd(a.l, b.h))); // a0*b1 + a1*b0
    v4dd r;
    r.h = _mm256_add_pd(p1, p2); // quick_two_sum
    r.l = _mm256_sub_pd(p2, _mm256_sub_pd(r.h, p1));
    return r;
}
F3_TARGET static inline v4dd add_assign(const v4dd &x, const v4dd &a) { // QD sloppy x += a
    const __m256d s = _mm256_add_pd(x.h, a.h);
    const __m256d bb = _mm256_sub_pd(s, x.h);
    __m256d e = _mm256_add_pd(_mm256_sub_pd(x.h, _mm256_sub_pd(s, bb)), _mm256_sub_pd(a.h, bb));
    e = _mm256_add_pd(e, x.l);
    e = _mm256_add_pd(e, a.l);
    v4dd r;
    r.h = _mm256_add_pd(s, e);
    r.l = _mm256_sub_pd(e, _mm256_sub_pd(r.h, s));
    return r;
}
F3_TARGET static inline v4dd unit(const __m256d signbits, const v4dd &z) { // unitTimes: (+-hi + 0.0, +-lo + 0.0)
    const __m256d zero = _mm256_setzero_pd();
    v4dd r;
    r.h = _mm256_add_pd(_mm256_xor_pd(z.h, signbits), zero);
    r.l = _mm256_add_pd(_mm256_xor_pd(z.l, signbits), zero);
    return r;
}
F3_TARGET static inline v4dd gather(const dd_real *base, const __m256i elem) {
    const __m256i i2 = _mm256_add_epi64(elem, elem);
    const double *b = base[0].x;
    v4dd r;
    r.h = _mm256_i64gather_pd(b, i2, 8);
    r.l = _mm256_i64gather_pd(b + 1, i2, 8);
    return r;
}
F3_TARGET static inline v4dd blend(const v4dd &a, const v4dd &b, const __m256d m) { // m lanes take b
    v4dd r;
    r.h = _mm256_blendv_pd(a.h, b.h, m);
    r.l = _mm256_blendv_pd(a.l, b.l, m);
    return r;
}
// One inner pass of calF3: sum over Ai of coef(value2, invZ[d + zoff]) * X[xoff + nX*g].
// First pass: zoff = n*beta, xoff = alpha. Second pass: zoff = n*alpha, xoff = beta.
F3_TARGET static inline v4dd pass(const SparseMatrix &Ai, const dd_real *Ze, const dd_real *Xe, const long long nX, const __m256i zoff, const __m256i xoff) {
    v4dd sum;
    sum.h = _mm256_setzero_pd();
    sum.l = _mm256_setzero_pd();
    for (int index2 = 0; index2 < Ai.NonZeroCount; ++index2) {
        const long long gamma = Ai.row_index[index2];
        const long long delta = Ai.column_index[index2];
        const dd_real &value2 = Ai.sp_ele[index2];
        const int kind2 = unitKind(value2);
        const __m256d sgn2 = _mm256_set1_pd(kind2 < 0 ? -0.0 : 0.0);
        v4dd v2;
        v2.h = _mm256_set1_pd(value2.x[0]);
        v2.l = _mm256_set1_pd(value2.x[1]);
        {
            const v4dd z = gather(Ze, _mm256_add_epi64(zoff, _mm256_set1_epi64x(delta)));
            const v4dd u = kind2 ? unit(sgn2, z) : mul(v2, z);
            const v4dd x = gather(Xe, _mm256_add_epi64(xoff, _mm256_set1_epi64x(nX * gamma)));
            sum = add_assign(sum, mul(u, x));
        }
        if (gamma != delta) {
            const v4dd z = gather(Ze, _mm256_add_epi64(zoff, _mm256_set1_epi64x(gamma)));
            const v4dd u = kind2 ? unit(sgn2, z) : mul(v2, z);
            const v4dd x = gather(Xe, _mm256_add_epi64(xoff, _mm256_set1_epi64x(nX * delta)));
            sum = add_assign(sum, mul(u, x));
        }
    }
    return sum;
}
// out[t] = calF3(X, invZ, Ai, *Aj[t]) for t < nl (1 <= nl <= 4), bit for bit.
F3_TARGET __attribute__((noinline)) static void calF3x4(dd_real out[4], const int nl, const DenseMatrix &X, const DenseMatrix &invZ, const SparseMatrix &Ai, SparseMatrix *const Aj[4]) {
    const long long nX = X.nCol;
    const long long nZ = invZ.nCol;
    const dd_real *Xe = X.de_ele;
    const dd_real *Ze = invZ.de_ele;
    int nnz[4];
    int maxnnz = 0;
    for (int t = 0; t < 4; ++t) {
        nnz[t] = (t < nl) ? Aj[t]->NonZeroCount : 0;
        if (nnz[t] > maxnnz) maxnnz = nnz[t];
    }
    v4dd ret;
    ret.h = _mm256_setzero_pd();
    ret.l = _mm256_setzero_pd();
    for (int p = 0; p < maxnnz; ++p) {
        alignas(32) long long al[4], be[4], zb[4], za[4];
        alignas(32) double v1h[4], v1l[4], act[4], offd[4], k1m[4], s1[4];
        for (int t = 0; t < 4; ++t) {
            if (p < nnz[t]) {
                const SparseMatrix &A = *Aj[t];
                al[t] = A.row_index[p];
                be[t] = A.column_index[p];
                const dd_real &v = A.sp_ele[p];
                const int k = unitKind(v);
                v1h[t] = v.x[0];
                v1l[t] = v.x[1];
                act[t] = -1.0;                         // sign bit set: lane active
                offd[t] = (al[t] != be[t]) ? -1.0 : 0.0; // second pass needed
                k1m[t] = k ? -1.0 : 0.0;               // value1 is +-1
                s1[t] = (k < 0) ? -0.0 : 0.0;          // ... and its sign
            } else { // masked lane: harmless indices, results discarded by blend
                al[t] = be[t] = 0;
                v1h[t] = v1l[t] = 0.0;
                act[t] = offd[t] = k1m[t] = 0.0;
                s1[t] = 0.0;
            }
            zb[t] = nZ * be[t];
            za[t] = nZ * al[t];
        }
        const __m256d actm = _mm256_load_pd(act);
        const __m256d offm = _mm256_load_pd(offd);
        const __m256d k1mask = _mm256_load_pd(k1m);
        const __m256d sgn1 = _mm256_load_pd(s1);
        v4dd v1;
        v1.h = _mm256_load_pd(v1h);
        v1.l = _mm256_load_pd(v1l);
        const __m256i alpha = _mm256_load_si256(reinterpret_cast<const __m256i *>(al));
        const __m256i beta = _mm256_load_si256(reinterpret_cast<const __m256i *>(be));
        {
            const v4dd sum = pass(Ai, Ze, Xe, nX, _mm256_load_si256(reinterpret_cast<const __m256i *>(zb)), alpha);
            const v4dd term = blend(mul(v1, sum), unit(sgn1, sum), k1mask);
            ret = blend(ret, add_assign(ret, term), actm);
        }
        if (_mm256_movemask_pd(offm)) {
            const v4dd sum = pass(Ai, Ze, Xe, nX, _mm256_load_si256(reinterpret_cast<const __m256i *>(za)), beta);
            const v4dd term = blend(mul(v1, sum), unit(sgn1, sum), k1mask);
            ret = blend(ret, add_assign(ret, term), offm);
        }
    }
    alignas(32) double rh[4], rl[4];
    _mm256_store_pd(rh, ret.h);
    _mm256_store_pd(rl, ret.l);
    for (int t = 0; t < nl; ++t)
        out[t] = dd_real(rh[t], rl[t]);
}
#undef F3_TARGET
} // namespace avx2
} // namespace f3simd

/* Added 2026-12-02: the eight-lane AVX-512F
   version of calF3x4 (same lanes-are-independent-entries construction, eight entries per call).
   Masks are __mmask8 registers; unitTimes' sign flip is an integer XOR of the sign bit, which is
   exactly unary minus. Selected only when the CPU has AVX-512F and SDPA_SIMD does not cap the
   level; SDPA_F3_CHECK verifies it entry by entry like the four-lane path. */
namespace f3simd {
namespace avx512 {
#define F3_TARGET512 __attribute__((target("avx512f"), optimize("fp-contract=off")))
struct v8dd {
    __m512d h, l;
};
F3_TARGET512 static inline v8dd mul(const v8dd &a, const v8dd &b) { // QD sloppy a*b
    const __m512d p1 = _mm512_mul_pd(a.h, b.h);
    __m512d p2 = _mm512_fmsub_pd(a.h, b.h, p1);
    p2 = _mm512_add_pd(p2, _mm512_add_pd(_mm512_mul_pd(a.h, b.l), _mm512_mul_pd(a.l, b.h)));
    v8dd r;
    r.h = _mm512_add_pd(p1, p2);
    r.l = _mm512_sub_pd(p2, _mm512_sub_pd(r.h, p1));
    return r;
}
F3_TARGET512 static inline v8dd add_assign(const v8dd &x, const v8dd &a) { // QD sloppy x += a
    const __m512d s = _mm512_add_pd(x.h, a.h);
    const __m512d bb = _mm512_sub_pd(s, x.h);
    __m512d e = _mm512_add_pd(_mm512_sub_pd(x.h, _mm512_sub_pd(s, bb)), _mm512_sub_pd(a.h, bb));
    e = _mm512_add_pd(e, x.l);
    e = _mm512_add_pd(e, a.l);
    v8dd r;
    r.h = _mm512_add_pd(s, e);
    r.l = _mm512_sub_pd(e, _mm512_sub_pd(r.h, s));
    return r;
}
F3_TARGET512 static inline __m512d flip(const __m512d v, const __m512i signbits) {
    return _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), signbits));
}
F3_TARGET512 static inline v8dd unit(const __m512i signbits, const v8dd &z) { // (+-hi + 0.0, +-lo + 0.0)
    const __m512d zero = _mm512_setzero_pd();
    v8dd r;
    r.h = _mm512_add_pd(flip(z.h, signbits), zero);
    r.l = _mm512_add_pd(flip(z.l, signbits), zero);
    return r;
}
F3_TARGET512 static inline v8dd gather(const dd_real *base, const __m512i elem) {
    const __m512i i2 = _mm512_add_epi64(elem, elem);
    const double *b = base[0].x;
    v8dd r;
    r.h = _mm512_i64gather_pd(i2, b, 8); // AVX-512 order: (index, base, scale)
    r.l = _mm512_i64gather_pd(i2, b + 1, 8);
    return r;
}
F3_TARGET512 static inline v8dd blend(const v8dd &a, const v8dd &b, const __mmask8 k) { // k lanes take b
    v8dd r;
    r.h = _mm512_mask_blend_pd(k, a.h, b.h);
    r.l = _mm512_mask_blend_pd(k, a.l, b.l);
    return r;
}
F3_TARGET512 static inline v8dd pass(const SparseMatrix &Ai, const dd_real *Ze, const dd_real *Xe, const long long nX, const __m512i zoff, const __m512i xoff) {
    v8dd sum;
    sum.h = _mm512_setzero_pd();
    sum.l = _mm512_setzero_pd();
    for (int index2 = 0; index2 < Ai.NonZeroCount; ++index2) {
        const long long gamma = Ai.row_index[index2];
        const long long delta = Ai.column_index[index2];
        const dd_real &value2 = Ai.sp_ele[index2];
        const int kind2 = unitKind(value2);
        const __m512i sgn2 = _mm512_set1_epi64(kind2 < 0 ? (long long)0x8000000000000000ULL : 0LL);
        v8dd v2;
        v2.h = _mm512_set1_pd(value2.x[0]);
        v2.l = _mm512_set1_pd(value2.x[1]);
        {
            const v8dd z = gather(Ze, _mm512_add_epi64(zoff, _mm512_set1_epi64(delta)));
            const v8dd u = kind2 ? unit(sgn2, z) : mul(v2, z);
            const v8dd x = gather(Xe, _mm512_add_epi64(xoff, _mm512_set1_epi64(nX * gamma)));
            sum = add_assign(sum, mul(u, x));
        }
        if (gamma != delta) {
            const v8dd z = gather(Ze, _mm512_add_epi64(zoff, _mm512_set1_epi64(gamma)));
            const v8dd u = kind2 ? unit(sgn2, z) : mul(v2, z);
            const v8dd x = gather(Xe, _mm512_add_epi64(xoff, _mm512_set1_epi64(nX * delta)));
            sum = add_assign(sum, mul(u, x));
        }
    }
    return sum;
}
// out[t] = calF3(X, invZ, Ai, *Aj[t]) for t < nl (1 <= nl <= 8), bit for bit.
F3_TARGET512 __attribute__((noinline)) static void calF3x8(dd_real out[8], const int nl, const DenseMatrix &X, const DenseMatrix &invZ, const SparseMatrix &Ai, SparseMatrix *const Aj[8]) {
    const long long nX = X.nCol;
    const long long nZ = invZ.nCol;
    const dd_real *Xe = X.de_ele;
    const dd_real *Ze = invZ.de_ele;
    int nnz[8];
    int maxnnz = 0;
    for (int t = 0; t < 8; ++t) {
        nnz[t] = (t < nl) ? Aj[t]->NonZeroCount : 0;
        if (nnz[t] > maxnnz) maxnnz = nnz[t];
    }
    v8dd ret;
    ret.h = _mm512_setzero_pd();
    ret.l = _mm512_setzero_pd();
    for (int p = 0; p < maxnnz; ++p) {
        alignas(64) long long al[8], be[8], zb[8], za[8], s1[8];
        alignas(64) double v1h[8], v1l[8];
        unsigned act = 0, offd = 0, k1m = 0;
        for (int t = 0; t < 8; ++t) {
            if (p < nnz[t]) {
                const SparseMatrix &A = *Aj[t];
                al[t] = A.row_index[p];
                be[t] = A.column_index[p];
                const dd_real &v = A.sp_ele[p];
                const int k = unitKind(v);
                v1h[t] = v.x[0];
                v1l[t] = v.x[1];
                act |= 1u << t;
                if (al[t] != be[t]) offd |= 1u << t;
                if (k) k1m |= 1u << t;
                s1[t] = (k < 0) ? (long long)0x8000000000000000ULL : 0LL;
            } else {
                al[t] = be[t] = 0;
                v1h[t] = v1l[t] = 0.0;
                s1[t] = 0;
            }
            zb[t] = nZ * be[t];
            za[t] = nZ * al[t];
        }
        const __m512i sgn1 = _mm512_load_si512(s1);
        v8dd v1;
        v1.h = _mm512_load_pd(v1h);
        v1.l = _mm512_load_pd(v1l);
        const __m512i alpha = _mm512_load_si512(al);
        const __m512i beta = _mm512_load_si512(be);
        {
            const v8dd sum = pass(Ai, Ze, Xe, nX, _mm512_load_si512(zb), alpha);
            const v8dd term = blend(mul(v1, sum), unit(sgn1, sum), (__mmask8)k1m);
            ret = blend(ret, add_assign(ret, term), (__mmask8)act);
        }
        if (offd) {
            const v8dd sum = pass(Ai, Ze, Xe, nX, _mm512_load_si512(za), beta);
            const v8dd term = blend(mul(v1, sum), unit(sgn1, sum), (__mmask8)k1m);
            ret = blend(ret, add_assign(ret, term), (__mmask8)offd);
        }
    }
    alignas(64) double rh[8], rl[8];
    _mm512_store_pd(rh, ret.h);
    _mm512_store_pd(rl, ret.l);
    for (int t = 0; t < nl; ++t)
        out[t] = dd_real(rh[t], rl[t]);
}
#undef F3_TARGET512
} // namespace avx512
} // namespace f3simd
#endif
