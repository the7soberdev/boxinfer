// =============================================================================
// lmhead_avx2.cpp -- implementation of the self-contained Q6_K x Q8_K lm_head.
// See lmhead_avx2.h for the design, API and backend selection rules.
// =============================================================================
#include "lmhead_avx2.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <new>
#include <thread>

namespace lmhead {
namespace avx2 {

// Scale-broadcast shuffle table (ggml convention): entry i holds 8 copies of
// scale i and 8 copies of scale i+1. Used by both SIMD backends.
static const uint8_t k_scale_shuffle[128] = {
     0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
};

static inline __m128i scale_shuffle(int i) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(k_scale_shuffle + 16 * i));
}

// ------------------------------------------------------------------ quantizer
// Verbatim arithmetic of ggml b29c606 quantize_row_q8_K_ref() (ggml-quants.c):
//   float max = 0, amax = 0;
//   for j: ax = fabsf(x[j]); if (ax > amax) { amax = ax; max = x[j]; }
//   iscale = -127.f / max;            // SIGNED max, not |max|
//   qs[j]  = MIN(127, nearest_int(iscale * x[j]));   // no lower clamp
//   d      = 1 / iscale;
// The old implementation used amax/127 (positive) and std::lround (half away
// from zero), which does NOT match llama.cpp on all-zero / tie cases.
namespace {
// ggml b29c606 nearest_int(): magic-add round-to-nearest-even (ties to even).
// 12582912.f == 3 * 2^22; the low 23 bits of the resulting IEEE-754 bits are
// the rounded integer offset from 0x400000. Requires default FP rounding.
inline int nearest_int_rne(float fval) {
    const float val = fval + 12582912.0f;
    int i;
    std::memcpy(&i, &val, sizeof(i));
    return (i & 0x007fffff) - 0x00400000;
}

inline uint16_t float_to_half_rne(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x47800000u) {
        if (absx > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (absx < 0x38800000u) {
        const float scaled = f * 0x1.0p24f;
        const int m = static_cast<int>(std::abs(scaled) + 0.5f);
        return static_cast<uint16_t>(sign | std::min(0x3ff, m));
    }
    const uint32_t h = ((absx - 0x38000000u) + 0x0fffu + ((absx >> 13) & 1u)) >> 13;
    return static_cast<uint16_t>(sign | h);
}
} // namespace

void quantize_q8_0(const float* x, block_q8_0* out, int n) {
    const int nb = n / QK8_0;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + static_cast<size_t>(b) * QK8_0;
        float amax = 0.0f;
        for (int i = 0; i < QK8_0; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float d = amax / 127.0f;
        if (d == 0.0f) {
            std::memset(&out[b], 0, sizeof(out[b]));
            continue;
        }
        const float id = 1.0f / d;
        out[b].d = float_to_half_rne(d);
        for (int i = 0; i < QK8_0; ++i) {
            int q = nearest_int_rne(xb[i] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].qs[i] = static_cast<int8_t>(q);
        }
    }
}

#if (defined(__AVX2__) && !defined(LMHEAD_FORCE_SSE) && !defined(LMHEAD_FORCE_SCALAR))
namespace {
const float* get_f16_lut() {
    static float lut[65536];
    static std::once_flag once;
    std::call_once(once, []() {
        for (uint32_t i = 0; i < 65536u; ++i)
            lut[i] = half_to_float(static_cast<uint16_t>(i));
    });
    return lut;
}
} // namespace
#endif

float dot_q8_0_q8_0(const uint8_t* q8Weights, const block_q8_0* y, int nb) {
#if (defined(__AVX2__) && !defined(LMHEAD_FORCE_SSE) && !defined(LMHEAD_FORCE_SCALAR))
    const float* lut = get_f16_lut();
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(),
                      _mm256_setzero_ps(), _mm256_setzero_ps() };
    const __m256i ones = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; ++b) {
#ifndef LMHEAD_NO_PREFETCH
        if (b + 8 < nb)
            _mm_prefetch(reinterpret_cast<const char*>(
                q8Weights + static_cast<size_t>(b + 8) * Q8_0_BYTES), _MM_HINT_T0);
#endif
        const uint8_t* p = q8Weights + static_cast<size_t>(b) * Q8_0_BYTES;
        const float d = lut[rd16(p)] * lut[y[b].d];
        const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs));
        const __m256i ax = _mm256_sign_epi8(qw, qw);
        const __m256i sy = _mm256_sign_epi8(qy, qw);
        const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
        const __m256i p32 = _mm256_madd_epi16(p16, ones);
        const __m256 dv = _mm256_set1_ps(d);
        const __m256 qf = _mm256_cvtepi32_ps(p32);
        __m256& a = acc[b & 3];
#if defined(__FMA__)
        a = _mm256_fmadd_ps(dv, qf, a);
#else
        a = _mm256_add_ps(_mm256_mul_ps(dv, qf), a);
#endif
    }
    const __m256 tot = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]),
                                     _mm256_add_ps(acc[2], acc[3]));
    alignas(32) float t[8];
    _mm256_store_ps(t, tot);
    return ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
#else
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = q8Weights + static_cast<size_t>(b) * Q8_0_BYTES;
        const float d = half_to_float(rd16(p)) * half_to_float(y[b].d);
        int sumi = 0;
        for (int i = 0; i < QK8_0; ++i)
            sumi += static_cast<int>(reinterpret_cast<const int8_t*>(p + 2)[i]) *
                    static_cast<int>(y[b].qs[i]);
        sumf += static_cast<float>(sumi) * d;
    }
    return sumf;
#endif
}

double run_slice_q8_0(const uint8_t* q8Weights, const block_q8_0* xq, int rows,
                      int nb, int t, int nthreads, float* logits) {
    const int base = (rows * t) / nthreads;
    const int end  = (rows * (t + 1)) / nthreads;
    const size_t rowBytes = static_cast<size_t>(nb) * Q8_0_BYTES;
    double sum = 0.0;
    int r = base;
#if (defined(__AVX2__) && !defined(LMHEAD_FORCE_SSE) && !defined(LMHEAD_FORCE_SCALAR))
    const float* lut = get_f16_lut();
    float ydStack[256];
    std::vector<float> ydHeap;
    float* yd = ydStack;
    if (nb > 256) {
        ydHeap.resize(static_cast<size_t>(nb));
        yd = ydHeap.data();
    }
    for (int b = 0; b < nb; ++b) yd[b] = lut[xq[b].d];
    const __m256i ones = _mm256_set1_epi16(1);
    for (; r + 3 < end; r += 4) {
        const uint8_t* w0 = q8Weights + static_cast<size_t>(r) * rowBytes;
        const uint8_t* w1 = w0 + rowBytes;
        const uint8_t* w2 = w1 + rowBytes;
        const uint8_t* w3 = w2 + rowBytes;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const size_t boff = static_cast<size_t>(b) * Q8_0_BYTES;
#ifndef LMHEAD_NO_PREFETCH
            if (b + 8 < nb) {
                const size_t poff = static_cast<size_t>(b + 8) * Q8_0_BYTES;
                _mm_prefetch(reinterpret_cast<const char*>(w0 + poff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + poff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w2 + poff), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w3 + poff), _MM_HINT_T0);
            }
#endif
            const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[b].qs));
            const float ydb = yd[b];

            const uint8_t* p0 = w0 + boff;
            const __m256i qw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 2));
            const __m256i p16_0 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw0, qw0), _mm256_sign_epi8(qy, qw0));
            const __m256 qf0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16_0, ones));
            const __m256 dv0 = _mm256_set1_ps(lut[rd16(p0)] * ydb);

            const uint8_t* p1 = w1 + boff;
            const __m256i qw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 2));
            const __m256i p16_1 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw1, qw1), _mm256_sign_epi8(qy, qw1));
            const __m256 qf1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16_1, ones));
            const __m256 dv1 = _mm256_set1_ps(lut[rd16(p1)] * ydb);

            const uint8_t* p2 = w2 + boff;
            const __m256i qw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + 2));
            const __m256i p16_2 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw2, qw2), _mm256_sign_epi8(qy, qw2));
            const __m256 qf2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16_2, ones));
            const __m256 dv2 = _mm256_set1_ps(lut[rd16(p2)] * ydb);

            const uint8_t* p3 = w3 + boff;
            const __m256i qw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + 2));
            const __m256i p16_3 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw3, qw3), _mm256_sign_epi8(qy, qw3));
            const __m256 qf3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16_3, ones));
            const __m256 dv3 = _mm256_set1_ps(lut[rd16(p3)] * ydb);

#if defined(__FMA__)
            a0 = _mm256_fmadd_ps(dv0, qf0, a0);
            a1 = _mm256_fmadd_ps(dv1, qf1, a1);
            a2 = _mm256_fmadd_ps(dv2, qf2, a2);
            a3 = _mm256_fmadd_ps(dv3, qf3, a3);
#else
            a0 = _mm256_add_ps(_mm256_mul_ps(dv0, qf0), a0);
            a1 = _mm256_add_ps(_mm256_mul_ps(dv1, qf1), a1);
            a2 = _mm256_add_ps(_mm256_mul_ps(dv2, qf2), a2);
            a3 = _mm256_add_ps(_mm256_mul_ps(dv3, qf3), a3);
#endif
        }
        auto hsum_ps = [](__m256 v) -> float {
            alignas(32) float f[8];
            _mm256_store_ps(f, v);
            return ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
        };
        const float v0 = hsum_ps(a0), v1 = hsum_ps(a1), v2 = hsum_ps(a2), v3 = hsum_ps(a3);
        if (logits) {
            logits[r + 0] = v0; logits[r + 1] = v1;
            logits[r + 2] = v2; logits[r + 3] = v3;
        }
        sum += (double)v0 + (double)v1 + (double)v2 + (double)v3;
    }
#endif
    for (; r < end; ++r) {
        const uint8_t* w = q8Weights + static_cast<size_t>(r) * rowBytes;
        const float v = dot_q8_0_q8_0(w, xq, nb);
        if (logits) logits[r] = v;
        sum += static_cast<double>(v);
    }
    return sum;
}

double run_slice_q8_0_batch(const uint8_t* q8Weights, const block_q8_0* xqBatch,
                            int batchCount, int rows, int nb, int t, int nthreads,
                            float* const* logitsBatch) {
    if (batchCount <= 0) return 0.0;
    if (batchCount == 1) {
        return run_slice_q8_0(q8Weights, xqBatch, rows, nb, t, nthreads,
                              logitsBatch ? logitsBatch[0] : nullptr);
    }
    constexpr int kMaxBatch = 16;
    const int bc = std::min(batchCount, kMaxBatch);
    const int base = (rows * t) / nthreads;
    const int end  = (rows * (t + 1)) / nthreads;
    const size_t rowBytes = static_cast<size_t>(nb) * Q8_0_BYTES;
    double sum = 0.0;
    int r = base;
#if (defined(__AVX2__) && !defined(LMHEAD_FORCE_SSE) && !defined(LMHEAD_FORCE_SCALAR))
    constexpr int kTileBatch = 4;
    const float* lut = get_f16_lut();
    std::vector<float> yd(static_cast<size_t>(bc) * nb);
    for (int j = 0; j < bc; ++j) {
        const block_q8_0* xj = xqBatch + static_cast<size_t>(j) * nb;
        for (int b = 0; b < nb; ++b) yd[static_cast<size_t>(j) * nb + b] = lut[xj[b].d];
    }
    const __m256i ones = _mm256_set1_epi16(1);
    auto hsum_ps = [](__m256 v) -> float {
        alignas(32) float f[8];
        _mm256_store_ps(f, v);
        return ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
    };
    if (bc <= 2) {
        // <=2-batch x 4-row tiles (<=8 YMM accumulators, zero spills, halves qy loads).
        for (; r + 3 < end; r += 4) {
            const uint8_t* w0 = q8Weights + static_cast<size_t>(r) * rowBytes;
            const uint8_t* w1 = w0 + rowBytes;
            const uint8_t* w2 = w1 + rowBytes;
            const uint8_t* w3 = w2 + rowBytes;
            __m256 a0[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
            __m256 a1[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
            __m256 a2[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
            __m256 a3[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
            for (int b = 0; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * Q8_0_BYTES;
#ifndef LMHEAD_NO_PREFETCH
                if (b + 8 < nb) {
                    const size_t poff = static_cast<size_t>(b + 8) * Q8_0_BYTES;
                    _mm_prefetch(reinterpret_cast<const char*>(w0 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w1 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w2 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w3 + poff), _MM_HINT_T0);
                }
#endif
                const uint8_t* p0 = w0 + boff;
                const uint8_t* p1 = w1 + boff;
                const uint8_t* p2 = w2 + boff;
                const uint8_t* p3 = w3 + boff;
                const __m256i qw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 2));
                const __m256i qw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 2));
                const __m256i qw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + 2));
                const __m256i qw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + 2));
                const __m256i aq0 = _mm256_sign_epi8(qw0, qw0);
                const __m256i aq1 = _mm256_sign_epi8(qw1, qw1);
                const __m256i aq2 = _mm256_sign_epi8(qw2, qw2);
                const __m256i aq3 = _mm256_sign_epi8(qw3, qw3);
                const float d0 = lut[rd16(p0)], d1 = lut[rd16(p1)], d2 = lut[rd16(p2)], d3 = lut[rd16(p3)];

                for (int j = 0; j < bc; ++j) {
                    const block_q8_0* xj = xqBatch + static_cast<size_t>(j) * nb + b;
                    const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xj->qs));
                    const float ydb = yd[static_cast<size_t>(j) * nb + b];
                    const __m256 qf0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aq0, _mm256_sign_epi8(qy, qw0)), ones));
                    const __m256 qf1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aq1, _mm256_sign_epi8(qy, qw1)), ones));
                    const __m256 qf2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aq2, _mm256_sign_epi8(qy, qw2)), ones));
                    const __m256 qf3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aq3, _mm256_sign_epi8(qy, qw3)), ones));
                    const __m256 dv0 = _mm256_set1_ps(d0 * ydb);
                    const __m256 dv1 = _mm256_set1_ps(d1 * ydb);
                    const __m256 dv2 = _mm256_set1_ps(d2 * ydb);
                    const __m256 dv3 = _mm256_set1_ps(d3 * ydb);
#if defined(__FMA__)
                    a0[j] = _mm256_fmadd_ps(dv0, qf0, a0[j]);
                    a1[j] = _mm256_fmadd_ps(dv1, qf1, a1[j]);
                    a2[j] = _mm256_fmadd_ps(dv2, qf2, a2[j]);
                    a3[j] = _mm256_fmadd_ps(dv3, qf3, a3[j]);
#else
                    a0[j] = _mm256_add_ps(_mm256_mul_ps(dv0, qf0), a0[j]);
                    a1[j] = _mm256_add_ps(_mm256_mul_ps(dv1, qf1), a1[j]);
                    a2[j] = _mm256_add_ps(_mm256_mul_ps(dv2, qf2), a2[j]);
                    a3[j] = _mm256_add_ps(_mm256_mul_ps(dv3, qf3), a3[j]);
#endif
                }
            }
            for (int j = 0; j < bc; ++j) {
                const float v0 = hsum_ps(a0[j]), v1 = hsum_ps(a1[j]), v2 = hsum_ps(a2[j]), v3 = hsum_ps(a3[j]);
                if (logitsBatch && logitsBatch[j]) {
                    float* dst = logitsBatch[j];
                    dst[r + 0] = v0; dst[r + 1] = v1; dst[r + 2] = v2; dst[r + 3] = v3;
                }
                if (j == 0) sum += (double)v0 + (double)v1 + (double)v2 + (double)v3;
            }
        }
    } else {
        // Process in <=4-batch x 2-row tiles (<=8 YMM accumulators -> zero register spills).
        for (int j0 = 0; j0 < bc; j0 += kTileBatch) {
        const int jc = std::min(kTileBatch, bc - j0);
        int rr = base;
        for (; rr + 1 < end; rr += 2) {
            const uint8_t* w0 = q8Weights + static_cast<size_t>(rr) * rowBytes;
            const uint8_t* w1 = w0 + rowBytes;
            __m256 a0[kTileBatch], a1[kTileBatch];
            for (int jj = 0; jj < jc; ++jj) {
                a0[jj] = _mm256_setzero_ps();
                a1[jj] = _mm256_setzero_ps();
            }
            for (int b = 0; b < nb; ++b) {
                const size_t boff = static_cast<size_t>(b) * Q8_0_BYTES;
#ifndef LMHEAD_NO_PREFETCH
                if (b + 8 < nb) {
                    const size_t poff = static_cast<size_t>(b + 8) * Q8_0_BYTES;
                    _mm_prefetch(reinterpret_cast<const char*>(w0 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w1 + poff), _MM_HINT_T0);
                }
#endif
                const uint8_t* p0 = w0 + boff;
                const uint8_t* p1 = w1 + boff;
                const __m256i qw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 2));
                const __m256i qw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 2));
                const __m256i aq0 = _mm256_sign_epi8(qw0, qw0);
                const __m256i aq1 = _mm256_sign_epi8(qw1, qw1);
                const float d0 = lut[rd16(p0)], d1 = lut[rd16(p1)];

                for (int jj = 0; jj < jc; ++jj) {
                    const int j = j0 + jj;
                    const block_q8_0* xj = xqBatch + static_cast<size_t>(j) * nb + b;
                    const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xj->qs));
                    const float ydb = yd[static_cast<size_t>(j) * nb + b];
                    const __m256 qf0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aq0, _mm256_sign_epi8(qy, qw0)), ones));
                    const __m256 qf1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aq1, _mm256_sign_epi8(qy, qw1)), ones));
                    const __m256 dv0 = _mm256_set1_ps(d0 * ydb);
                    const __m256 dv1 = _mm256_set1_ps(d1 * ydb);
#if defined(__FMA__)
                    a0[jj] = _mm256_fmadd_ps(dv0, qf0, a0[jj]);
                    a1[jj] = _mm256_fmadd_ps(dv1, qf1, a1[jj]);
#else
                    a0[jj] = _mm256_add_ps(_mm256_mul_ps(dv0, qf0), a0[jj]);
                    a1[jj] = _mm256_add_ps(_mm256_mul_ps(dv1, qf1), a1[jj]);
#endif
                }
            }
            for (int jj = 0; jj < jc; ++jj) {
                const int j = j0 + jj;
                const float v0 = hsum_ps(a0[jj]), v1 = hsum_ps(a1[jj]);
                if (logitsBatch && logitsBatch[j]) {
                    float* dst = logitsBatch[j];
                    dst[rr + 0] = v0; dst[rr + 1] = v1;
                }
                if (j == 0) sum += (double)v0 + (double)v1;
            }
        }
        r = rr;
        }
    }
#endif
    for (; r < end; ++r) {
        const uint8_t* w = q8Weights + static_cast<size_t>(r) * rowBytes;
        for (int j = 0; j < bc; ++j) {
            const float v = dot_q8_0_q8_0(w, xqBatch + static_cast<size_t>(j) * nb, nb);
            if (logitsBatch && logitsBatch[j]) logitsBatch[j][r] = v;
            if (j == 0) sum += static_cast<double>(v);
        }
    }
    return sum;
}

double run_slice_q8_0_subset(const uint8_t* q8Weights, const block_q8_0* xq,
                             const uint32_t* rowIndices, int subsetCount,
                             int nb, int t, int nthreads, float* outLogits) {
    const int base = (subsetCount * t) / nthreads;
    const int end  = (subsetCount * (t + 1)) / nthreads;
    const size_t rowBytes = static_cast<size_t>(nb) * Q8_0_BYTES;
    double sum = 0.0;
    for (int i = base; i < end; ++i) {
        const uint8_t* w = q8Weights + static_cast<size_t>(rowIndices[i]) * rowBytes;
        const float v = dot_q8_0_q8_0(w, xq, nb);
        if (outLogits) outLogits[i] = v;
        sum += static_cast<double>(v);
    }
    return sum;
}

void quantize_q8_K(const float* x, block_q8_K* out, int n) {
    const int nb = n / QK_K;
    for (int b = 0; b < nb; ++b) {
        // `max` is the SIGNED value whose absolute value is the block maximum.
        // Ties keep the first occurrence (strict `>`), exactly as ggml does.
        float max = 0.0f, amax = 0.0f;
        for (int i = 0; i < QK_K; ++i) {
            const float ax = std::fabs(x[i]);
            if (ax > amax) { amax = ax; max = x[i]; }
        }
        block_q8_K& y = out[b];
        if (amax == 0.0f) {
            // ggml sets d=0 and zeroes qs; it leaves bsums untouched because
            // d=0 makes them irrelevant. Zeroing the whole block is equivalent
            // and keeps the buffer deterministic for reused scratch storage.
            std::memset(&y, 0, sizeof(y));
            x += QK_K;
            continue;
        }
        const float iscale = -127.0f / max;
        y.d = 1.0f / iscale;
        for (int i = 0; i < QK_K; ++i) {
            const int v = nearest_int_rne(iscale * x[i]);
            y.qs[i] = static_cast<int8_t>(std::min(127, v)); // MIN upper only
        }
        // Signed per-16-group sums (the -32 Q6_K zero-point correction reads
        // these in the integer dot kernel). ggml stores the int32 sum directly.
        for (int j = 0; j < NSCALES; ++j) {
            int s = 0;
            for (int l = 0; l < 16; ++l) s += static_cast<int>(y.qs[j * 16 + l]);
            y.bsums[j] = static_cast<int16_t>(s);
        }
        x += QK_K;
    }
}

// --------------------------------------------------------------- scalar dot
float dot_q6_K_q8_K_scalar(const uint8_t* q6, const block_q8_K* y, int nb) {
    double total = 0.0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = q6 + static_cast<size_t>(i) * Q6K_BYTES;
        int8_t  q[QK_K];
        int8_t  sc[NSCALES];
        float   d;
        unpack_q6(p, q, sc, d);
        const double dd = static_cast<double>(d) * static_cast<double>(y[i].d);
        double s = 0.0;
        for (int j = 0; j < NSCALES; ++j) {
            int part = 0;
            for (int l = 0; l < 16; ++l)
                part += static_cast<int>(q[j * 16 + l]) *
                        static_cast<int>(y[i].qs[j * 16 + l]);
            s += static_cast<double>(sc[j]) * static_cast<double>(part);
        }
        total += dd * s;
    }
    return static_cast<float>(total);
}

// =============================================================================
// AVX2 backend -- canonical ggml_vec_dot_q6_K_q8_K integer dot.
// =============================================================================
#if (defined(__AVX2__) && !defined(LMHEAD_FORCE_SSE) && !defined(LMHEAD_FORCE_SCALAR))

static inline float hsum8( __m256 v) {
    alignas(32) float t[8];
    _mm256_store_ps(t, v);
    return ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
}

static float dot_impl_avx2(const uint8_t* q6, const block_q8_K* y, int nb) {
    const float* lut = get_f16_lut();
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i m64 = _mm256_set1_epi8(-64);

    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(),
                      _mm256_setzero_ps(), _mm256_setzero_ps() };

    for (int i = 0; i < nb; ++i) {
        // Keep the streaming load pipeline fed (210-byte stride, 4 blocks ahead).
        // _mm_prefetch is available in both MSVC and GCC/Clang immintrin.h.
#ifndef LMHEAD_NO_PREFETCH
        if (i + 4 < nb)
            _mm_prefetch(reinterpret_cast<const char*>(
                q6 + static_cast<size_t>(i + 4) * Q6K_BYTES), _MM_HINT_T0);
#endif
        const uint8_t* p = q6 + static_cast<size_t>(i) * Q6K_BYTES;
        const float d = y[i].d * lut[rd16(p + 208)];

        const uint8_t*  ql = p;
        const uint8_t*  qh = p + 128;
        const __m128i scales = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(p + 192));

        // -32 zero-point correction, precomputed from the Q8_K block sums.
        const __m256i q8sums = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(y[i].bsums));
        const __m256i scales16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub = _mm256_slli_epi32(
            _mm256_madd_epi16(q8sums, scales16), 5); // <<5 == *32

        __m256i sumi = _mm256_setzero_si256();
        int is = 0;
        for (int j = 0; j < 2; ++j) {
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql)); ql += 32;
            const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql)); ql += 32;
            const __m256i bh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh)); qh += 32;

            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(bh, m3),  4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(bh, m12), 2);
            const __m256i h2 = _mm256_and_si256(bh, m48);
            const __m256i h3 = _mm256_srli_epi16(_mm256_and_si256(bh, m64), 2);

            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(b1, m15), h0);
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b2, m15), h1);
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m15), h2);
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m15), h3);

            const int8_t* q8 = y[i].qs + j * 128;
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8)); q8 += 32;

            __m256i p0 = _mm256_maddubs_epi16(q0, a0); // unsigned Q6 * signed Q8
            __m256i p1 = _mm256_maddubs_epi16(q1, a1);
            __m256i p2 = _mm256_maddubs_epi16(q2, a2);
            __m256i p3 = _mm256_maddubs_epi16(q3, a3);

            const __m128i s0 = _mm_shuffle_epi8(scales, scale_shuffle(is + 0));
            const __m128i s1 = _mm_shuffle_epi8(scales, scale_shuffle(is + 1));
            const __m128i s2 = _mm_shuffle_epi8(scales, scale_shuffle(is + 2));
            const __m128i s3 = _mm_shuffle_epi8(scales, scale_shuffle(is + 3));
            is += 4;

            p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s0), p0);
            p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s1), p1);
            p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s2), p2);
            p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s3), p3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p2, p3));
        }

        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        const __m256 dv = _mm256_set1_ps(d);
        const __m256 sv = _mm256_cvtepi32_ps(sumi);
        __m256& a = acc[i & 3]; // 4 independent chains -> shorter dependency
#if defined(__FMA__)
        a = _mm256_fmadd_ps(dv, sv, a);
#else
        a = _mm256_add_ps(_mm256_mul_ps(dv, sv), a);
#endif
    }
    return hsum8(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]),
                               _mm256_add_ps(acc[2], acc[3])));
}

#elif (defined(__SSSE3__) && defined(__SSE4_1__) && \
       !defined(LMHEAD_FORCE_SCALAR))

// 128-bit twin of the AVX2 kernel (ggml's SSE branch); identical unpack,
// scale shuffle and bsums correction, two 128-bit accumulators.
static inline float hsum8_sse(__m128 a, __m128 b) {
    alignas(16) float t[4], u[4];
    _mm_store_ps(t, a);
    _mm_store_ps(u, b);
    return ((t[0] + t[1]) + (t[2] + t[3])) + ((u[0] + u[1]) + (u[2] + u[3]));
}

static float dot_impl_sse(const uint8_t* q6, const block_q8_K* y, int nb) {
    const __m128i m3  = _mm_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m128i m12 = _mm_set1_epi8(12);
    const __m128i m48 = _mm_set1_epi8(48);
    const __m128i m64 = _mm_set1_epi8(-64);

    __m128 acc0[4] = { _mm_setzero_ps(), _mm_setzero_ps(),
                       _mm_setzero_ps(), _mm_setzero_ps() };
    __m128 acc1[4] = { _mm_setzero_ps(), _mm_setzero_ps(),
                       _mm_setzero_ps(), _mm_setzero_ps() };

    for (int i = 0; i < nb; ++i) {
#ifndef LMHEAD_NO_PREFETCH
        if (i + 4 < nb)
            _mm_prefetch(reinterpret_cast<const char*>(
                q6 + static_cast<size_t>(i + 4) * Q6K_BYTES), _MM_HINT_T0);
#endif
        const uint8_t* p = q6 + static_cast<size_t>(i) * Q6K_BYTES;
        const float d = y[i].d * half_to_float(rd16(p + 208));

        const uint8_t*  ql = p;
        const uint8_t*  qh = p + 128;
        const __m128i scales = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(p + 192));

        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[i].bsums));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[i].bsums + 8));
        const __m128i sub0 = _mm_slli_epi32(
            _mm_madd_epi16(b0, _mm_cvtepi8_epi16(scales)), 5);
        const __m128i sub1 = _mm_slli_epi32(
            _mm_madd_epi16(b1, _mm_cvtepi8_epi16(_mm_srli_si128(scales, 8))), 5);

        __m128i sum0 = _mm_setzero_si128();
        __m128i sum1 = _mm_setzero_si128();
        int is = 0;
        for (int j = 0; j < 2; ++j) {
            const __m128i h0v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh)); qh += 16;
            const __m128i h1v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh)); qh += 16;

            const __m128i h_0 = _mm_slli_epi16(_mm_and_si128(h0v, m3),  4);
            const __m128i h_1 = _mm_slli_epi16(_mm_and_si128(h1v, m3),  4);
            const __m128i h_2 = _mm_slli_epi16(_mm_and_si128(h0v, m12), 2);
            const __m128i h_3 = _mm_slli_epi16(_mm_and_si128(h1v, m12), 2);
            const __m128i h_4 = _mm_and_si128(h0v, m48);
            const __m128i h_5 = _mm_and_si128(h1v, m48);
            const __m128i h_6 = _mm_srli_epi16(_mm_and_si128(h0v, m64), 2);
            const __m128i h_7 = _mm_srli_epi16(_mm_and_si128(h1v, m64), 2);

            const __m128i l1_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql)); ql += 16;
            const __m128i l1_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql)); ql += 16;
            const __m128i l2_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql)); ql += 16;
            const __m128i l2_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql)); ql += 16;

            const __m128i q_0 = _mm_or_si128(_mm_and_si128(l1_0, m15), h_0);
            const __m128i q_1 = _mm_or_si128(_mm_and_si128(l1_1, m15), h_1);
            const __m128i q_2 = _mm_or_si128(_mm_and_si128(l2_0, m15), h_2);
            const __m128i q_3 = _mm_or_si128(_mm_and_si128(l2_1, m15), h_3);
            const __m128i q_4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1_0, 4), m15), h_4);
            const __m128i q_5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1_1, 4), m15), h_5);
            const __m128i q_6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l2_0, 4), m15), h_6);
            const __m128i q_7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l2_1, 4), m15), h_7);

            const int8_t* q8 = y[i].qs + j * 128;
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)); q8 += 16;
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)); q8 += 16;
            const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)); q8 += 16;
            const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)); q8 += 16;
            const __m128i a4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)); q8 += 16;
            const __m128i a5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)); q8 += 16;
            const __m128i a6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)); q8 += 16;
            const __m128i a7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)); q8 += 16;

            __m128i p0 = _mm_maddubs_epi16(q_0, a0);
            __m128i p1 = _mm_maddubs_epi16(q_1, a1);
            __m128i p2 = _mm_maddubs_epi16(q_2, a2);
            __m128i p3 = _mm_maddubs_epi16(q_3, a3);
            __m128i p4 = _mm_maddubs_epi16(q_4, a4);
            __m128i p5 = _mm_maddubs_epi16(q_5, a5);
            __m128i p6 = _mm_maddubs_epi16(q_6, a6);
            __m128i p7 = _mm_maddubs_epi16(q_7, a7);

            const __m128i s0 = _mm_shuffle_epi8(scales, scale_shuffle(is + 0));
            const __m128i s1 = _mm_shuffle_epi8(scales, scale_shuffle(is + 1));
            const __m128i s2 = _mm_shuffle_epi8(scales, scale_shuffle(is + 2));
            const __m128i s3 = _mm_shuffle_epi8(scales, scale_shuffle(is + 3));
            is += 4;

            p0 = _mm_madd_epi16(_mm_cvtepi8_epi16(s0), p0);
            p1 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(s0, 8)), p1);
            p2 = _mm_madd_epi16(_mm_cvtepi8_epi16(s1), p2);
            p3 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(s1, 8)), p3);
            p4 = _mm_madd_epi16(_mm_cvtepi8_epi16(s2), p4);
            p5 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(s2, 8)), p5);
            p6 = _mm_madd_epi16(_mm_cvtepi8_epi16(s3), p6);
            p7 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(s3, 8)), p7);

            sum0 = _mm_add_epi32(sum0, _mm_add_epi32(p0, p2));
            sum1 = _mm_add_epi32(sum1, _mm_add_epi32(p1, p3));
            sum0 = _mm_add_epi32(sum0, _mm_add_epi32(p4, p6));
            sum1 = _mm_add_epi32(sum1, _mm_add_epi32(p5, p7));
        }

        sum0 = _mm_sub_epi32(sum0, sub0);
        sum1 = _mm_sub_epi32(sum1, sub1);
        const __m128 dv = _mm_set1_ps(d);
        __m128& a0 = acc0[i & 3];
        __m128& a1 = acc1[i & 3];
        a0 = _mm_add_ps(_mm_mul_ps(dv, _mm_cvtepi32_ps(sum0)), a0);
        a1 = _mm_add_ps(_mm_mul_ps(dv, _mm_cvtepi32_ps(sum1)), a1);
    }
    __m128 s0 = _mm_add_ps(_mm_add_ps(acc0[0], acc0[1]),
                           _mm_add_ps(acc0[2], acc0[3]));
    __m128 s1 = _mm_add_ps(_mm_add_ps(acc1[0], acc1[1]),
                           _mm_add_ps(acc1[2], acc1[3]));
    return hsum8_sse(s0, s1);
}

#endif // backend

float dot_q6_K_q8_K(const uint8_t* q6, const block_q8_K* q8, int nb) {
#if (defined(__AVX2__) && !defined(LMHEAD_FORCE_SSE) && !defined(LMHEAD_FORCE_SCALAR))
    return dot_impl_avx2(q6, q8, nb);
#elif (defined(__SSSE3__) && defined(__SSE4_1__) && !defined(LMHEAD_FORCE_SCALAR))
    return dot_impl_sse(q6, q8, nb);
#else
    return dot_q6_K_q8_K_scalar(q6, q8, nb);
#endif
}

// -------------------------------------------------------------- row dispatch
// =============================================================================
// Direct Q3_K x Q8_K dot -- zero-copy over GGUF block_q3_K (110 B).
// Layout (verified against ggml quantize_row_q3_K_ref / dequantize_row_q3_K):
//   hmask byte = e % 32, bit = e / 32          (all 256 high bits used once)
//   qs   byte = 32 + (e/128)*32 + (e%32), shift = ((e/32)%4)*2
//   scale index = e / 16, decoded from 12 packed 6-bit bytes
//   q3 = qraw - 4*(1 - hm); dot = d_q3*d_q8*SUM(sc*q3*q8)
// =============================================================================
static inline void q3_scales(const uint8_t* p, uint32_t sw[4]) {
    const uint32_t a0 = (uint32_t)p[96]  | ((uint32_t)p[97]  << 8) |
                        ((uint32_t)p[98]  << 16) | ((uint32_t)p[99]  << 24);
    const uint32_t a1 = (uint32_t)p[100] | ((uint32_t)p[101] << 8) |
                        ((uint32_t)p[102] << 16) | ((uint32_t)p[103] << 24);
    const uint32_t a2 = (uint32_t)p[104] | ((uint32_t)p[105] << 8) |
                        ((uint32_t)p[106] << 16) | ((uint32_t)p[107] << 24);
    const uint32_t k1 = 0x03030303u, k2 = 0x0f0f0f0fu;
    sw[0] = (a0 & k2) | (((a2 >> 0) & k1) << 4);
    sw[1] = (a1 & k2) | (((a2 >> 2) & k1) << 4);
    sw[2] = ((a0 >> 4) & k2) | (((a2 >> 4) & k1) << 4);
    sw[3] = ((a1 >> 4) & k2) | (((a2 >> 6) & k1) << 4);
}
static inline int q3_scale(const uint32_t sw[4], int j) {
    return static_cast<int8_t>((sw[j >> 2] >> ((j & 3) * 8)) & 0xffu) - 32;
}

float dot_q3_K_q8_K_scalar(const uint8_t* q3, const block_q8_K* y, int nb) {
    double total = 0.0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = q3 + static_cast<size_t>(i) * Q3K_BYTES;
        uint32_t sw[4]; q3_scales(p, sw);
        double s = 0.0;
        for (int j = 0; j < NSCALES; ++j) {
            const int t = j / 2, sub = j & 1;
            const uint8_t* qb = p + 32 + (t / 4) * 32 + sub * 16;
            const uint8_t* hb = p + sub * 16;
            const int shift = (t & 3) * 2;
            const int sc = q3_scale(sw, j);
            for (int l = 0; l < 16; ++l) {
                const int qraw = (qb[l] >> shift) & 3;
                const int q = qraw - ((hb[l] >> t & 1) ? 0 : 4);
                s += (double)sc * q * y[i].qs[j * 16 + l];
            }
        }
        total += (double)y[i].d * half_to_float(rd16(p + 108)) * s; // Q3_K d is at 108, not Q6_K's 208
    }
    return static_cast<float>(total);
}

#if (defined(__AVX2__) && !defined(LMHEAD_FORCE_SSE) && !defined(LMHEAD_FORCE_SCALAR))
// 32 elements per iteration (both 16-element sub-blocks of one t group).
static float dot_impl_q3k_avx2(const uint8_t* q3, const block_q8_K* y, int nb) {
    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m80 = _mm256_set1_epi8(static_cast<char>(0x80));
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = q3 + static_cast<size_t>(i) * Q3K_BYTES;
        uint32_t sw[4]; q3_scales(p, sw);
        __m256i ia = _mm256_setzero_si256();
        int corr = 0;
        for (int t = 0; t < 8; ++t) {
            const __m128i shQ = _mm_cvtsi32_si128((t & 3) * 2);
            const __m128i shH = _mm_cvtsi32_si128(7 - t);
            __m256i qb   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 + (t >> 2) * 32));
            __m256i qraw = _mm256_and_si256(_mm256_srl_epi16(qb, shQ), m3);
            __m256i q8   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + t * 32));
            __m256i P    = _mm256_maddubs_epi16(qraw, q8);
            __m256i hb   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            __m256i hm01 = _mm256_srli_epi16(
                _mm256_and_si256(_mm256_sll_epi16(hb, shH), m80), 7);
            __m256i H    = _mm256_maddubs_epi16(hm01, q8);
            const int j0 = t * 2, j1 = j0 + 1;
            const int sc0 = q3_scale(sw, j0), sc1 = q3_scale(sw, j1);
            const __m256i sv = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(sc0))),
                _mm_set1_epi16(static_cast<short>(sc1)), 1);
            ia = _mm256_add_epi32(ia, _mm256_madd_epi16(P, sv));
            ia = _mm256_add_epi32(ia, _mm256_madd_epi16(_mm256_slli_epi16(H, 2), sv));
            corr -= 4 * (int)y[i].bsums[j0] * sc0 + 4 * (int)y[i].bsums[j1] * sc1;
        }
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), ia);
        int s = corr;
        for (int k = 0; k < 8; ++k) s += tmp[k];
        const float d = y[i].d * half_to_float(rd16(p + 108)); // Q3_K d at 108
        acc[i & 3] += d * (float)s;
    }
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

#elif (defined(__SSSE3__) && defined(__SSE4_1__) && !defined(LMHEAD_FORCE_SCALAR))
// 16 elements per iteration (one 16-element sub-block).
static float dot_impl_q3k_sse(const uint8_t* q3, const block_q8_K* y, int nb) {
    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    const __m128i m3  = _mm_set1_epi8(3);
    const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = q3 + static_cast<size_t>(i) * Q3K_BYTES;
        uint32_t sw[4]; q3_scales(p, sw);
        __m128i ia = _mm_setzero_si128();
        int corr = 0;
        for (int t = 0; t < 8; ++t) {
            const __m128i shQ = _mm_cvtsi32_si128((t & 3) * 2);
            const __m128i shH = _mm_cvtsi32_si128(7 - t);
            for (int sub = 0; sub < 2; ++sub) {
                const int j = t * 2 + sub;
                __m128i qb   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32 + (t >> 2) * 32 + sub * 16));
                __m128i qraw = _mm_and_si128(_mm_srl_epi16(qb, shQ), m3);
                __m128i q8   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[i].qs + j * 16));
                __m128i P    = _mm_maddubs_epi16(qraw, q8);
                __m128i hb   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + sub * 16));
                __m128i hm01 = _mm_srli_epi16(_mm_and_si128(_mm_sll_epi16(hb, shH), m80), 7);
                __m128i H    = _mm_maddubs_epi16(hm01, q8);
                const __m128i sv = _mm_set1_epi16(static_cast<short>(q3_scale(sw, j)));
                ia = _mm_add_epi32(ia, _mm_madd_epi16(P, sv));
                ia = _mm_add_epi32(ia, _mm_madd_epi16(_mm_slli_epi16(H, 2), sv));
                corr -= 4 * (int)y[i].bsums[j] * q3_scale(sw, j);
            }
        }
        alignas(16) int32_t tmp[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(tmp), ia);
        int s = corr;
        for (int k = 0; k < 4; ++k) s += tmp[k];
        const float d = y[i].d * half_to_float(rd16(p + 108)); // Q3_K d at 108
        acc[i & 3] += d * (float)s;
    }
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}
#endif

float dot_q3_K_q8_K(const uint8_t* q3, const block_q8_K* q8, int nb) {
#if (defined(__AVX2__) && !defined(LMHEAD_FORCE_SSE) && !defined(LMHEAD_FORCE_SCALAR))
    return dot_impl_q3k_avx2(q3, q8, nb);
#elif (defined(__SSSE3__) && defined(__SSE4_1__) && !defined(LMHEAD_FORCE_SCALAR))
    return dot_impl_q3k_sse(q3, q8, nb);
#else
    return dot_q3_K_q8_K_scalar(q3, q8, nb);
#endif
}

double run_slice_q3K(const uint8_t* q3Weights, const block_q8_K* xq, int rows,
                     int nb, int t, int nthreads, float* logits) {
    const std::pair<int, int> b = slice_bounds(rows, t, nthreads);
    double sum = 0.0;
    for (int r = b.first; r < b.second; ++r) {
        const uint8_t* w = q3Weights + static_cast<size_t>(r) * nb * Q3K_BYTES;
        const float v = dot_q3_K_q8_K(w, xq, nb);
        if (logits) logits[r] = v;
        sum += static_cast<double>(v);
    }
    return sum;
}

double run_slice(const uint8_t* weights, const block_q8_K* xq, int rows,
                 int nb, int t, int nthreads, float* logits) {
    const std::pair<int, int> b = slice_bounds(rows, t, nthreads);
    double sum = 0.0;
    for (int r = b.first; r < b.second; ++r) {
        const uint8_t* w = weights + static_cast<size_t>(r) * nb * Q6K_BYTES;
        const float v = dot_q6_K_q8_K(w, xq, nb);
        if (logits) logits[r] = v;
        sum += static_cast<double>(v);
    }
    return sum;
}

double parallel_sum(const uint8_t* weights, const block_q8_K* xq, int rows,
                    int nb, float* logits, int nthreads) {
    if (nthreads <= 1 || rows <= 0)
        return run_slice(weights, xq, rows, nb, 0, 1, logits);

    const int nt = std::min(nthreads, std::max(1, rows));
    std::vector<std::thread> ths;
    ths.reserve(nt);
    std::vector<double> partial(static_cast<size_t>(nt), 0.0);
    for (int t = 0; t < nt; ++t) {
        ths.emplace_back([&, t]() {
            partial[t] = run_slice(weights, xq, rows, nb, t, nt, logits);
        });
    }
    for (auto& th : ths) th.join();
    double total = 0.0;
    for (int t = 0; t < nt; ++t) total += partial[t];
    return total;
}

// --------------------------------------------------------- persistent pool
Dispatch::Dispatch(int nthreads)
    : nthreads_(std::max(1, nthreads)), slots_(nullptr) {
    slots_ = new Slot[nthreads_];
    threads_.reserve(static_cast<size_t>(std::max(0, nthreads_ - 1)));
    // Worker pool runs slices 1..nthreads_-1 while the caller runs slice 0,
    // avoiding an idle/spinning extra OS thread on the 8-core target.
    for (int t = 1; t < nthreads_; ++t)
        threads_.emplace_back(&Dispatch::worker, this, t);
}

Dispatch::~Dispatch() {
    stop_.store(true, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release);
    for (std::thread& th : threads_) if (th.joinable()) th.join();
    delete[] slots_;
}

void Dispatch::worker(int t) {
    Slot& s = slots_[t];
    int seen = 0;
    int idle = 0;
    while (!stop_.load(std::memory_order_acquire)) {
        const int g = s.go.load(std::memory_order_acquire);
        if (g == seen) {
            // Bounded spin-then-sleep backoff: on the 8-core target the
            // generation changes immediately so no thread ever sleeps; on an
            // oversubscribed host idle workers stop burning cores.
            if (++idle < 64) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                idle = 0;
            }
            continue;
        }
        idle = 0;
        seen = g;
        // No atomics, locks or allocation inside the row loop.
        double p = 0.0;
        if (s.mode == 1) {
            p = run_slice_q3K(s.w, s.q, s.rows, s.nb, t, nthreads_, s.logits);
        } else if (s.mode == 2) {
            p = run_slice_q8_0(s.w, s.q8, s.rows, s.nb, t, nthreads_, s.logits);
        } else if (s.mode == 3) {
            p = run_slice_q8_0_batch(s.w, s.q8, s.batchCount, s.rows, s.nb, t, nthreads_, s.logitsBatch);
        } else if (s.mode == 4) {
            p = run_slice_q8_0_subset(s.w, s.q8, s.subsetRows, s.rows, s.nb, t, nthreads_, s.logits);
        } else {
            p = run_slice(s.w, s.q, s.rows, s.nb, t, nthreads_, s.logits);
        }
        s.partial = p;
        s.ack.store(g, std::memory_order_release);
    }
}

double Dispatch::run(const uint8_t* weights, const block_q8_K* xq, int rows,
                     int nb, float* logits) {
    const int g = gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        s.w = weights; s.q = xq; s.q8 = nullptr; s.rows = rows; s.nb = nb;
        s.logits = logits; s.logitsBatch = nullptr; s.subsetRows = nullptr; s.batchCount = 1;
        s.g = g; s.mode = 0;
        s.go.store(g, std::memory_order_release);
    }
    double total = run_slice(weights, xq, rows, nb, 0, nthreads_, logits);
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        while (s.ack.load(std::memory_order_acquire) < g)
            std::this_thread::yield();
        total += s.partial;
    }
    return total;
}

double Dispatch::runQ3K(const uint8_t* q3Weights, const block_q8_K* xq, int rows,
                        int nb, float* logits) {
    const int g = gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        s.w = q3Weights; s.q = xq; s.q8 = nullptr; s.rows = rows; s.nb = nb;
        s.logits = logits; s.logitsBatch = nullptr; s.subsetRows = nullptr; s.batchCount = 1;
        s.g = g; s.mode = 1;
        s.go.store(g, std::memory_order_release);
    }
    double total = run_slice_q3K(q3Weights, xq, rows, nb, 0, nthreads_, logits);
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        while (s.ack.load(std::memory_order_acquire) < g)
            std::this_thread::yield();
        total += s.partial;
    }
    return total;
}

double Dispatch::runQ8_0(const uint8_t* q8Weights, const block_q8_0* xq, int rows,
                         int nb, float* logits) {
    const int g = gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        s.w = q8Weights; s.q = nullptr; s.q8 = xq; s.rows = rows; s.nb = nb;
        s.logits = logits; s.logitsBatch = nullptr; s.subsetRows = nullptr; s.batchCount = 1;
        s.g = g; s.mode = 2;
        s.go.store(g, std::memory_order_release);
    }
    double total = run_slice_q8_0(q8Weights, xq, rows, nb, 0, nthreads_, logits);
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        while (s.ack.load(std::memory_order_acquire) < g)
            std::this_thread::yield();
        total += s.partial;
    }
    return total;
}

double Dispatch::runQ8_0Batch(const uint8_t* q8Weights, const block_q8_0* xqBatch,
                              int batchCount, int rows, int nb, float* const* logitsBatch) {
    const int g = gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        s.w = q8Weights; s.q = nullptr; s.q8 = xqBatch; s.rows = rows; s.nb = nb;
        s.logits = nullptr; s.logitsBatch = logitsBatch; s.subsetRows = nullptr; s.batchCount = batchCount;
        s.g = g; s.mode = 3;
        s.go.store(g, std::memory_order_release);
    }
    double total = run_slice_q8_0_batch(q8Weights, xqBatch, batchCount, rows, nb, 0, nthreads_, logitsBatch);
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        while (s.ack.load(std::memory_order_acquire) < g)
            std::this_thread::yield();
        total += s.partial;
    }
    return total;
}

void Dispatch::runQ8_0Subset(const uint8_t* q8Weights, const block_q8_0* xq,
                             const uint32_t* rowIndices, int subsetCount, int nb,
                             float* outLogits) {
    const int g = gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        s.w = q8Weights; s.q = nullptr; s.q8 = xq; s.rows = subsetCount; s.nb = nb;
        s.logits = outLogits; s.logitsBatch = nullptr; s.subsetRows = rowIndices; s.batchCount = 1;
        s.g = g; s.mode = 4;
        s.go.store(g, std::memory_order_release);
    }
    run_slice_q8_0_subset(q8Weights, xq, rowIndices, subsetCount, nb, 0, nthreads_, outLogits);
    for (int t = 1; t < nthreads_; ++t) {
        Slot& s = slots_[t];
        while (s.ack.load(std::memory_order_acquire) < g)
            std::this_thread::yield();
    }
}

// ------------------------------------------------------------- DirectQ3KHead
DirectQ3KHead::DirectQ3KHead(int nthreads) : pool_(nthreads) {}
DirectQ3KHead::~DirectQ3KHead() = default;

double DirectQ3KHead::Dispatch(const uint8_t* q3Weights, const float* hidden,
                               int rows, int dim, float* logits) {
    if (!q3Weights || !hidden || dim <= 0 || rows <= 0 || dim % QK_K != 0) return 0.0;
    const int nb = dim / QK_K;
    if ((int)xq_.size() != nb) xq_.resize(static_cast<size_t>(nb));
    // Quantize the hidden vector ONCE per token (negligible: 16 x 292 B).
    quantize_q8_K(hidden, xq_.data(), dim);
    return pool_.runQ3K(q3Weights, xq_.data(), rows, nb, logits);
}

size_t DirectQ3KHead::scratchBytes(int dim, int nthreads) {
    return static_cast<size_t>(dim / QK_K) * sizeof(block_q8_K) +
           static_cast<size_t>(nthreads) * 128 + 4096;
}

// ------------------------------------------------------------- DirectQ6KHead
DirectQ6KHead::DirectQ6KHead(int nthreads) : pool_(nthreads) {}
DirectQ6KHead::~DirectQ6KHead() = default;

double DirectQ6KHead::Dispatch(const uint8_t* q6Weights, const float* hidden,
                               int rows, int dim, float* logits) {
    if (!q6Weights || !hidden || dim <= 0 || rows <= 0 || dim % QK_K != 0) return 0.0;
    const int nb = dim / QK_K;
    if ((int)xq_.size() != nb) xq_.resize(static_cast<size_t>(nb));
    // Quantize the hidden vector ONCE per token, exactly as ggml b29c606 does
    // for the Q8_K side of ggml_mul_mat(Q6_K(output.weight), hidden).
    quantize_q8_K(hidden, xq_.data(), dim);
    // Dispatch::run() is the Q6_K x Q8_K integer path (runQ3K() is NOT used).
    return pool_.run(q6Weights, xq_.data(), rows, nb, logits);
}

size_t DirectQ6KHead::scratchBytes(int dim, int nthreads) {
    return static_cast<size_t>(dim / QK_K) * sizeof(block_q8_K) +
           static_cast<size_t>(nthreads) * 128 + 4096;
}

// ------------------------------------------------------------ DirectQ8_0Head
DirectQ8_0Head::DirectQ8_0Head(int nthreads) : pool_(nthreads) {}
DirectQ8_0Head::~DirectQ8_0Head() = default;

double DirectQ8_0Head::Dispatch(const uint8_t* q8Weights, const float* hidden,
                                int rows, int dim, float* logits) {
    if (!q8Weights || !hidden || dim <= 0 || rows <= 0 || dim % QK8_0 != 0) return 0.0;
    const int nb = dim / QK8_0;
    if ((int)xq_.size() != nb) xq_.resize(static_cast<size_t>(nb));
    quantize_q8_0(hidden, xq_.data(), dim);
    return pool_.runQ8_0(q8Weights, xq_.data(), rows, nb, logits);
}

void DirectQ8_0Head::DispatchBatch(const uint8_t* q8Weights, const float* const* hiddens,
                                   int batchCount, int rows, int dim, float* const* logitsBatch) {
    if (!q8Weights || !hiddens || batchCount <= 0 || dim <= 0 || rows <= 0 || dim % QK8_0 != 0) return;
    if (batchCount == 1) {
        Dispatch(q8Weights, hiddens[0], rows, dim, logitsBatch ? logitsBatch[0] : nullptr);
        return;
    }
    const int bc = std::min(batchCount, 16);
    const int nb = dim / QK8_0;
    if ((int)xq_.size() < bc * nb) xq_.resize(static_cast<size_t>(bc) * nb);
    for (int j = 0; j < bc; ++j) {
        quantize_q8_0(hiddens[j], xq_.data() + static_cast<size_t>(j) * nb, dim);
    }
    pool_.runQ8_0Batch(q8Weights, xq_.data(), bc, rows, nb, logitsBatch);
}

void DirectQ8_0Head::DispatchSubset(const uint8_t* q8Weights, const float* hidden,
                                    const uint32_t* rowIndices, int subsetCount, int dim,
                                    float* outLogits) {
    if (!q8Weights || !hidden || !rowIndices || subsetCount <= 0 || dim <= 0 || dim % QK8_0 != 0) return;
    const int nb = dim / QK8_0;
    if ((int)xq_.size() != nb) xq_.resize(static_cast<size_t>(nb));
    quantize_q8_0(hidden, xq_.data(), dim);
    pool_.runQ8_0Subset(q8Weights, xq_.data(), rowIndices, subsetCount, nb, outLogits);
}

size_t DirectQ8_0Head::scratchBytes(int dim, int nthreads) {
    return static_cast<size_t>(dim / QK8_0) * sizeof(block_q8_0) +
           static_cast<size_t>(nthreads) * 128 + 4096;
}

// ------------------------------------------------------------- convenience
double lm_head_sum(const uint8_t* weights, const float* x, int rows, int dim,
                   int nthreads, double* ms, float* logits) {
    const int nb = dim / QK_K;
    block_q8_K* xq = new (std::nothrow) block_q8_K[nb];
    if (!xq) { if (ms) *ms = 0; return 0.0; }

    auto t0 = std::chrono::high_resolution_clock::now();
    quantize_q8_K(x, xq, dim);
    const double sum = parallel_sum(weights, xq, rows, nb, logits, nthreads);
    auto t1 = std::chrono::high_resolution_clock::now();
    if (ms)
        *ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    delete[] xq;
    return sum;
}

} // namespace avx2
} // namespace lmhead
