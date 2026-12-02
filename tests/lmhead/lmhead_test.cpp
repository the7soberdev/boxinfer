// =============================================================================
// lmhead_test.cpp -- local g++ unit test + benchmark for src/lmhead/lmhead_avx2
//
// The scalar reference below is a verbatim port of the relevant functions in
// src/quant.cpp (HalfToFloat / MakeInput / MakeBlock / Dequant("Q6_K") /
// DotAVX2). It cannot be compiled on Linux directly because quant.cpp includes
// <windows.h>; the port preserves the exact arithmetic for parity checking.
//
// Usage:
//   g++ -O3 -std=c++17 -pthread -march=native -o /tmp/lmhead_test
//       tests/lmhead/lmhead_test.cpp src/lmhead/lmhead_avx2.cpp
//   /tmp/lmhead_test            # parity only (small memory)
//   /tmp/lmhead_test --bench    # parity + full 248,320-row benchmark
// =============================================================================
#include "../../src/lmhead/lmhead_avx2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace lmhead::avx2;

static int g_fail = 0;
static void Check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}
static void Report(const char* what, double rel, double limit) {
    std::printf("[%s] %-46s rel_l2=%.3e (limit %.1e)\n",
                rel < limit ? "PASS" : "FAIL", what, rel, limit);
    if (!(rel < limit)) ++g_fail;
}

// ---------------------------------------------------------------------------
// Verbatim ports from src/quant.h / src/quant.cpp (scalar FP32 reference).
// ---------------------------------------------------------------------------
static uint16_t RefRD16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}
static float RefHalfToFloat(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127 - 15;
            while ((mant & 0x400) == 0) { mant <<= 1; --exp; }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000 | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}
static std::vector<float> RefMakeInput(int n) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) v[i] = static_cast<float>(0.01 * ((i * 37) % 101) - 0.5);
    return v;
}
// Mirrors quant::MakeBlock("Q6_K", seed, 210).
static std::vector<uint8_t> RefMakeBlockQ6(uint64_t seed) {
    std::vector<uint8_t> b(Q6K_BYTES);
    uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (size_t i = 0; i < b.size(); ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        b[i] = static_cast<uint8_t>(x >> 33);
    }
    b[208] = 0x00; b[209] = 0x38; // finite half 0.25, as quant.cpp does
    return b;
}
// Mirrors quant::Dequant("Q6_K", p, out) from src/quant.cpp lines 130-153.
static void RefDequantQ6(const uint8_t* p, float* out) {
    const uint8_t* ql = p;
    const uint8_t* qh = p + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(p + 192);
    const float d = RefHalfToFloat(RefRD16(p + 208));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l +  0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            out[n + l +  0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            out[n + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            out[n + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            out[n + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        ql += 64; qh += 32; sc += 8;
    }
}

static double RelL2(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = a[i] - b[i];
        num += e * e;
        den += b[i] * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

// ---------------------------------------------------------------------------
// 1. Q8_K quantizer self-test
// ---------------------------------------------------------------------------
static void TestQuantizer() {
    constexpr int dim = 4096, nb = dim / QK_K;
    const std::vector<float> x = RefMakeInput(dim);
    std::vector<block_q8_K> q8(nb);
    quantize_q8_K(x.data(), q8.data(), dim);

    // (a) bsums are exact sums of qs.
    bool bsums_ok = true;
    for (int b = 0; b < nb; ++b)
        for (int j = 0; j < NSCALES; ++j) {
            int s = 0;
            for (int l = 0; l < 16; ++l) s += q8[b].qs[j * 16 + l];
            if (q8[b].bsums[j] != static_cast<int16_t>(s)) bsums_ok = false;
        }
    Check(bsums_ok, "Q8_K bsums == exact sums of qs (16 groups/block)");

    // (b) dequant(q8(x)) ~= x (expect ~1/127 relative from int8 rounding).
    std::vector<double> orig(x.begin(), x.end()), got(dim);
    std::vector<float> dq(QK_K);
    for (int b = 0; b < nb; ++b) {
        dequant_q8_K(q8[b], dq.data());
        for (int i = 0; i < QK_K; ++i) got[b * QK_K + i] = dq[i];
    }
    Report("Q8_K dequant vs original x", RelL2(got, orig), 1.0 / 100.0);
}

// ---------------------------------------------------------------------------
// 2. Block-level parity: SIMD integer dot vs quant.cpp scalar float dot.
// ---------------------------------------------------------------------------
static void TestBlockParity() {
    constexpr int N = 4096;
    std::vector<std::vector<uint8_t>> blocks;
    blocks.reserve(N);
    for (int i = 0; i < N; ++i) blocks.push_back(RefMakeBlockQ6(1000 + i * 7919));

    std::vector<double> simd(N), ref(N), scal(N);

    alignas(64) float w[QK_K], x[QK_K];
    for (int i = 0; i < N; ++i) {
        const auto in = RefMakeInput(QK_K); // varies only by index; add jitter
        for (int k = 0; k < QK_K; ++k)
            x[k] = in[k] + static_cast<float>(((i * 13 + k * 7) % 17) - 8) * 0.001f;
        block_q8_K q8;
        quantize_q8_K(x, &q8, QK_K);
        dequant_q8_K(q8, x);

        simd[i] = dot_q6_K_q8_K(blocks[i].data(), &q8, 1);
        scal[i] = dot_q6_K_q8_K_scalar(blocks[i].data(), &q8, 1);

        RefDequantQ6(blocks[i].data(), w);
        double s = 0.0;
        for (int k = 0; k < QK_K; ++k) s += static_cast<double>(w[k]) * x[k];
        ref[i] = s;
    }
    Report("SIMD Q6_K x Q8_K dot vs quant.cpp scalar (4096 blocks)", RelL2(simd, ref), 1e-5);
    Report("scalar integer dot vs quant.cpp scalar (4096 blocks)", RelL2(scal, ref), 1e-5);

    // Edge cases: zero d, saturating scales and q8 values.
    std::vector<double> es(3), er(3);
    for (int e = 0; e < 3; ++e) {
        auto b = RefMakeBlockQ6(777 + e);
        if (e == 0) { b[208] = 0; b[209] = 0; }                 // d = 0
        if (e == 1) std::memset(b.data() + 192, 127, 16);       // all scales max
        if (e == 2) std::memset(b.data() + 192, 0x80, 16);      // all scales -128
        std::vector<float> in(QK_K, 0.4f - 0.0001f * e);
        block_q8_K q8;
        quantize_q8_K(in.data(), &q8, QK_K);
        float dx[QK_K]; dequant_q8_K(q8, dx);
        es[e] = dot_q6_K_q8_K(b.data(), &q8, 1);
        RefDequantQ6(b.data(), w);
        double s = 0.0;
        for (int k = 0; k < QK_K; ++k) s += static_cast<double>(w[k]) * dx[k];
        er[e] = s;
    }
    Report("edge cases (d=0, sc=127, sc=-128)", RelL2(es, er), 1e-5);
}

// ---------------------------------------------------------------------------
// 3. Full-row parity on a large random weight buffer (2048 rows x 16 blocks).
// ---------------------------------------------------------------------------
static void TestRowParity() {
    constexpr int rows = 2048, dim = 4096, nb = dim / QK_K;
    std::vector<uint8_t> weights(static_cast<size_t>(rows) * nb * Q6K_BYTES);
    for (size_t off = 0; off < weights.size(); off += Q6K_BYTES) {
        auto b = RefMakeBlockQ6(424242 + off * 2654435761ull);
        std::memcpy(weights.data() + off, b.data(), Q6K_BYTES);
    }
    const std::vector<float> x = RefMakeInput(dim);
    std::vector<block_q8_K> q8(nb);
    quantize_q8_K(x.data(), q8.data(), dim);
    std::vector<float> xdq(dim);
    for (int b = 0; b < nb; ++b) {
        std::vector<float> t(QK_K); dequant_q8_K(q8[b], t.data());
        std::memcpy(xdq.data() + b * QK_K, t.data(), QK_K * sizeof(float));
    }

    std::vector<double> got(rows), ref(rows);
    std::vector<float> logits(rows);
    alignas(64) float row[dim];
    for (int r = 0; r < rows; ++r) {
        got[r] = dot_q6_K_q8_K(weights.data() + static_cast<size_t>(r) * nb * Q6K_BYTES,
                               q8.data(), nb);
        for (int b = 0; b < nb; ++b)
            RefDequantQ6(weights.data() + (static_cast<size_t>(r) * nb + b) * Q6K_BYTES,
                         row + b * QK_K);
        double s = 0.0;
        for (int i = 0; i < dim; ++i) s += static_cast<double>(row[i]) * xdq[i];
        ref[r] = s;
    }
    Report("2048 full rows vs quant.cpp scalar reference", RelL2(got, ref), 1e-5);

    // Dispatch (8 static slices) must reproduce the single-thread values.
    Dispatch pool(8);
    const double sum_pool = pool.run(weights.data(), q8.data(), rows, nb, logits.data());
    double sum_got = 0.0;
    for (int r = 0; r < rows; ++r) sum_got += got[r];
    const double rel_pool = std::fabs(sum_pool - sum_got) / std::fabs(sum_got);
    Report("Dispatch(8 slices) sum vs serial sum", rel_pool, 1e-6);
    bool logits_ok = true;
    for (int r = 0; r < rows; ++r)
        if (std::fabs(logits[r] - static_cast<float>(got[r])) > 1e-5f) logits_ok = false;
    Check(logits_ok, "Dispatch per-row logits match serial kernel");

    // Convenience API used by the parent: quantize + matvec in one call.
    double conv_ms = 0.0;
    const double s_conv = lm_head_sum(weights.data(), x.data(), rows, dim, 4,
                                      &conv_ms, nullptr);
    Report("lm_head_sum convenience API sum", std::fabs(s_conv - sum_got) /
           std::fabs(sum_got), 1e-6);
}

// ---------------------------------------------------------------------------
// 4. Full 248,320-row benchmark (benchmark-style repeated block buffer).
// ---------------------------------------------------------------------------
static void Bench() {
    constexpr int vocab = 248320, dim = 4096, nb = dim / QK_K;
    const size_t bytes = static_cast<size_t>(vocab) * nb * Q6K_BYTES;
    std::printf("\nBenchmark buffer: %.1f MiB (%zu bytes)\n", bytes / 1048576.0, bytes);
    uint8_t* data = static_cast<uint8_t*>(std::malloc(bytes));
    if (!data) { std::printf("[FAIL] cannot allocate benchmark buffer\n"); ++g_fail; return; }
    const auto one = RefMakeBlockQ6(424242);
    for (size_t off = 0; off < bytes; off += Q6K_BYTES)
        std::memcpy(data + off, one.data(), Q6K_BYTES);

    const std::vector<float> x = RefMakeInput(dim);
    std::vector<block_q8_K> q8(nb);
    auto q0 = std::chrono::high_resolution_clock::now();
    quantize_q8_K(x.data(), q8.data(), dim);
    auto q1 = std::chrono::high_resolution_clock::now();
    std::printf("Q8_K quantization of 4096 floats: %.4f ms (once/token)\n",
                std::chrono::duration<double, std::milli>(q1 - q0).count());

    const int threads[] = {1, 4, 6, 8};
    double sums[4] = {};
    for (int k = 0; k < 4; ++k) {
        const int nt = threads[k];
        for (int i = 0; i < 5; ++i) sums[k] = parallel_sum(data, q8.data(), vocab, nb, nullptr, nt);
        // Min of 5 timed passes suppresses scheduler/memory noise on shared hosts.
        double best = 1e30;
        for (int i = 0; i < 5; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            volatile double sink = parallel_sum(data, q8.data(), vocab, nb, nullptr, nt);
            auto t1 = std::chrono::high_resolution_clock::now();
            (void)sink;
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const double gbs = best > 0 ? bytes / (best / 1000.0) / 1e9 : 0.0;
        std::printf("threads=%d  total=%8.2f ms (min of 5)  raw streaming %.2f GB/s\n", nt, best, gbs);
    }
    const double rel = std::fabs(sums[0] - sums[3]) / std::fabs(sums[0]);
    Report("thread-count invariance of the summed result", rel, 1e-6);

    // Persistent Dispatch timing at 8 slices (min of 5).
    {
        Dispatch pool(8);
        for (int i = 0; i < 5; ++i) pool.run(data, q8.data(), vocab, nb, nullptr);
        double best = 1e30;
        for (int i = 0; i < 5; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            volatile double sink = pool.run(data, q8.data(), vocab, nb, nullptr);
            auto t1 = std::chrono::high_resolution_clock::now();
            (void)sink;
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::printf("Dispatch(8) total = %8.2f ms (min of 5)\n", best);
    }
    std::free(data);
}

// ---------------------------------------------------------------------------
// Direct Q3_K x Q8_K head: no 834 MB Q6_K mirror.
// ---------------------------------------------------------------------------
static double RelL2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (a[i] - b[i]) * (a[i] - b[i]);
        den += b[i] * b[i];
    }
    return den > 0 ? std::sqrt(num / den) : 0.0;
}

// Exact repack of one Q3_K block into the ggml Q6_K convention used by
// dot_q6_K_q8_K: d3 stays d6, sc6[j] = sc3[j], q6[e] = q3[e] + 32.
// (xllm::math::QuantizeQ6K uses a different, self-consistent scale offset and
//  must NOT be used as the reference for the ggml-style AVX2 kernel.)
static void Q3BlockToQ6Exact(const uint8_t* p3, uint8_t* p6) {
    const uint32_t a0 = (uint32_t)p3[96]  | ((uint32_t)p3[97]  << 8) |
                        ((uint32_t)p3[98]  << 16) | ((uint32_t)p3[99]  << 24);
    const uint32_t a1 = (uint32_t)p3[100] | ((uint32_t)p3[101] << 8) |
                        ((uint32_t)p3[102] << 16) | ((uint32_t)p3[103] << 24);
    const uint32_t a2 = (uint32_t)p3[104] | ((uint32_t)p3[105] << 8) |
                        ((uint32_t)p3[106] << 16) | ((uint32_t)p3[107] << 24);
    const uint32_t k1 = 0x03030303u, k2 = 0x0f0f0f0fu;
    const uint32_t sw[4] = {
        (a0 & k2) | (((a2 >> 0) & k1) << 4),
        (a1 & k2) | (((a2 >> 2) & k1) << 4),
        ((a0 >> 4) & k2) | (((a2 >> 4) & k1) << 4),
        ((a1 >> 4) & k2) | (((a2 >> 6) & k1) << 4)
    };
    uint8_t L[256];
    for (int e = 0; e < 256; ++e) {
        const int t = e / 32, sub = (e % 32) / 16, l = e % 16;
        const int qraw = (p3[32 + (t / 4) * 32 + sub * 16 + l] >> ((t & 3) * 2)) & 3;
        const int hm = (p3[sub * 16 + l] >> t) & 1;
        L[e] = static_cast<uint8_t>(qraw - (hm ? 0 : 4) + 32);
    }
    std::memset(p6, 0, Q6K_BYTES);
    p6[208] = p3[108]; p6[209] = p3[109];
    for (int h = 0; h < 2; ++h) {
        uint8_t* ql = p6 + h * 64;
        uint8_t* qh = p6 + 128 + h * 32;
        uint8_t* sc = p6 + 192 + h * 8;
        for (int l = 0; l < 32; ++l) {
            ql[l]    = static_cast<uint8_t>((L[h*128 + l] & 0xF)      | ((L[h*128 + 64 + l] & 0xF) << 4));
            ql[l+32] = static_cast<uint8_t>((L[h*128 + 32 + l] & 0xF) | ((L[h*128 + 96 + l] & 0xF) << 4));
            qh[l]    = static_cast<uint8_t>(((L[h*128+l] >> 4) & 3) |
                        (((L[h*128+32+l] >> 4) & 3) << 2) |
                        (((L[h*128+64+l] >> 4) & 3) << 4) |
                        (((L[h*128+96+l] >> 4) & 3) << 6));
        }
        for (int j = 0; j < 8; ++j) {
            const int idx = h * 8 + j;
            const int8_t sc3 = static_cast<int8_t>((sw[idx >> 2] >> ((idx & 3) * 8)) & 0xff) - 32;
            sc[j] = static_cast<uint8_t>(sc3); // ggml reads Q6_K scales as signed bytes
        }
    }
}

static void TestDirectQ3K() {
    using namespace lmhead::avx2;
    const int dim = 4096, rows = 512, nb = dim / QK_K;

    // Deterministic synthetic Q3_K rows (block_q3_K = 110 B).
    std::vector<uint8_t> q3(static_cast<size_t>(rows) * nb * Q3K_BYTES);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    for (auto& byte : q3) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        byte = static_cast<uint8_t>(st >> 33);
    }
    for (size_t off = 0; off < q3.size(); off += Q3K_BYTES) {
        q3[off + 108] = 0x00; q3[off + 109] = 0x38; // half(0x3800) = 0.25
    }

    const std::vector<float> x = RefMakeInput(dim);
    std::vector<block_q8_K> xq(nb);
    quantize_q8_K(x.data(), xq.data(), dim);

    // Existing ggml-style Q6_K x Q8_K kernel over an EXACT repack of the same
    // Q3_K weights (no lossy requantization): validates the Q3_K layout itself.
    std::vector<uint8_t> q6(static_cast<size_t>(rows) * nb * Q6K_BYTES);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const size_t i3 = (static_cast<size_t>(r) * nb + b) * Q3K_BYTES;
            const size_t i6 = (static_cast<size_t>(r) * nb + b) * Q6K_BYTES;
            Q3BlockToQ6Exact(q3.data() + i3, q6.data() + i6);
        }
    }

    std::vector<float> direct(rows), scalar(rows), viaq6(rows);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* w3 = q3.data() + static_cast<size_t>(r) * nb * Q3K_BYTES;
        const uint8_t* w6 = q6.data() + static_cast<size_t>(r) * nb * Q6K_BYTES;
        scalar[r] = dot_q3_K_q8_K_scalar(w3, xq.data(), nb);
        viaq6[r]  = dot_q6_K_q8_K(w6, xq.data(), nb);
    }

    double sum = 0;
    DirectQ3KHead head(8);
    for (int rep = 0; rep < 3; ++rep)
        sum = head.Dispatch(q3.data(), x.data(), rows, dim, direct.data());
    Report("direct Q3_K SIMD vs scalar reference", RelL2(direct, scalar), 1e-5);
    Report("direct Q3_K vs Q6_K conversion path", RelL2(direct, viaq6), 2e-2);
    Check(std::isfinite(sum), "DirectQ3KHead sum finite");
    Check(DirectQ3KHead::scratchBytes(dim, 8) < 16u * 1024u * 1024u,
          "DirectQ3KHead scratch < 16 MiB");

    // Timing at 8 threads (min of 5), full synthetic rows.
    double best = 1e30;
    for (int i = 0; i < 5; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        volatile double sink = head.Dispatch(q3.data(), x.data(), rows, dim, nullptr);
        auto t1 = std::chrono::high_resolution_clock::now();
        (void)sink;
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::printf("DirectQ3KHead(8) %d rows: %8.3f ms (min of 5), scratch=%zu B\n",
                rows, best, DirectQ3KHead::scratchBytes(dim, 8));

    // Same-host ratio vs the existing Q6_K x Q8_K pool, for extrapolating the
    // locked target number (Q6_K head = 27.87 ms at 6 threads / 8 cores).
    Dispatch q6pool(8);
    double best6 = 1e30;
    for (int i = 0; i < 5; ++i) q6pool.run(q6.data(), xq.data(), rows, nb, nullptr);
    for (int i = 0; i < 5; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        volatile double sink = q6pool.run(q6.data(), xq.data(), rows, nb, nullptr);
        auto t1 = std::chrono::high_resolution_clock::now();
        (void)sink;
        best6 = std::min(best6, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::printf("Q6_K Dispatch(8)  %d rows: %8.3f ms (min of 5); direct/q6 = %.2fx\n",
                rows, best6, best6 > 0 ? best / best6 : 0.0);
}

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") bench = true;

    std::printf("=== lmhead AVX2/SSE module test ===\n");
#if (defined(__AVX2__) && !defined(LMHEAD_FORCE_SSE) && !defined(LMHEAD_FORCE_SCALAR))
    std::printf("backend: AVX2 (256-bit)\n");
#elif (defined(__SSSE3__) && defined(__SSE4_1__) && !defined(LMHEAD_FORCE_SCALAR))
    std::printf("backend: SSE 128-bit twin (local host lacks AVX2)\n");
#else
    std::printf("backend: scalar fallback\n");
#endif
    TestQuantizer();
    TestBlockParity();
    TestRowParity();
    TestDirectQ3K();
    if (bench) Bench();

    std::printf("\n%s  failures=%d\n", g_fail == 0 ? "ALL PASS" : "SOME FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
