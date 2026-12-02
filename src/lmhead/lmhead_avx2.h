#pragma once
// =============================================================================
// lmhead_avx2.h -- self-contained integer-dot lm_head for Q6_K weights
//                  x Q8_K activations (Xbox Inference Phase 2, Subagent 2).
//
// Ownership: NEW files under src/lmhead/ and tests/lmhead/ only.
// No dependency on src/quant.cpp, windows.h, or any other agent's files.
//
// Design (mirrors ggml_vec_dot_q6_K_q8_K):
//   * Activation x (dim floats) is quantized ONCE per token into dim/256
//     block_q8_K blocks (qs[256] int8, float d, bsums[16] int16).
//   * Q6_K weights are decoded as UNSIGNED 6-bit values [0..63] and dotted
//     against signed Q8_K int8 via _mm256_maddubs_epi16 + _mm256_madd_epi16.
//   * The -32 Q6_K zero point is corrected with the Q8_K bsums:
//         dot = d_q6 * d_q8 * ( sum(sc[k]*q6u*q8) - 32*sum(sc[k]*bsum[k]) )
//     (per-lane placement is irrelevant because the 8 lanes are summed at
//     the end; the TOTAL correction is exact).
//   * Accumulation is int32 for the products and FP32 for the block sums.
//
// Backends selected at compile time:
//   __AVX2__                       -> 256-bit path (target Xbox / AVX2 box)
//   __SSSE3__ && __SSE4_1__        -> 128-bit path (same algorithm, fallback)
//   otherwise                      -> scalar path
// Define LMHEAD_FORCE_SSE or LMHEAD_FORCE_SCALAR to override for testing.
//
// Integration (parent):
//   auto xq = std::vector<lmhead::avx2::block_q8_K>(dim / 256);
//   lmhead::avx2::quantize_q8_K(x.data(), xq.data(), dim);   // once/token
//   double sum = lmhead::avx2::parallel_sum(weights, xq.data(), rows,
//                                           dim / 256, logits_or_nullptr,
//                                           nthreads);       // hot loop
//   // or use the persistent Dispatch class (8 static slices, no CV, no
//   // atomics inside the row loop) for repeated tokens.
// =============================================================================
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <utility>
#include <vector>

namespace lmhead {
namespace avx2 {

constexpr int    QK_K       = 256;  // elements per Q6_K / Q8_K block
constexpr int    QK8_0      = 32;   // elements per Q8_0 block
constexpr size_t Q6K_BYTES  = 210;  // ql[128] + qh[64] + scales[16] + half[2]
constexpr size_t Q3K_BYTES  = 110;  // hmask[32] + qs[64] + scales[12] + half[2]
constexpr size_t Q8_0_BYTES = 34;   // half[2] + qs[32]
constexpr int    NSCALES    = 16;   // QK_K / 16
constexpr int    NSLICES    = 8;    // static contiguous row slices

struct block_q8_0 {
    uint16_t d;
    int8_t   qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

// Q8_K intermediate block. Field order follows the task specification.
// sizeof = 256 + 4 + 32 = 292 bytes.
struct block_q8_K {
    int8_t  qs[QK_K];
    float   d;
    int16_t bsums[NSCALES];
};
static_assert(sizeof(block_q8_K) == 292, "block_q8_K must be 292 bytes");

// ------------------------------------------------------------------ helpers
inline uint16_t rd16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

// IEEE half -> float (same table-free algorithm as src/quant.cpp).
inline float half_to_float(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127u - 15u;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Unpack one Q6_K block into signed (q-32) int8 values in natural element
// order, plus its 16 int8 scales and float scale. Mirrors quant.cpp exactly.
inline void unpack_q6(const uint8_t* p, int8_t out[QK_K],
                      int8_t sc[NSCALES], float& d) {
    const uint8_t*  ql = p;
    const uint8_t*  qh = p + 128;
    d = half_to_float(rd16(p + 208));
    std::memcpy(sc, p + 192, NSCALES);
    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            (void)is; // scale index of element i is simply i/16
            const int q1 = static_cast<int>((ql[l +  0] & 0x0F) |
                                            (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0F) |
                                            (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l +  0] >> 4) |
                                            (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) |
                                            (((qh[l] >> 6) & 3) << 4)) - 32;
            out[n + l +  0] = static_cast<int8_t>(q1);
            out[n + l + 32] = static_cast<int8_t>(q2);
            out[n + l + 64] = static_cast<int8_t>(q3);
            out[n + l + 96] = static_cast<int8_t>(q4);
        }
        ql += 64;
        qh += 32;
    }
}

// Dequantize one Q6_K block into QK_K floats (identical to quant.cpp::Dequant).
inline void dequant_q6(const uint8_t* p, float* out) {
    int8_t q[QK_K], sc[NSCALES];
    float d;
    unpack_q6(p, q, sc, d);
    for (int i = 0; i < QK_K; ++i)
        out[i] = d * static_cast<float>(sc[i / 16]) * static_cast<float>(q[i]);
}

// Dequantize one Q8_K block (for verifying the quantizer).
inline void dequant_q8_K(const block_q8_K& b, float* out) {
    for (int i = 0; i < QK_K; ++i)
        out[i] = b.d * static_cast<float>(b.qs[i]);
}

// --------------------------------------------------------------- slice util
inline std::pair<int, int> slice_bounds(int rows, int t, int nthreads) {
    const int b = (rows * t) / nthreads;
    const int e = (rows * (t + 1)) / nthreads;
    return std::make_pair(b, e);
}

// ------------------------------------------------------------------ API
// Quantize n floats (n % QK_K == 0) into n/QK_K Q8_K blocks.
void quantize_q8_K(const float* x, block_q8_K* out, int n);
void quantize_q8_0(const float* x, block_q8_0* out, int n);
float dot_q8_0_q8_0(const uint8_t* q8Weights, const block_q8_0* y, int nb);

// Exact integer dot of nb consecutive Q6_K blocks with nb Q8_K blocks.
float dot_q6_K_q8_K(const uint8_t* q6, const block_q8_K* q8, int nb);

// Direct Q3_K x Q8_K integer dot. Consumes the already-resident GGUF
// token_embd.weight bytes (block_q3_K, 110 B, QK_K=256) with NO Q6_K
// conversion buffer. Uses the same per-block scales/zero-point correction as
// the Q6_K path; output is bit-comparable to dequantize-then-dot.
float dot_q3_K_q8_K(const uint8_t* q3, const block_q8_K* q8, int nb);
float dot_q3_K_q8_K_scalar(const uint8_t* q3, const block_q8_K* q8, int nb);

// Scalar reference (no SIMD) -- used by tests and the portable fallback.
float dot_q6_K_q8_K_scalar(const uint8_t* q6, const block_q8_K* q8, int nb);

// Compute slice t of nthreads static contiguous slices. logits may be nullptr
// (then only the sum is produced). Returns the slice's sum in double.
double run_slice(const uint8_t* weights, const block_q8_K* xq, int rows,
                 int nb, int t, int nthreads, float* logits);

// Slice of the direct Q3_K lm_head (same partition rule as run_slice).
double run_slice_q3K(const uint8_t* q3Weights, const block_q8_K* xq, int rows,
                     int nb, int t, int nthreads, float* logits);

// One-shot parallel reduction using nthreads temporary threads.
double parallel_sum(const uint8_t* weights, const block_q8_K* xq, int rows,
                    int nb, float* logits, int nthreads);

// Persistent dispatcher: nthreads workers on static slices, generation
// counter hand-off, NO condition_variable and NO atomics inside the row loop.
class Dispatch {
public:
    explicit Dispatch(int nthreads = NSLICES);
    ~Dispatch();
    int threads() const { return nthreads_; }

    double run(const uint8_t* weights, const block_q8_K* xq, int rows, int nb,
               float* logits = nullptr);

    // Same persistent pool, but interpret weights as packed Q3_K bytes
    // (the resident token_embd.weight) instead of re-quantized Q6_K.
    double runQ3K(const uint8_t* q3Weights, const block_q8_K* xq, int rows,
                  int nb, float* logits = nullptr);

    double runQ8_0(const uint8_t* q8Weights, const block_q8_0* xq, int rows,
                   int nb, float* logits = nullptr);
    double runQ8_0Batch(const uint8_t* q8Weights, const block_q8_0* xqBatch,
                        int batchCount, int rows, int nb, float* const* logitsBatch);
    void runQ8_0Subset(const uint8_t* q8Weights, const block_q8_0* xq,
                       const uint32_t* rowIndices, int subsetCount, int nb,
                       float* outLogits);

private:
    void worker(int t);

    struct alignas(64) Slot {
        const uint8_t*    w      = nullptr;
        const block_q8_K* q      = nullptr;
        const block_q8_0* q8     = nullptr;
        int               rows   = 0;
        int               nb     = 0;
        int               g      = 0;
        int               mode   = 0; // 0=Q6_K, 1=Q3_K, 2=Q8_0, 3=Q8_0_BATCH, 4=Q8_0_SUBSET
        int               batchCount = 1;
        float*            logits = nullptr;
        float* const*     logitsBatch = nullptr;
        const uint32_t*   subsetRows = nullptr;
        std::atomic<int> go    { 0 };
        std::atomic<int> ack   { 0 };
        double            partial = 0.0;
    };

    int nthreads_;
    std::atomic<int> gen_  { 0 };
    std::atomic<bool> stop_ { false };
    Slot* slots_;
    std::vector<std::thread> threads_;
};

// =============================================================================
// DirectQ3KHead -- ZERO-COPY lm_head over the resident Q3_K embedding.
//
// Subagent 5 wiring (engine_bridge.cpp): construct once at load with 8 threads,
// then per token call Dispatch with the CPU pointer from
//   backend.GetWeightView("token_embd.weight", view).cpu
// and the final hidden vector. This removes the 834,355,200 B `q6Weights`
// mirror entirely: peak new CPU RAM is only the Q8_K activation (dim/256*292
// B = 4672 B for dim=4096) plus 8 small pool slots (<16 KiB total).
//
//   std::vector<float> hidden; // [4096], from Qwen35Forward::DecodeStep
//   float* logits;             // [248320]
//   lmhead::avx2::DirectQ3KHead head(8);
//   double sum = head.Dispatch(view.cpu, hidden.data(), 248320, 4096, logits);
// =============================================================================
class DirectQ3KHead {
public:
    explicit DirectQ3KHead(int nthreads = NSLICES);
    ~DirectQ3KHead();

    // q3Weights: Q3_K bytes of token_embd.weight (row-major, 16 blocks/row).
    // hidden: [dim] FP32; logits: [rows] FP32 (may be nullptr).
    // Quantizes hidden ONCE, then computes all rows on the persistent pool.
    // Returns the sum of logits (benchmark scalar).
    double Dispatch(const uint8_t* q3Weights, const float* hidden,
                    int rows, int dim, float* logits);

    int threads() const { return pool_.threads(); }
    // Exact peak new CPU RAM (activation + pool slots), well under 16 MiB.
    static size_t scratchBytes(int dim, int nthreads = NSLICES);

private:
    ::lmhead::avx2::Dispatch pool_; // qualify: member Dispatch() shadows the type
    std::vector<block_q8_K> xq_;
};

// =============================================================================
// DirectQ6KHead -- exact lm_head over the distinct Q6_K output.weight.
//
// Runtime parity fix: live Qwythos-9B-v2-Q3_K_S has a SEPARATE Q6_K
// output.weight (834,355,200 B, 248320 x 4096, 3360 B/row). llama.cpp b29c606
// computes logits as Q6_K(output.weight) x Q8_K(hidden). This wrapper sits on
// the same persistent Dispatch pool as DirectQ3KHead but selects the Q6_K
// run() path (Dispatch::run), with no GPU duplicate and no per-token Q6_K
// conversion buffer. The arena owns the weight bytes; this class only holds
// the Q8_K activation (dim/256 * 292 = 4672 B for dim=4096) + pool slots.
//
//   auto& e = plan entry "output.weight" (target CPU_RAM);
//   const uint8_t* w = arena->cpuBase() + e.arenaOffset;
//   lmhead::avx2::DirectQ6KHead head(8);
//   double sum = head.Dispatch(w, hidden.data(), 248320, 4096, logits);
// =============================================================================
class DirectQ6KHead {
public:
    explicit DirectQ6KHead(int nthreads = NSLICES);
    ~DirectQ6KHead();

    // q6Weights: Q6_K bytes of output.weight (row-major, 16 blocks/row,
    //           210 B/block). hidden: [dim] FP32; logits: [rows] FP32 (may be
    //            nullptr). Quantizes hidden ONCE with the b29c606-exact
    //            quantize_q8_K, then computes all rows on the persistent pool.
    // Returns the sum of logits (benchmark scalar); caller validates it.
    double Dispatch(const uint8_t* q6Weights, const float* hidden,
                     int rows, int dim, float* logits);

    int threads() const { return pool_.threads(); }
    // Exact peak new CPU RAM (activation + pool slots), well under 16 MiB.
    static size_t scratchBytes(int dim, int nthreads = NSLICES);

private:
    ::lmhead::avx2::Dispatch pool_; // qualify: member Dispatch() shadows the type
    std::vector<block_q8_K> xq_;
};

// =============================================================================
// DirectQ8_0Head -- exact AVX2 lm_head over Q8_0 output.weight (e.g. occamy-1.0).
// =============================================================================
class DirectQ8_0Head {
public:
    explicit DirectQ8_0Head(int nthreads = NSLICES);
    ~DirectQ8_0Head();

    double Dispatch(const uint8_t* q8Weights, const float* hidden,
                    int rows, int dim, float* logits);
    void DispatchBatch(const uint8_t* q8Weights, const float* const* hiddens,
                       int batchCount, int rows, int dim, float* const* logitsBatch);
    void DispatchSubset(const uint8_t* q8Weights, const float* hidden,
                        const uint32_t* rowIndices, int subsetCount, int dim,
                        float* outLogits);

    int threads() const { return pool_.threads(); }
    static size_t scratchBytes(int dim, int nthreads = NSLICES);

private:
    ::lmhead::avx2::Dispatch pool_;
    std::vector<block_q8_0> xq_;
};

// Convenience: quantize x, run the matvec, optionally report elapsed ms.
// Returns the sum of all row logits (the benchmark's scalar).
double lm_head_sum(const uint8_t* weights, const float* x, int rows, int dim,
                   int nthreads, double* ms, float* logits = nullptr);

} // namespace avx2
} // namespace lmhead
