// =============================================================================
// q6k_head_probe.cpp -- runtime-parity probe for the Q6_K lm_head fix.
//
// Ground truth is a VERBATIM port of llama.cpp b29c606:
//   ggml-quants.c :: quantize_row_q8_K_ref() + nearest_int()
//   ggml-cpu/quants.c :: ggml_vec_dot_q6_K_q8_K_generic()
// Source: https://github.com/ggml-org/llama.cpp/tree/b29c606
//
// Probe inputs are REAL output.weight rows read by GgufFile::ReadTensorAt()
// (only a few 3360 B rows -- the 4.8 GB model is never loaded as a whole):
//   /tmp/opencode/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf
//   token_embd.weight  Q3_K  437,043,200 B (offset 834371584)
//   output.weight      Q6_K  834,355,200 B (offset 0, 4096 x 248320)
//
// Checks:
//   1. Header facts: exact type/dims/byte counts, distinct output.weight.
//   2. Arena plan: output.weight CPU_RAM with arenaOffset/size/type, token_embd
//      GPU_DEFAULT; AllocateCpu/CopyCpuTensors actually load the Q6_K bytes.
//   3. Q8_K quantizer byte-exact vs ggml reference on a real hidden vector,
//      including signed-max sign and RNE tie-to-even (2.5->2, 3.5->4).
//   4. Q6_K x Q8_K integer dot vs ggml generic reference on real rows.
//   5. DirectQ6KHead per-row logits/sum vs the same reference.
//
// Usage:
//   g++ -O2 -std=c++17 -pthread -march=native -Isrc/model -Isrc/lmhead \
//       tests/lmhead/q6k_head_probe.cpp src/lmhead/lmhead_avx2.cpp \
//       src/model/gguf.cpp -o /tmp/opencode/q6k_head_probe
//   /tmp/opencode/q6k_head_probe [path-to-model.gguf]
// =============================================================================
#include "../../src/lmhead/lmhead_avx2.h"
#include "../../src/model/gguf.h"
#include "../../src/model/gguf_arena.h"
#include "../../src/model/model_config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
    std::printf("[%s] %-52s rel_l2=%.3e (limit %.1e)\n",
                rel < limit ? "PASS" : "FAIL", what, rel, limit);
    if (!(rel < limit)) ++g_fail;
}
static double RelL2(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = a[i] - b[i];
        num += e * e; den += b[i] * b[i];
    }
    return den > 0 ? std::sqrt(num / den) : 0.0;
}

// ---------------------------------------------------------------------------
// Verbatim ggml b29c606 reference (ggml-quants.c, Q8_K section).
// ---------------------------------------------------------------------------
namespace ggml_ref {

struct block_q8_K {
    float   d;                // ggml field order: d, qs, bsums
    int8_t  qs[QK_K];
    int16_t bsums[NSCALES];
};
static_assert(sizeof(block_q8_K) == sizeof(lmhead::avx2::block_q8_K),
              "ggml block_q8_K must be 292 bytes");

static inline int nearest_int(float fval) {
    const float val = fval + 12582912.0f; // 3 * 2^22
    int i; std::memcpy(&i, &val, sizeof(i));
    return (i & 0x007fffff) - 0x00400000;
}

static void quantize_row_q8_K_ref(const float* x, block_q8_K* y, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) {
        float max = 0.0f, amax = 0.0f;
        for (int j = 0; j < QK_K; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (!amax) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            x += QK_K;
            continue;
        }
        const float iscale = -127.0f / max;
        for (int j = 0; j < QK_K; ++j) {
            const int v = nearest_int(iscale * x[j]);
            y[i].qs[j] = static_cast<int8_t>(std::min(127, v));
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) sum += y[i].qs[j * 16 + ii];
            y[i].bsums[j] = static_cast<int16_t>(sum);
        }
        y[i].d = 1.0f / iscale;
        x += QK_K;
    }
}

// Verbatim ggml_vec_dot_q6_K_q8_K_generic() (ggml-cpu/quants.c, b29c606).
static float vec_dot_q6_K_q8_K_generic(const uint8_t* q6raw,
                                       const block_q8_K* y, int nb) {
    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums[8];
    int32_t aux32[8];
    std::memset(sums, 0, 8 * sizeof(float));

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = q6raw + static_cast<size_t>(i) * Q6K_BYTES;
        const uint8_t* q4 = p;             // ql[128]
        const uint8_t* qh = p + 128;       // qh[64]
        const int8_t*  q8 = y[i].qs;
        std::memset(aux32, 0, 8 * sizeof(int32_t));
        int8_t* a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = static_cast<int8_t>((q4[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = static_cast<int8_t>((q4[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = static_cast<int8_t>((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = static_cast<int8_t>((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K / 16; ++j) {
            const int scale = static_cast<int8_t>(p[192 + is++]);
            for (int l = 0; l < 8; ++l) aux16[l] = static_cast<int16_t>(q8[l] * a[l]);
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = static_cast<int16_t>(q8[l] * a[l]);
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = half_to_float(rd16(p + 208)) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    return sumf;
}

template<class A, class B> static bool SameQ8(const A& a, const B& b) {
    if (std::memcmp(&a.d, &b.d, sizeof(float)) != 0) return false;
    return std::memcmp(a.qs, b.qs, QK_K) == 0 &&
           std::memcmp(a.bsums, b.bsums, NSCALES * sizeof(int16_t)) == 0;
}

} // namespace ggml_ref

// ---------------------------------------------------------------------------
// Synthetic hidden vector + exact RNE tie cases.
// ---------------------------------------------------------------------------
static std::vector<float> MakeHidden(int n) {
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i)
        x[i] = 0.02f * std::sin(0.013f * (float)i) + 0.003f * std::cos(0.007f * (float)i);
    return x;
}

static void TestRneTies() {
    // iscale = -127 / -254 = 0.5 exactly (dyadic), so x = 2k+1 gives an exact
    // half-integer product: nearest_int must round TIES TO EVEN.
    std::vector<float> x(QK_K, 0.0f);
    x[0] = -254.0f;   // signed max -> iscale=+0.5, d=+2
    x[1] =  5.0f;     //  2.5 -> 2 (even)
    x[2] =  7.0f;     //  3.5 -> 4 (even)
    x[3] = -5.0f;     // -2.5 -> -2 (even)
    x[4] = -7.0f;     // -3.5 -> -4 (even)
    x[5] =  9.0f;     //  4.5 -> 4 (even)
    x[6] = 11.0f;     //  5.5 -> 6 (even)
    block_q8_K got;
    quantize_q8_K(x.data(), &got, QK_K);
    const bool ties = got.qs[1] == 2 && got.qs[2] == 4 && got.qs[3] == -2 &&
                      got.qs[4] == -4 && got.qs[5] == 4 && got.qs[6] == 6 &&
                      got.qs[0] == -127;
    Check(ties, "Q8_K RNE ties-to-even + signed-max (-254 -> iscale +0.5)");

    // Positive signed max flips the scale SIGN: max element -> -127, d < 0.
    std::fill(x.begin(), x.end(), 0.0f);
    x[0] = 254.0f; x[1] = -5.0f; x[2] = -7.0f;
    quantize_q8_K(x.data(), &got, QK_K);
    Check(got.qs[0] == -127 && got.qs[1] == 2 && got.qs[2] == 4 && got.d < 0.0f,
          "Q8_K positive signed-max -> negative d, +254 -> -127");

    ggml_ref::block_q8_K ref;
    ggml_ref::quantize_row_q8_K_ref(x.data(), &ref, QK_K);
    block_q8_K ours;
    quantize_q8_K(x.data(), &ours, QK_K);
    Check(ggml_ref::SameQ8(ours, ref), "Q8_K byte-exact vs ggml ref (RNE tie block)");
}

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] :
        "/tmp/opencode/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf";
    std::printf("=== Q6_K lm_head parity probe (%s) ===\n", path.c_str());

    xllm::GgufFile f;
    std::string err;
    if (!f.Open(path, err)) { std::printf("[FAIL] GGUF open: %s\n", err.c_str()); return 2; }

    // 1. Header facts.
    const xllm::GgufTensor* emb = f.Find("token_embd.weight");
    const xllm::GgufTensor* out = f.Find("output.weight");
    Check(emb && emb->type == xllm::GgufType::Q3_K && emb->nbytes == 437043200ull,
          "header: token_embd.weight Q3_K 437043200 B");
    Check(out && out->type == xllm::GgufType::Q6_K && out->nbytes == 834355200ull,
          "header: output.weight Q6_K 834355200 B");
    Check(out && out->dims.size() == 2 && out->dims[0] == 4096 && out->dims[1] == 248320,
          "header: output.weight dims 4096 x 248320 (3360 B/row)");
    Check(emb && out && emb->offset != out->offset, "header: output.weight is DISTINCT");

    // 2. Arena plan + real CPU copy of output.weight.
    xllm::ModelConfig cfg;
    Check(xllm::ModelConfig::FromGguf(f, cfg, err), "config parsed");
    xllm::ArenaPlan plan;
    Check(xllm::StaticArena::BuildPlan(f, cfg, plan, err), "arena plan built");
    const xllm::PlacementEntry* oe = nullptr;
    bool embGpu = false;
    for (const auto& e : plan.entries) {
        if (e.name == "output.weight") oe = &e;
        if (e.name == "token_embd.weight" && e.target == xllm::Placement::GPU_DEFAULT) embGpu = true;
    }
    Check(oe && oe->target == xllm::Placement::CPU_RAM &&
          oe->type == xllm::GgufType::Q6_K && oe->size == 834355200ull && oe->arenaOffset == 0,
          "plan: output.weight CPU_RAM (offset 0, Q6_K, 834355200 B)");
    Check(embGpu, "plan: token_embd stays GPU_DEFAULT");
    Check(plan.lmHeadType == xllm::GgufType::Q6_K && plan.lmHeadBytes == 834355200ull &&
          !plan.lmHeadTiedToEmbedding, "plan: lm_head descriptor Q6_K / not tied");
    xllm::StaticArena arena;
    Check(arena.AllocateCpu(plan, err), "CPU arena allocated for output.weight");
    Check(arena.cpuBytes() >= 834355200ull, "CPU arena >= 834355200 B");
    Check(arena.CopyCpuTensors(f, plan, err), "CopyCpuTensors loaded output.weight");
    if (arena.cpuBase() && oe) {
        const uint8_t* w = arena.cpuBase() + oe->arenaOffset;
        // Compare the first Q6_K block in the arena with the GGUF bytes.
        uint8_t first[Q6K_BYTES];
        Check(f.ReadTensorAt(*out, 0, first, Q6K_BYTES), "read first Q6_K block from GGUF");
        Check(std::memcmp(w, first, Q6K_BYTES) == 0, "arena first Q6_K block == GGUF bytes");
    }

    // 3. Q8_K quantizer byte-exact vs ggml on a real-shaped hidden vector.
    TestRneTies();
    const int dim = 4096, nb = dim / QK_K;
    const std::vector<float> hidden = MakeHidden(dim);
    std::vector<block_q8_K> q8(nb);
    std::vector<ggml_ref::block_q8_K> ref8(nb);
    quantize_q8_K(hidden.data(), q8.data(), dim);
    ggml_ref::quantize_row_q8_K_ref(hidden.data(), ref8.data(), dim);
    bool qexact = true;
    for (int b = 0; b < nb; ++b)
        if (!ggml_ref::SameQ8(q8[b], ref8[b])) qexact = false;
    Check(qexact, "Q8_K quantizer byte-exact vs ggml b29c606 (16 blocks)");

    // 4/5. Real output.weight rows -> dot + DirectQ6KHead vs ggml generic.
    const int rows = 8;
    const uint64_t rowBytes = (uint64_t)(dim / QK_K) * Q6K_BYTES; // 3360 B
    Check(rowBytes == 3360ull, "Q6_K row stride 3360 B");
    std::vector<uint8_t> w(static_cast<size_t>(rows) * rowBytes);
    for (int r = 0; r < rows; ++r) {
        if (!f.ReadTensorAt(*out, static_cast<uint64_t>(r) * rowBytes,
                            w.data() + static_cast<size_t>(r) * rowBytes,
                            static_cast<size_t>(rowBytes))) {
            std::printf("[FAIL] cannot read output.weight row %d\n", r);
            return 2;
        }
    }
    std::vector<double> got(rows), ref(rows), viaHead(rows);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = w.data() + static_cast<size_t>(r) * rowBytes;
        got[r] = dot_q6_K_q8_K(row, q8.data(), nb);
        ref[r] = ggml_ref::vec_dot_q6_K_q8_K_generic(row, ref8.data(), nb);
    }
    Report("real Q6_K rows: integer dot vs ggml generic", RelL2(got, ref), 5e-5);

    DirectQ6KHead head(8);
    std::vector<float> logits(rows, 0.0f);
    const double sum = head.Dispatch(w.data(), hidden.data(), rows, dim, logits.data());
    double refSum = 0;
    for (int r = 0; r < rows; ++r) {
        viaHead[r] = logits[r];
        refSum += ref[r];
    }
    Report("real Q6_K rows: DirectQ6KHead logits vs ggml", RelL2(viaHead, ref), 5e-5);
    Check(std::isfinite(sum) && sum != 0.0,
          "DirectQ6KHead sum finite and non-zero (propagated to engine ILmHead)");
    Check(DirectQ6KHead::scratchBytes(dim, 8) < 16u * 1024u * 1024u,
          "DirectQ6KHead scratch < 16 MiB (no GPU/834 MB duplicate)");

    arena.Release();
    std::printf("\n%s  failures=%d\n", g_fail == 0 ? "ALL PASS" : "SOME FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
