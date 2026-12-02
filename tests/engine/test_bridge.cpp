// Local (Linux) integration tests for EngineBridge + D3D12ComputeBackend stub.
// NO real D3D12 execution is claimed here: on non-Windows the backend reports
// gpuAvailable()==false and runs the portable CPU reference path.
#include "../../src/engine/engine_bridge.h"
#include "../../src/forward/d3d12_backend.h"
#include "../../src/forward/qwen35_forward.h"
#include "../../src/model/gguf.h"
#include "../../src/model/model_config.h"
#include "../../src/tokenizer/bpe_tokenizer.h"
#include "../../src/lmhead/lmhead_avx2.h"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } else { ++g_fail; \
    fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

// Mock backend: records the one-submission contract without any GPU API.
struct MockBackend : xllm::IComputeBackend {
    int begins = 0, submits = 0, fences = 0, gdn = 0, attn = 0, matvecs = 0;
    void BeginFrame() override { ++begins; }
    void Embed(uint32_t, float*, uint32_t) override {}
    void MatVec(const char*, const float*, float*, uint32_t, uint32_t) override { ++matvecs; }
    void RmsNorm(const char*, const float*, float*, uint32_t, float) override {}
    void Add(const float*, const float*, float*, uint32_t) override {}
    void SiluMul(const float*, const float*, float*, uint32_t) override {}
    void L2NormHeads(const float*, float*, uint32_t, uint32_t, float) override {}
    void RopePartialNeox(const float*, float*, uint32_t, uint32_t, uint32_t,
                         uint32_t, float, float) override {}
    void GdnStep(const float*, const float*, const float*, const float*, const float*,
                 const float*, const float*, float*, float*, uint32_t, uint32_t,
                 uint32_t, float) override { ++gdn; }
    void AttentionStep(const float*, const uint8_t*, const uint8_t*, uint32_t, uint32_t,
                       uint32_t, uint32_t, uint32_t, float, float*) override { ++attn; }
    void SigmoidInPlace(float*, uint32_t) override {}
    void SoftplusBiasScale(float*, const float*, const float*, uint32_t) override {}
    void Conv1dDepthwise(const float*, const float*, float*, float*, uint32_t, uint32_t) override {}
    void QuantizeQ8_0(const float*, uint8_t*, uint32_t) override {}
    void FenceBeforeLmHead() override { ++fences; }
    bool Submit() override { ++submits; return true; }
};

struct NoOpLm : xllm::ILmHead {
    bool Dispatch(const float*, float* logits, uint32_t v) override {
        for (uint32_t i = 0; i < v; ++i) logits[i] = (float)i;
        return true;
    }
};

int main() {
    using namespace xbox::llm::engine;
    EngineBridge& b = EngineBridge::Instance();
    CHECK(&b == &EngineBridge::Instance(), "EngineBridge singleton");

    std::string h = b.HealthJson();
    CHECK(h.find("no_model") != std::string::npos, "initial HealthJson no_model");
    CHECK(b.ModelsJson().find("unloaded") != std::string::npos, "initial ModelsJson unloaded");

    std::string err;
    std::string out = "sentinel";
    CHECK(!b.Generate("hello", 4, &out, &err), "Generate before load fails");
    CHECK(err.find("no model loaded") != std::string::npos, "unloaded error message");
    CHECK(out.empty(), "Generate clears output on failure");
    b.UnloadModel();  // idempotent
    b.UnloadModel();
    CHECK(b.HealthJson().find("no_model") != std::string::npos, "UnloadModel idempotent");

    // The local header has metadata but no tensor payload: LoadModel must fail
    // cleanly at the disk guard, without allocating 700 MB or crashing.
    CHECK(!b.LoadModel("../../assets/Q3KS_head.bin", &err), "truncated GGUF rejected");
    CHECK(err.find("truncated") != std::string::npos, "truncation reason reported");
    CHECK(!b.LoadModel("/definitely/missing.gguf", &err), "missing GGUF rejected");
    CHECK(b.HealthJson().find("no_model") != std::string::npos, "state clean after failures");

    // D3D12 backend degrades to CPU on Linux; no GPU claim.
    xllm::D3D12ComputeBackend d3d;
    std::string derr;
    CHECK(d3d.Initialize(xllm::D3D12BackendConfig(), derr), "backend Initialize returns bool");
    CHECK(!d3d.gpuAvailable(), "no local D3D12 device (expected on Linux)");
    CHECK(!derr.empty(), "backend reports why GPU is unavailable");

    // Full op stream through the mock backend with GGUF-derived config.
    xllm::GgufFile f; std::string e2;
    if (!f.Open("../../assets/Q3KS_head.bin", e2)) { fprintf(stderr, "open: %s\n", e2.c_str()); return 2; }
    xllm::ModelConfig c;
    if (!xllm::ModelConfig::FromGguf(f, c, e2)) { fprintf(stderr, "cfg: %s\n", e2.c_str()); return 2; }
    xllm::Qwen35Forward fw(c, 16);
    MockBackend mock; NoOpLm lm;
    std::vector<float> logits(c.vocab, 0.0f);
    xllm::DecodeResult r = fw.DecodeStep(1, 0, 1, mock, &lm, logits.data(), nullptr);
    CHECK(r.ok, "mock op-stream structural gate");
    CHECK(mock.begins == 1 && mock.submits == 1 && mock.fences == 1,
          "one BeginFrame / Submit / Fence with mock backend");
    CHECK(mock.gdn == 24 && mock.attn == 8, "24 GDN + 8 attention with mock backend");
    CHECK(logits[7] == 7.0f, "lm_head dispatch invoked after fence");

    // AVX2 lm_head path with synthetic 16-row Q6_K weights (no model needed).
    const int rows = 16, dim = 256, nb = dim / lmhead::avx2::QK_K;
    std::vector<uint8_t> w((size_t)rows * lmhead::avx2::Q6K_BYTES * nb, 0x88);
    std::vector<float> x(dim, 0.25f), log2(rows, 0.0f);
    std::vector<lmhead::avx2::block_q8_K> xq(nb);
    lmhead::avx2::quantize_q8_K(x.data(), xq.data(), dim);
    lmhead::avx2::Dispatch d(2);
    d.run(w.data(), xq.data(), rows, nb, log2.data());
    bool finite = true; for (float v : log2) if (!std::isfinite(v)) finite = false;
    CHECK(finite, "lmhead_avx2 Dispatch produces finite logits");

    // AVX2 Q8_0 lm_head path (Slot B output.weight) with synthetic 16-row Q8_0 weights.
    const int nb8 = dim / lmhead::avx2::QK8_0;
    std::vector<uint8_t> w8((size_t)rows * lmhead::avx2::Q8_0_BYTES * nb8, 0);
    for (int r2 = 0; r2 < rows; ++r2) {
        for (int b2 = 0; b2 < nb8; ++b2) {
            uint8_t* blk = w8.data() + ((size_t)r2 * nb8 + b2) * lmhead::avx2::Q8_0_BYTES;
            blk[0] = 0x00; blk[1] = 0x3C; // 1.0 in FP16
            for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)((r2 + j) & 15);
        }
    }
    std::vector<float> log8(rows, 0.0f);
    lmhead::avx2::DirectQ8_0Head q8Head(2);
    q8Head.Dispatch(w8.data(), x.data(), rows, dim, log8.data());
    bool finite8 = true; for (float v : log8) if (!std::isfinite(v) || v == 0.0f) finite8 = false;
    CHECK(finite8, "DirectQ8_0Head Dispatch produces finite nonzero logits");

    printf("Engine tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
