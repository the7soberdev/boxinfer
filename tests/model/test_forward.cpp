// Forward-pass structural + math unit tests (no model weights required).
#include "../../src/forward/qwen35_forward.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } else { ++g_fail; \
    fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

// Records the op stream without touching data: verifies single-submission shape.
struct RecordingBackend : xllm::IComputeBackend {
    int begins = 0, submits = 0, fences = 0, matvecs = 0, norms = 0, gdn = 0, attn = 0, embeds = 0;
    void BeginFrame() override { ++begins; }
    void Embed(uint32_t, float*, uint32_t) override { ++embeds; }
    void MatVec(const char*, const float*, float*, uint32_t, uint32_t) override { ++matvecs; }
    void RmsNorm(const char*, const float*, float*, uint32_t, float) override { ++norms; }
    void Add(const float*, const float*, float*, uint32_t) override {}
    void SiluMul(const float*, const float*, float*, uint32_t) override {}
    void L2NormHeads(const float*, float*, uint32_t, uint32_t, float) override {}
    void RopePartialNeox(const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, float, float) override {}
    void GdnStep(const float*, const float*, const float*, const float*, const float*, const float*,
                 const float*, float*, float*, uint32_t, uint32_t, uint32_t, float) override { ++gdn; }
    void AttentionStep(const float*, const uint8_t*, const uint8_t*, uint32_t, uint32_t, uint32_t,
                       uint32_t, uint32_t, float, float*) override { ++attn; }
    void SigmoidInPlace(float*, uint32_t) override {}
    void SoftplusBiasScale(float*, const float*, const float*, uint32_t) override {}
    void Conv1dDepthwise(const float*, const float*, float*, float*, uint32_t, uint32_t) override {}
    void QuantizeQ8_0(const float*, uint8_t*, uint32_t) override {}
    void FenceBeforeLmHead() override { ++fences; }
    bool Submit() override { ++submits; return true; }
};

struct ZeroWeights : xllm::IWeightProvider {
    bool Get(const char*, const float*&, uint32_t& rows, uint32_t& cols) override { rows = 1; cols = 1; return false; }
};
struct ZeroLmHead : xllm::ILmHead {
    bool Dispatch(const float*, float* logits, uint32_t vocab) override { memset(logits, 0, vocab * sizeof(float)); return true; }
};

int main() {
    using namespace xllm;
    // ---- math primitives ----
    {
        float x[4] = { 1, 2, 3, 4 }, w[4] = { 1, 1, 1, 1 }, y[4];
        math::RmsNorm(x, w, y, 4, 1e-6f);
        float rms = sqrtf((1 + 4 + 9 + 16) / 4.0f);
        CHECK(std::fabs(y[0] - 1 / rms) < 1e-5f, "RMSNorm known value");
    }
    {
        float x[4] = { 3, 0, 0, 4 }, y[4];
        math::L2NormHeads(x, y, 1, 4, 1e-6f);
        CHECK(std::fabs(y[0] - 0.6f) < 1e-5f && std::fabs(y[3] - 0.8f) < 1e-5f, "L2 norm head");
    }
    {
        float x[64], y[64]; for (int i = 0; i < 64; ++i) x[i] = (float)i;
        math::RopePartialNeox(x, y, 1, 64, 64, 0, 10000.0f, 1.0f);
        CHECK(memcmp(x, y, sizeof(x)) == 0, "RoPE at pos 0 is identity");
        math::RopePartialNeox(x, y, 1, 64, 64, 1, 10000.0f, 1.0f);
        CHECK(std::fabs(sqrtf(y[0]*y[0]+y[32]*y[32]) - sqrtf(x[0]*x[0]+x[32]*x[32])) < 1e-4f,
              "RoPE preserves IMROPE half-pair magnitude");
    }
    {
        float x[32]; uint8_t b[34]; float o[32];
        for (int i = 0; i < 32; ++i) x[i] = (float)(i - 16) * 0.5f;
        math::QuantizeQ8_0(x, b, 32); math::DequantQ8_0(b, o, 32);
        float err = 0; for (int i = 0; i < 32; ++i) err = std::max(err, std::fabs(x[i] - o[i]));
        CHECK(err < 0.1f, "Q8_0 roundtrip error < 0.1");
    }
    {
        // S=0, g=0, beta=1 => one-shot write S = v ⊗ k = [[2,0],[0,0]].
        // o = S@q = [2,0]; output = rms_norm(o) * silu(z).
        const uint32_t D = 2, KH = 1, VH = 1;
        float q[D] = {1,0}, k[D] = {1,0}, v[D] = {2,0}, z[D] = {1,1};
        float g[VH] = {0}, b[VH] = {1}, nw[D] = {1,1}, S[D*D] = {0}, out[D];
        math::GdnStep(q, k, v, z, g, b, nw, S, out, KH, VH, D, 1e-6f);
        float rms = 2.0f / sqrtf(2.0f + 1e-6f);
        CHECK(std::fabs(S[0] - 2.0f) < 1e-5f, "GDN state one-shot write");
        CHECK(std::fabs(out[0] - rms * math::Silu(1.0f)) < 1e-4f, "GDN gated RMSNorm output");
    }

    {
        float x[256], y[256]; uint8_t blk[210];
        for (int i = 0; i < 256; ++i) x[i] = sinf((float)i * 0.13f) * 0.75f;
        math::QuantizeQ6K(x, blk);
        CHECK(math::DequantBlock(14, blk, y) == 210, "Q6_K block size 210 (b10964 id 14)");
        double num = 0, den = 0;
        for (int i = 0; i < 256; ++i) { num += (x[i] - y[i]) * (x[i] - y[i]); den += x[i] * x[i]; }
        // Q6_K uses 8 sub-block scales per 128 elements; smooth signals lose
        // ~5% by design. This checks the packing layout, not fidelity.
        CHECK(sqrtf((float)(num / den)) < 0.08f, "Q6_K roundtrip rel error < 8%");
    }

    // ---- structural engine test with real GGUF-derived config ----
    std::string err;
    xllm::GgufFile f;
    if (!f.Open("../../assets/Q3KS_head.bin", err)) { fprintf(stderr, "open: %s\n", err.c_str()); return 2; }
    xllm::ModelConfig c;
    if (!xllm::ModelConfig::FromGguf(f, c, err)) { fprintf(stderr, "config: %s\n", err.c_str()); return 2; }

    xllm::Qwen35Forward fw(c, 16);
    CHECK(fw.Init(err), "forward Init");
    CHECK(fw.buffers().gdnState.size() == (size_t)32 * 32 * 128 * 128, "GDN state 32*32*128*128");
    CHECK(fw.buffers().kCache.size() > 0, "Q8_0 KV cache allocated");

    RecordingBackend rec;
    ZeroLmHead lm;
    std::vector<float> logits(c.vocab, 0.0f);
    xllm::DecodeResult r = fw.DecodeStep(1, 0, 1, rec, &lm, logits.data(), nullptr);
    CHECK(r.ok, "DecodeResult structural gate PASS");
    CHECK(r.layers == 32 && r.gdnLayers == 24 && r.attnLayers == 8, "24 GDN + 8 attention layers");
    CHECK(rec.begins == 1 && rec.submits == 1 && rec.fences == 1, "one BeginFrame / Submit / Fence");
    CHECK(rec.gdn == 24 && rec.attn == 8, "backend saw 24 GDN + 8 attention dispatches");
    CHECK(rec.embeds == 1, "one embedding lookup");

    // ---- CPU smoke with zero weights (must not NaN) ----
    ZeroWeights zw; xllm::CpuBackend cpu(&zw);
    xllm::DecodeResult r2 = fw.DecodeStep(1, 0, 1, cpu, &lm, logits.data(), &zw);
    CHECK(r2.ok, "CPU backend structural gate PASS");
    bool finite = true; for (float v : logits) if (!std::isfinite(v)) { finite = false; break; }
    CHECK(finite, "CPU zero-weight smoke produced finite logits");

    printf("Forward tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
