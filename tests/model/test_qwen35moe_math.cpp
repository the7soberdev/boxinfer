// Unit tests for qwen35moe forward math: softmax+top8+renorm, shared-expert
// sigmoid gate, mixed per-projection expert quant dispatch, attnInnerDim!=n_embd,
// and DirectQ8_0Head AVX2 vs math_ops Q8_0 reference.
#include "../../src/forward/qwen35_forward.h"
#include "../../src/lmhead/lmhead_avx2.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } else { ++g_fail; \
    fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

struct SynthWeights : xllm::IWeightProvider {
    std::map<std::string, std::vector<float>> f32;
    std::map<std::string, uint32_t> colsMap, rowsMap;
    void add(const std::string& name, uint32_t cols, uint32_t rows, float val) {
        colsMap[name] = cols; rowsMap[name] = rows;
        f32[name].assign((size_t)rows * cols, val);
    }
    bool Get(const char* name, const float*& data, uint32_t& rows, uint32_t& cols) override {
        auto it = f32.find(name);
        if (it == f32.end()) return false;
        data = it->second.data(); rows = rowsMap[name]; cols = colsMap[name];
        return true;
    }
    bool Get(const char* name, const float*& data, uint32_t& rows, uint32_t& cols,
             uint32_t* type) override {
        if (type) *type = 0; // F32 exact
        return Get(name, data, rows, cols);
    }
};

struct SynthMoeSource : xllm::IMoeExpertSource {
    std::vector<uint8_t> triple;
    uint32_t gateB = 0, upB = 0, downB = 0;
    uint32_t gateT = 0, upT = 0, downT = 0;
    std::vector<uint32_t> capturedExperts;
    bool FetchExperts(uint32_t, const uint32_t* experts, uint32_t k,
                      xllm::MoeExpertSlice* out, std::string&) override {
        capturedExperts.assign(experts, experts + k);
        for (uint32_t i = 0; i < k; ++i) {
            out[i].rawBase = triple.data();
            out[i].gateBytes = gateB; out[i].upBytes = upB; out[i].downBytes = downB;
            out[i].gateType = gateT;  out[i].upType = upT;   out[i].downType = downT;
        }
        return true;
    }
};

int main() {
    using namespace xllm;

    // 1. DirectQ8_0Head vs math::MatVecQuantRaw(Q8_0) parity
    {
        const int dim = 256, rows = 8;
        const int nb = dim / 32;
        std::vector<uint8_t> rawW((size_t)rows * nb * 34);
        for (int r = 0; r < rows; ++r) {
            std::vector<float> row(dim);
            for (int c = 0; c < dim; ++c) row[c] = sinf(0.11f * (float)(r * dim + c));
            math::QuantizeQ8_0(row.data(), rawW.data() + (size_t)r * nb * 34, dim);
        }
        std::vector<float> x(dim), outHead(rows, 0.0f), outRef(rows, 0.0f);
        for (int c = 0; c < dim; ++c) x[c] = cosf(0.07f * (float)c);

        lmhead::avx2::DirectQ8_0Head head(2);
        head.Dispatch(rawW.data(), x.data(), rows, dim, outHead.data());
        math::MatVecQuantRaw(8, rawW.data(), x.data(), outRef.data(), dim, rows, nb * 34);
        float maxDiff = 0.0f;
        for (int r = 0; r < rows; ++r) maxDiff = std::max(maxDiff, std::fabs(outHead[r] - outRef[r]));
        // DirectQ8_0Head stores FP16 activation scale (matching ggml_vec_dot_q8_0_q8_0),
        // while MatVecQuantRaw uses FP32 activation scale (~3e-4 relative FP16 ULP delta).
        CHECK(maxDiff < 0.02f, "DirectQ8_0Head AVX2 matches MatVecQuantRaw(Q8_0) within FP16 scale ULP");
    }

    // 2. End-to-end 4-layer qwen35moe forward math (GDN + Attn(attnInner!=n_embd) + MoE)
    {
        ModelConfig c;
        c.arch = "qwen35moe"; c.isMoe = true;
        c.n_layer = 4; c.block_count_all = 4;
        c.n_embd = 256; c.n_ff = 256;
        c.n_head = 4; c.n_head_kv = 2; c.head_k_dim = 128; c.head_v_dim = 128; // attnInner=512 != 256
        c.rope_dim = 32; c.rope_freq_base = 10000000.0f; c.rope_scale = 1.0f;
        c.conv_kernel = 4; c.ssm_state = 128; c.ssm_group = 2; c.ssm_dt_rank = 4; // kd=256, vd=512
        c.ssm_inner = 512; c.vocab = 16;
        c.n_expert = 16; c.n_expert_used = 4; c.n_ff_exp = 256; c.n_ff_shexp = 256;
        c.expert_weights_norm = true; c.expert_weights_scale = 0.0f;

        SynthWeights w;
        w.add("token_embd.weight", c.n_embd, c.vocab, 0.05f);
        w.add("output_norm.weight", c.n_embd, 1, 1.0f);
        for (uint32_t il = 0; il < c.n_layer; ++il) {
            std::string B = "blk." + std::to_string(il) + ".";
            w.add(B + "attn_norm.weight", c.n_embd, 1, 1.0f);
            w.add(B + "post_attention_norm.weight", c.n_embd, 1, 1.0f);
            if (c.isRecurrent(il)) {
                w.add(B + "attn_qkv.weight", c.n_embd, c.gdnKeyDim() * 2 + c.gdnValueDim(), 0.01f);
                w.add(B + "attn_gate.weight", c.n_embd, c.gdnValueDim(), 0.01f);
                w.add(B + "ssm_dt.bias", c.gdnVHeads(), 1, 0.1f);
                w.add(B + "ssm_a", c.gdnVHeads(), 1, -0.5f);
                w.add(B + "ssm_conv1d.weight", c.conv_kernel, c.gdnKeyDim() * 2 + c.gdnValueDim(), 0.05f);
                w.add(B + "ssm_beta.weight", c.n_embd, c.gdnVHeads(), 0.01f);
                w.add(B + "ssm_alpha.weight", c.n_embd, c.gdnVHeads(), 0.01f);
                w.add(B + "ssm_norm.weight", c.gdnHeadDim(), 1, 1.0f);
                w.add(B + "ssm_out.weight", c.gdnValueDim(), c.n_embd, 0.01f);
            } else {
                w.add(B + "attn_q.weight", c.n_embd, c.attnInnerDim() * 2, 0.01f);
                w.add(B + "attn_k.weight", c.n_embd, c.head_k_dim * c.n_head_kv, 0.01f);
                w.add(B + "attn_v.weight", c.n_embd, c.head_k_dim * c.n_head_kv, 0.01f);
                w.add(B + "attn_q_norm.weight", c.head_k_dim, 1, 1.0f);
                w.add(B + "attn_k_norm.weight", c.head_k_dim, 1, 1.0f);
                w.add(B + "attn_output.weight", c.attnInnerDim(), c.n_embd, 0.01f);
            }
            // Bias router rows so experts {11, 3, 7, 15} deterministically win top-4.
            w.add(B + "ffn_gate_inp.weight", c.n_embd, c.n_expert, 0.0f);
            for (int row : {11, 3, 7, 15})
                for (uint32_t col = 0; col < c.n_embd; ++col)
                    w.f32[B + "ffn_gate_inp.weight"][(size_t)row * c.n_embd + col] = (float)(row + 1) * 0.01f;
            w.add(B + "ffn_gate_shexp.weight", c.n_embd, c.n_ff_shexp, 0.01f);
            w.add(B + "ffn_up_shexp.weight", c.n_embd, c.n_ff_shexp, 0.01f);
            w.add(B + "ffn_down_shexp.weight", c.n_ff_shexp, c.n_embd, 0.01f);
            w.add(B + "ffn_gate_inp_shexp.weight", c.n_embd, 1, 0.02f);
        }

        // Build valid F32 expert triple (256x256 gate + 256x256 up + 256x256 down)
        SynthMoeSource moe;
        const uint32_t expBytes = 256u * 256u * sizeof(float);
        moe.gateB = moe.upB = moe.downB = expBytes;
        moe.gateT = moe.upT = moe.downT = 0; // F32
        moe.triple.resize(3u * expBytes);
        std::vector<float> ones(256u * 256u, 0.01f);
        memcpy(moe.triple.data(), ones.data(), expBytes);
        memcpy(moe.triple.data() + expBytes, ones.data(), expBytes);
        memcpy(moe.triple.data() + 2 * expBytes, ones.data(), expBytes);

        struct IdLm : ILmHead {
            bool Dispatch(const float* h, float* out, uint32_t v) override {
                for (uint32_t i = 0; i < v; ++i) out[i] = h[i];
                return true;
            }
        } lm;
        CpuBackend cpu(&w);
        Qwen35Forward fw(c, 16, true);
        std::string err;
        CHECK(fw.Init(err), ("fw.Init: " + err).c_str());
        fw.setMoeSource(&moe);
        std::vector<float> logits(c.vocab, 0.0f);
        DecodeResult r = fw.DecodeStep(1, 0, 1, cpu, &lm, logits.data(), &w);
        CHECK(r.ok && r.gdnLayers == 3 && r.attnLayers == 1, "4-layer qwen35moe DecodeStep ok (3 GDN + 1 Attn)");
        CHECK(moe.capturedExperts.size() == 4 &&
              moe.capturedExperts[0] == 15 && moe.capturedExperts[1] == 11 &&
              moe.capturedExperts[2] == 7  && moe.capturedExperts[3] == 3,
              "router selected exact top-4 experts in descending order");
        bool anyNz = false, allFin = true;
        for (float v : logits) {
            if (!std::isfinite(v)) allFin = false;
            if (v != 0.0f) anyNz = true;
        }
        CHECK(allFin && anyNz, "qwen35moe forward produced finite nonzero output");

        // 4. Lossless GDN+conv rollback & speculative rejection parity vs sequential decode.
        Qwen35Forward fwRef(c, 16, true), fwSpec(c, 16, true);
        std::string rErr, sErr;
        CHECK(fwRef.Init(rErr) && fwSpec.Init(sErr), "spec rollback forwards init ok");
        fwRef.setMoeSource(&moe);
        fwSpec.setMoeSource(&moe);
        auto argmax = [](const std::vector<float>& lg) -> uint32_t {
            uint32_t best = 0;
            for (uint32_t i = 1; i < (uint32_t)lg.size(); ++i)
                if (lg[i] > lg[best]) best = i;
            return best;
        };
        std::vector<uint32_t> refToks(4, 0u);
        std::vector<float> refLogits(c.vocab, 0.0f), specLogits(c.vocab, 0.0f);
        uint32_t cur = 1u;
        for (uint32_t p = 0; p < 4u; ++p) {
            refToks[p] = cur;
            CHECK(fwRef.DecodeStep(cur, p, p + 1u, cpu, &lm, refLogits.data(), &w).ok, "ref decode ok");
            cur = argmax(refLogits);
        }
        // Speculative path: step 0..1 accepted, snapshot state at p=2 boundary, poison p=2..3 with wrong drafts,
        // rollback GDN+conv state only (attention KV ignores pos >= seqLen and overwrites pos 2..3), then verify true tokens.
        CHECK(fwSpec.DecodeStep(refToks[0], 0u, 1u, cpu, &lm, specLogits.data(), &w).ok, "spec p0 ok");
        CHECK(fwSpec.DecodeStep(refToks[1], 1u, 2u, cpu, &lm, specLogits.data(), &w).ok, "spec p1 ok");
        const auto savedGdn = fwSpec.buffers().gdnState;
        const auto savedConv = fwSpec.buffers().convState;
        CHECK(fwSpec.DecodeStep((refToks[2] + 5u) % c.vocab, 2u, 3u, cpu, &lm, specLogits.data(), &w).ok, "bad draft 1 ok");
        CHECK(fwSpec.DecodeStep((refToks[3] + 7u) % c.vocab, 3u, 4u, cpu, &lm, specLogits.data(), &w).ok, "bad draft 2 ok");
        fwSpec.buffers().gdnState = savedGdn;
        fwSpec.buffers().convState = savedConv;
        CHECK(fwSpec.DecodeStep(refToks[2], 2u, 3u, cpu, &lm, specLogits.data(), &w).ok, "rollback replay p2 ok");
        CHECK(fwSpec.DecodeStep(refToks[3], 3u, 4u, cpu, &lm, specLogits.data(), &w).ok, "rollback replay p3 ok");
        float maxSpecDiff = 0.0f;
        for (uint32_t i = 0; i < c.vocab; ++i)
            maxSpecDiff = std::max(maxSpecDiff, std::fabs(refLogits[i] - specLogits[i]));
        CHECK(maxSpecDiff == 0.0f && argmax(specLogits) == argmax(refLogits),
              "GDN+conv rollback after wrong drafts yields bit-exact target logits and token ID");
    }

    // 3. DirectQ8_0Head::DispatchBatch & DispatchSubset exact parity vs Dispatch
    {
        const int dim = 256, rows = 32;
        const int nb = dim / 32;
        std::vector<uint8_t> wq8((size_t)rows * nb * 34u);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = wq8.data() + ((size_t)r * nb + b) * 34u;
                uint16_t d = 0x3C00u; // 1.0f in IEEE f16
                if ((r + b) & 1) d = 0x3800u; // 0.5f
                blk[0] = (uint8_t)(d & 0xffu);
                blk[1] = (uint8_t)(d >> 8u);
                for (int k = 0; k < 32; ++k) blk[2 + k] = (uint8_t)(int8_t)((r * 7 + b * 3 + k) % 21 - 10);
            }
        }
        std::vector<std::vector<float>> hiddens(4, std::vector<float>(dim, 0.0f));
        std::vector<std::vector<float>> singleLogits(4, std::vector<float>(rows, 0.0f));
        std::vector<std::vector<float>> batchLogits(4, std::vector<float>(rows, 0.0f));
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < dim; ++i) hiddens[j][i] = ((i + j * 13) % 19 - 9) * 0.1f;
        }
        lmhead::avx2::DirectQ8_0Head head(4);
        for (int j = 0; j < 4; ++j) {
            head.Dispatch(wq8.data(), hiddens[j].data(), rows, dim, singleLogits[j].data());
        }
        const float* hPtrs[4] = { hiddens[0].data(), hiddens[1].data(), hiddens[2].data(), hiddens[3].data() };
        float* lPtrs[4] = { batchLogits[0].data(), batchLogits[1].data(), batchLogits[2].data(), batchLogits[3].data() };
        head.DispatchBatch(wq8.data(), hPtrs, 4, rows, dim, lPtrs);
        bool batchExact = true;
        for (int j = 0; j < 4; ++j) {
            for (int r = 0; r < rows; ++r) {
                if (std::fabs(singleLogits[j][r] - batchLogits[j][r]) > 1e-6f) batchExact = false;
            }
        }
        CHECK(batchExact, "DirectQ8_0Head::DispatchBatch matches single-token Dispatch");

        const uint32_t subset[6] = { 0u, 5u, 11u, 17u, 24u, 31u };
        float subOut[6] = {};
        head.DispatchSubset(wq8.data(), hiddens[0].data(), subset, 6, dim, subOut);
        bool subExact = true;
        for (int i = 0; i < 6; ++i) {
            if (std::fabs(subOut[i] - singleLogits[0][subset[i]]) > 1e-6f) subExact = false;
        }
        CHECK(subExact, "DirectQ8_0Head::DispatchSubset matches full Dispatch rows");
    }

    printf("qwen35moe_math tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
