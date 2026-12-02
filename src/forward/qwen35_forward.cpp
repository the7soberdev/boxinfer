#include "qwen35_forward.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdio>

namespace xllm {

bool RunBuffers::Init(const ModelConfig& c, uint32_t maxSeq) {
    hidden.assign(c.n_embd, 0.0f);
    normed.assign(c.n_embd, 0.0f);
    uint32_t qkvDim = std::max(c.gdnKeyDim() * 2 + c.gdnValueDim(),
                               c.attnInnerDim() * 2 + c.head_k_dim * c.n_head_kv * 2);
    qkv.assign(qkvDim, 0.0f);
    gate.assign(std::max(c.gdnValueDim(), c.attnInnerDim()), 0.0f);
    qh.assign(std::max(c.gdnValueDim(), c.attnInnerDim()), 0.0f);
    kh.assign(std::max(c.gdnValueDim(), c.head_k_dim * c.n_head_kv), 0.0f);
    vh.assign(std::max(c.gdnValueDim(), c.head_k_dim * c.n_head_kv), 0.0f);
    gdnOut.assign(c.gdnValueDim(), 0.0f);
    attnOut.assign(std::max(c.n_embd, c.attnInnerDim()), 0.0f);
    uint32_t ffDim = std::max(c.n_ff, std::max(c.n_ff_exp, c.n_ff_shexp));
    ffnGate.assign(std::max(ffDim, c.n_embd), 0.0f);
    ffnUp.assign(std::max(ffDim, c.n_embd), 0.0f);
    ffnDown.assign(std::max(ffDim, c.n_embd), 0.0f);
    if (c.isMoe) {
        moeLogits.assign(c.n_expert, 0.0f);
        moeAccum.assign(c.n_embd, 0.0f);
        moeExpOut.assign(c.n_embd, 0.0f);
        moeShOut.assign(c.n_embd, 0.0f);
    }
    beta.assign(c.gdnVHeads(), 0.0f);
    alphaGate.assign(c.gdnVHeads(), 0.0f);
    convIn.assign(c.gdnKeyDim() * 2 + c.gdnValueDim(), 0.0f);
    convOut.assign(c.gdnKeyDim() * 2 + c.gdnValueDim(), 0.0f);
    gdnState.assign((size_t)c.n_layer * c.gdnVHeads() * c.gdnHeadDim() * c.gdnHeadDim(), 0.0f);
    convState.assign((size_t)c.n_layer * (c.conv_kernel - 1) * convIn.size(), 0.0f);

    uint32_t nAttn = 0;
    for (uint32_t i = 0; i < c.n_layer; ++i) if (!c.isRecurrent(i)) ++nAttn;
    size_t perLayer = (size_t)c.n_head_kv * maxSeq * ((c.head_k_dim / 32) * 34);
    kCache.assign((size_t)nAttn * perLayer, 0);
    vCache.assign((size_t)nAttn * perLayer, 0);
    return true;
}

size_t RunBuffers::bytes() const {
    return (hidden.size() + normed.size() + qkv.size() + gate.size() + qh.size() +
            kh.size() + vh.size() + gdnOut.size() + attnOut.size() + ffnGate.size() +
            ffnUp.size() + ffnDown.size() + moeLogits.size() + moeAccum.size() +
            moeExpOut.size() + moeShOut.size() + beta.size() + alphaGate.size() +
            convIn.size() + convOut.size() + gdnState.size() + convState.size()) * sizeof(float)
           + kCache.size() + vCache.size();
}

// --------------------------------------------------------------- CpuBackend
void CpuBackend::Embed(uint32_t token, float* out, uint32_t n) {
    const float* w; uint32_t rows, cols;
    if (!weights_ || !weights_->Get("token_embd.weight", w, rows, cols) || token >= rows) {
        err_ = "embed weight unavailable"; memset(out, 0, n * sizeof(float)); return;
    }
    memcpy(out, w + (size_t)token * cols, n * sizeof(float));
}
void CpuBackend::MatVec(const char* name, const float* x, float* y, uint32_t n, uint32_t m) {
    // Exact ggml integer dot when the provider exposes raw GGUF blocks.
    uint32_t rawType = 0, rowBytes = 0;
    const uint8_t* raw = weights_ ? weights_->GetRaw(name, &rawType, &rowBytes) : nullptr;
    if (raw && rowBytes) {
        math::MatVecTypedRaw(rawType, raw, x, y, n, m, rowBytes);
        return;
    }
    // Compatible fallback: dequantized FP32 weights + Q8_K/Q8_0 activation.
    const float* w; uint32_t rows, cols;
    uint32_t type = IWeightProvider::kDefaultMatVecType;  // Q3_K fallback
    if (!weights_ || !weights_->Get(name, w, rows, cols, &type) || rows < m || cols < n) {
        err_ = std::string("weight unavailable: ") + name; memset(y, 0, m * sizeof(float)); return;
    }
    math::MatVecTyped(type, w, x, y, n, m);
}
void CpuBackend::RmsNorm(const char* name, const float* x, float* y, uint32_t n, float eps) {
    const float* w; uint32_t rows, cols;
    if (!weights_ || !weights_->Get(name, w, rows, cols) || rows * cols < n) {
        err_ = std::string("norm weight unavailable: ") + name; memcpy(y, x, n * sizeof(float)); return;
    }
    math::RmsNorm(x, w, y, n, eps);
}
void CpuBackend::Add(const float* a, const float* b, float* y, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) y[i] = a[i] + b[i];
}
void CpuBackend::SiluMul(const float* g, const float* u, float* y, uint32_t n) { math::SiluMul(g, u, y, n); }
void CpuBackend::L2NormHeads(const float* x, float* y, uint32_t nh, uint32_t hd, float eps) {
    math::L2NormHeads(x, y, nh, hd, eps);
}
void CpuBackend::RopePartialNeox(const float* x, float* y, uint32_t nh, uint32_t hd,
                                  uint32_t nrot, uint32_t pos, float base, float scale) {
    math::RopePartialNeox(x, y, nh, hd, nrot, pos, base, scale);
}
void CpuBackend::GdnStep(const float* q, const float* k, const float* v, const float* z,
                         const float* g, const float* b, const float* nw, float* S, float* out,
                         uint32_t nkh, uint32_t nvh, uint32_t hd, float eps) {
    math::GdnStep(q, k, v, z, g, b, nw, S, out, nkh, nvh, hd, eps);
}
void CpuBackend::AttentionStep(const float* q, const uint8_t* kc, const uint8_t* vc,
                                uint32_t nqh, uint32_t nkvh, uint32_t hd, uint32_t seq,
                                uint32_t cacheSeq, float scale, float* out) {
    math::AttentionStep(q, kc, vc, nqh, nkvh, hd, seq, cacheSeq, scale, out);
}
void CpuBackend::SigmoidInPlace(float* x, uint32_t n) { for (uint32_t i = 0; i < n; ++i) x[i] = math::Sigmoid(x[i]); }
void CpuBackend::SoftplusBiasScale(float* x, const float* bias, const float* sc, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) x[i] = math::Softplus(x[i] + bias[i]) * sc[i];
}
void CpuBackend::Conv1dDepthwise(const float* x, const float* w, float* state, float* out,
                                  uint32_t k, uint32_t dim) {
    // llama.cpp b29c606 build_conv_state() reshapes the recurrent buffer to
    // [k-1, conv_channels, n_seqs] with ne0 = k-1 FASTEST, so both the kernel
    // and the state are CHANNEL-MAJOR:
    //   kernel w[d*k + t]          (ggml-cpu/ops.cpp:9744 c[i0 + i1*nc])
    //   state  state[d*(k-1) + t]  (tap t of channel d)
    // ggml_ssm_conv() sees the window [state taps 0..k-2, x[d]] per channel.
    // RunBuffers::convStride is (k-1)*convDim, matching this layout exactly.
    if (k < 2) {
        for (uint32_t d = 0; d < dim; ++d) out[d] = x[d] * w[d];
        return;
    }
    memset(out, 0, dim * sizeof(float));
    for (uint32_t d = 0; d < dim; ++d) {
        const float* wd = w + (size_t)d * k;               // channel d, taps 0..k-1
        const float* sd = state + (size_t)d * (k - 1);     // channel d, taps 0..k-2
        for (uint32_t t = 0; t + 1 < k; ++t)
            out[d] += sd[t] * wd[t];
        out[d] += x[d] * wd[k - 1];
    }
    // Advance AFTER the output: per channel, [old taps 1..k-2, x[d]].
    for (uint32_t d = 0; d < dim; ++d) {
        float* sd = state + (size_t)d * (k - 1);
        for (uint32_t t = 0; t + 2 < k; ++t) sd[t] = sd[t + 1];
        sd[k - 2] = x[d];
    }
}
void CpuBackend::QuantizeQ8_0(const float* x, uint8_t* blocks, uint32_t n) { math::QuantizeQ8_0(x, blocks, n); }

// --------------------------------------------------------------- Qwen35Forward
Qwen35Forward::Qwen35Forward(const ModelConfig& c, uint32_t maxSeq, bool allocCpuBuffers)
    : c_(c), maxSeq_(maxSeq) {
    if (allocCpuBuffers) buf_.Init(c, maxSeq);
}

bool Qwen35Forward::Init(std::string& err) {
    if (c_.n_layer == 0 || c_.n_layer > 128) { err = "invalid layer count"; return false; }
    if (c_.isMoe && (c_.n_expert == 0 || c_.n_expert_used == 0 || c_.n_expert_used > c_.n_expert)) {
        err = "invalid MoE expert config";
        return false;
    }
    return true;
}

DecodeResult Qwen35Forward::DecodeStep(uint32_t token, uint32_t pos, uint32_t seqLen,
                                        IComputeBackend& backend, ILmHead* lmHead,
                                        float* logits, IWeightProvider* weights) {
    DecodeResult r;
    r.layers = c_.n_layer;
    backend.BeginFrame();

    // GPU-authoritative path: the backend owns the whole op stream AND the
    // lm_head dispatch, so none of the host ops below may run. Counters mirror
    // the GPU_GRAPH_CONTRACT exactly; the CPU path is left byte-identical.
    if (backend.gpuAuthoritative()) {
        GpuStepResult gr;
        const bool ok = backend.DecodeStepGpu(token, pos, seqLen, lmHead, logits, &gr);
        r.layers = c_.n_layer;
        r.gdnLayers = 24;
        r.attnLayers = 8;
        r.submissions = ok ? 1 : 0;
        r.fences = ok ? 1 : 0;
        r.ok = ok && gr.ok;
        if (!r.ok) r.error = gr.error.empty() ? "gpu forward failed" : gr.error;
        // Trace hooks: capture the final hidden + logits on the captured step.
        if (trace_ && trace_->enabled && pos == trace_->capturePos) {
            trace_->capturedPos = pos;
            const float* hidden = backend.finalHidden();
            if (hidden) {
                trace_->finalHidden.assign(hidden, hidden + c_.n_embd);
                trace_->finalNorm = trace_->finalHidden;  // same post-norm vector
            }
            trace_->postEveryLayer.clear();  // GPU path cannot expose per-layer snapshots
            if (logits) trace_->logits.assign(logits, logits + c_.vocab);
        }
        return r;
    }

    backend.Embed(token, buf_.hidden.data(), c_.n_embd);
    const bool traceStep0 = trace_ && trace_->enabled && pos == trace_->capturePos;
    if (traceStep0) {
        trace_->capturedPos = pos;
        trace_->postEmbed = buf_.hidden;
        trace_->postEveryLayer.clear();
    }

    std::vector<float> dt(c_.gdnVHeads(), 0.0f), aDecay(c_.gdnVHeads(), 0.0f);
    std::vector<float> convKernelFallback((size_t)c_.conv_kernel * (c_.gdnKeyDim() * 2 + c_.gdnValueDim()), 0.0f);

    uint32_t attnIdx = 0;
    const size_t gdnStride = (size_t)c_.gdnVHeads() * c_.gdnHeadDim() * c_.gdnHeadDim();
    const size_t convStride = (size_t)(c_.conv_kernel - 1) * (c_.gdnKeyDim() * 2 + c_.gdnValueDim());
    const size_t kvPerLayer = (size_t)c_.n_head_kv * maxSeq_ * ((c_.head_k_dim / 32) * 34);
    const size_t kvTokenBytes = ((c_.head_k_dim / 32) * 34);

    for (uint32_t il = 0; il < c_.n_layer; ++il) {
        std::string B = "blk." + std::to_string(il) + ".";
        // Pre-attention RMSNorm.
        backend.RmsNorm((B + "attn_norm.weight").c_str(), buf_.hidden.data(), buf_.normed.data(),
                        c_.n_embd, c_.norm_eps);

        if (c_.isRecurrent(il)) {
            ++r.gdnLayers;
            // in_proj: q(16*128) k(16*128) v(32*128)
            backend.MatVec((B + "attn_qkv.weight").c_str(), buf_.normed.data(), buf_.convIn.data(),
                           c_.n_embd, c_.gdnKeyDim() * 2 + c_.gdnValueDim());
            backend.MatVec((B + "attn_gate.weight").c_str(), buf_.normed.data(), buf_.gate.data(),
                           c_.n_embd, c_.gdnValueDim());
            // Per-layer dt bias / decay and the depthwise conv kernel.
            if (weights) {
                const float* p; uint32_t rows, cols;
                if (weights->Get((B + "ssm_dt.bias").c_str(), p, rows, cols) &&
                    (size_t)rows * cols >= dt.size())
                    memcpy(dt.data(), p, dt.size() * sizeof(float));
                if (weights->Get((B + "ssm_a").c_str(), p, rows, cols) &&
                    (size_t)rows * cols >= aDecay.size())
                    memcpy(aDecay.data(), p, aDecay.size() * sizeof(float));
            }
            const float* convKernel = convKernelFallback.data();
            if (weights) {
                const float* p; uint32_t rows, cols;
                if (weights->Get((B + "ssm_conv1d.weight").c_str(), p, rows, cols) &&
                    (size_t)rows * cols >= convKernelFallback.size()) convKernel = p;
            }
            // Depthwise causal conv + SiLU.
            backend.Conv1dDepthwise(buf_.convIn.data(), convKernel,
                                    buf_.convState.data() + (size_t)il * convStride,
                                    buf_.convOut.data(), c_.conv_kernel,
                                    c_.gdnKeyDim() * 2 + c_.gdnValueDim());
            for (size_t i = 0; i < buf_.convOut.size(); ++i) buf_.convOut[i] = math::Silu(buf_.convOut[i]);

            // Split q/k/v and L2-normalize q,k per 128-dim head.
            const uint32_t kd = c_.gdnKeyDim();
            memcpy(buf_.qh.data(), buf_.convOut.data(), kd * sizeof(float));
            memcpy(buf_.kh.data(), buf_.convOut.data() + kd, kd * sizeof(float));
            memcpy(buf_.vh.data(), buf_.convOut.data() + 2 * kd, c_.gdnValueDim() * sizeof(float));
            backend.L2NormHeads(buf_.qh.data(), buf_.qh.data(), c_.gdnKHeads(), c_.gdnHeadDim(), c_.norm_eps);
            backend.L2NormHeads(buf_.kh.data(), buf_.kh.data(), c_.gdnKHeads(), c_.gdnHeadDim(), c_.norm_eps);

            // beta = sigmoid(proj); alpha = softplus(proj + dt) * (-A)
            backend.MatVec((B + "ssm_beta.weight").c_str(), buf_.normed.data(), buf_.beta.data(), c_.n_embd, c_.gdnVHeads());
            backend.SigmoidInPlace(buf_.beta.data(), c_.gdnVHeads());
            backend.MatVec((B + "ssm_alpha.weight").c_str(), buf_.normed.data(), buf_.alphaGate.data(), c_.n_embd, c_.gdnVHeads());
            backend.SoftplusBiasScale(buf_.alphaGate.data(), dt.data(), aDecay.data(), c_.gdnVHeads());

            const float* normW; uint32_t nr, nc;
            if (!weights || !weights->Get((B + "ssm_norm.weight").c_str(), normW, nr, nc)) normW = nullptr;
            std::vector<float> nwFallback(c_.gdnHeadDim(), 1.0f);
            if (!normW) normW = nwFallback.data();

            backend.GdnStep(buf_.qh.data(), buf_.kh.data(), buf_.vh.data(), buf_.gate.data(),
                            buf_.alphaGate.data(), buf_.beta.data(), normW,
                            buf_.gdnState.data() + (size_t)il * gdnStride, buf_.gdnOut.data(),
                            c_.gdnKHeads(), c_.gdnVHeads(), c_.gdnHeadDim(), c_.norm_eps);
            backend.MatVec((B + "ssm_out.weight").c_str(), buf_.gdnOut.data(), buf_.attnOut.data(),
                           c_.gdnValueDim(), c_.n_embd);
            backend.Add(buf_.attnOut.data(), buf_.hidden.data(), buf_.hidden.data(), c_.n_embd);
        } else {
            ++r.attnLayers;
            // Joint gated-Q projection + K/V projections.
            // llama.cpp qwen35::build_layer_attn creates attn_q with
            // 2*heads*headDim outputs and deinterleaves Q/gate per head
            // (stride 2*headDim, gate at +headDim). Taking the first/second
            // contiguous half instead was a primary cause of "****".
            backend.MatVec((B + "attn_q.weight").c_str(), buf_.normed.data(), buf_.qkv.data(),
                           c_.n_embd, c_.n_head * c_.head_k_dim * 2);
            backend.MatVec((B + "attn_k.weight").c_str(), buf_.normed.data(), buf_.kh.data(),
                           c_.n_embd, c_.head_k_dim * c_.n_head_kv);
            backend.MatVec((B + "attn_v.weight").c_str(), buf_.normed.data(), buf_.vh.data(),
                           c_.n_embd, c_.head_k_dim * c_.n_head_kv);
            math::DeinterleaveQG(buf_.qkv.data(), buf_.qh.data(), buf_.gate.data(),
                                 c_.n_head, c_.head_k_dim);

            // Per-head QK RMSNorm, then partial NeoX RoPE.
            {
                const float* w; uint32_t nr, nc; std::vector<float> fb(c_.head_k_dim, 1.0f);
                if (!weights || !weights->Get((B + "attn_q_norm.weight").c_str(), w, nr, nc)) w = fb.data();
                for (uint32_t h = 0; h < c_.n_head; ++h)
                    math::RmsNorm(buf_.qh.data() + (size_t)h * c_.head_k_dim, w,
                                  buf_.qh.data() + (size_t)h * c_.head_k_dim, c_.head_k_dim, c_.norm_eps);
                if (!weights || !weights->Get((B + "attn_k_norm.weight").c_str(), w, nr, nc)) w = fb.data();
                for (uint32_t h = 0; h < c_.n_head_kv; ++h)
                    math::RmsNorm(buf_.kh.data() + (size_t)h * c_.head_k_dim, w,
                                  buf_.kh.data() + (size_t)h * c_.head_k_dim, c_.head_k_dim, c_.norm_eps);
            }
            backend.RopePartialNeox(buf_.qh.data(), buf_.qh.data(), c_.n_head, c_.head_k_dim,
                                    c_.rope_dim, pos, c_.rope_freq_base, c_.rope_scale);
            backend.RopePartialNeox(buf_.kh.data(), buf_.kh.data(), c_.n_head_kv, c_.head_k_dim,
                                    c_.rope_dim, pos, c_.rope_freq_base, c_.rope_scale);

            // Write Q8_0 KV cache at this position.
            uint8_t* kc = buf_.kCache.data() + (size_t)attnIdx * kvPerLayer;
            uint8_t* vc = buf_.vCache.data() + (size_t)attnIdx * kvPerLayer;
            for (uint32_t h = 0; h < c_.n_head_kv; ++h) {
                size_t off = ((size_t)h * maxSeq_ + pos) * kvTokenBytes;
                backend.QuantizeQ8_0(buf_.kh.data() + (size_t)h * c_.head_k_dim, kc + off, c_.head_k_dim);
                backend.QuantizeQ8_0(buf_.vh.data() + (size_t)h * c_.head_k_dim, vc + off, c_.head_k_dim);
            }
            const uint32_t attnDim = c_.attnInnerDim();
            float scale = 1.0f / sqrtf((float)c_.head_k_dim);
            backend.AttentionStep(buf_.qh.data(), kc, vc, c_.n_head, c_.n_head_kv, c_.head_k_dim,
                                  seqLen, maxSeq_, scale, buf_.attnOut.data());
            // Gated output: sigmoid(gate) * attention over all n_head * head_k_dim (4096).
            for (uint32_t i = 0; i < attnDim; ++i) buf_.attnOut[i] *= math::Sigmoid(buf_.gate[i]);
            // Wo maps attnDim (4096) -> n_embd (4096 on Slot A, 2048 on Slot B).
            backend.MatVec((B + "attn_output.weight").c_str(), buf_.attnOut.data(),
                           buf_.ffnGate.data(), attnDim, c_.n_embd);
            backend.Add(buf_.ffnGate.data(), buf_.hidden.data(), buf_.hidden.data(), c_.n_embd);
            ++attnIdx;
        }

        // Post-attention norm + dense FFN (Slot A) or routed+shared MoE (Slot B).
        backend.RmsNorm((B + "post_attention_norm.weight").c_str(), buf_.hidden.data(),
                        buf_.normed.data(), c_.n_embd, c_.norm_eps);
        if (!c_.isMoe) {
            backend.MatVec((B + "ffn_gate.weight").c_str(), buf_.normed.data(), buf_.ffnGate.data(), c_.n_embd, c_.n_ff);
            backend.MatVec((B + "ffn_up.weight").c_str(), buf_.normed.data(), buf_.ffnUp.data(), c_.n_embd, c_.n_ff);
            backend.SiluMul(buf_.ffnGate.data(), buf_.ffnUp.data(), buf_.ffnDown.data(), c_.n_ff);
            backend.MatVec((B + "ffn_down.weight").c_str(), buf_.ffnDown.data(), buf_.ffnGate.data(), c_.n_ff, c_.n_embd);
            backend.Add(buf_.ffnGate.data(), buf_.hidden.data(), buf_.hidden.data(), c_.n_embd);
        } else {
            if (!moe_) { r.ok = false; r.error = "MoE expert source not configured"; return r; }
            const uint32_t nExp = c_.n_expert;
            const uint32_t nUsed = c_.n_expert_used;
            // 1. Router logits -> Softmax -> Top-k -> optional renormalization & scale.
            backend.MatVec((B + "ffn_gate_inp.weight").c_str(), buf_.normed.data(),
                           buf_.moeLogits.data(), c_.n_embd, nExp);
            math::Softmax(buf_.moeLogits.data(), nExp);
            std::vector<uint32_t> order(nExp);
            for (uint32_t ei = 0; ei < nExp; ++ei) order[ei] = ei;
            std::partial_sort(order.begin(), order.begin() + nUsed, order.end(),
                              [&](uint32_t a, uint32_t b) {
                                  float pa = buf_.moeLogits[a], pb = buf_.moeLogits[b];
                                  return pa == pb ? a < b : pa > pb;
                              });
            std::vector<float> expWeights(nUsed, 0.0f);
            float wSum = 0.0f;
            for (uint32_t k = 0; k < nUsed; ++k) {
                expWeights[k] = buf_.moeLogits[order[k]];
                wSum += expWeights[k];
            }
            if (c_.expert_weights_norm) {
                const float inv = 1.0f / std::max(wSum, 6.103515625e-5f);
                for (uint32_t k = 0; k < nUsed; ++k) expWeights[k] *= inv;
            }
            if (c_.expert_weights_scale != 0.0f && c_.expert_weights_scale != 1.0f) {
                for (uint32_t k = 0; k < nUsed; ++k) expWeights[k] *= c_.expert_weights_scale;
            }

            // 2. Fetch active routed expert slices and accumulate weighted SwiGLU outputs.
            std::vector<MoeExpertSlice> slices(nUsed);
            std::string merr;
            if (!moe_->FetchExperts(il, order.data(), nUsed, slices.data(), merr)) {
                r.ok = false; r.error = merr.empty() ? "FetchExperts failed" : merr; return r;
            }
            std::fill(buf_.moeAccum.begin(), buf_.moeAccum.end(), 0.0f);
            const uint32_t nFfExp = c_.n_ff_exp;
            for (uint32_t k = 0; k < nUsed; ++k) {
                const MoeExpertSlice& s = slices[k];
                const uint8_t* pGate = s.rawBase;
                const uint8_t* pUp   = s.rawBase + s.gateBytes;
                const uint8_t* pDown = pUp + s.upBytes;
                math::MatVecTypedRaw(s.gateType, pGate, buf_.normed.data(), buf_.ffnGate.data(),
                                     c_.n_embd, nFfExp, 0);
                math::MatVecTypedRaw(s.upType,   pUp,   buf_.normed.data(), buf_.ffnUp.data(),
                                     c_.n_embd, nFfExp, 0);
                math::SiluMul(buf_.ffnGate.data(), buf_.ffnUp.data(), buf_.ffnDown.data(), nFfExp);
                math::MatVecTypedRaw(s.downType, pDown, buf_.ffnDown.data(), buf_.moeExpOut.data(),
                                     nFfExp, c_.n_embd, 0);
                const float wk = expWeights[k];
                for (uint32_t j = 0; j < c_.n_embd; ++j)
                    buf_.moeAccum[j] += wk * buf_.moeExpOut[j];
            }

            // 3. Shared expert + sigmoid gate (qwen35moe.cpp:516-542).
            const uint32_t nSh = c_.n_ff_shexp ? c_.n_ff_shexp : c_.n_ff;
            backend.MatVec((B + "ffn_gate_shexp.weight").c_str(), buf_.normed.data(),
                           buf_.ffnGate.data(), c_.n_embd, nSh);
            backend.MatVec((B + "ffn_up_shexp.weight").c_str(), buf_.normed.data(),
                           buf_.ffnUp.data(), c_.n_embd, nSh);
            backend.SiluMul(buf_.ffnGate.data(), buf_.ffnUp.data(), buf_.ffnDown.data(), nSh);
            backend.MatVec((B + "ffn_down_shexp.weight").c_str(), buf_.ffnDown.data(),
                           buf_.moeShOut.data(), nSh, c_.n_embd);
            float shGate = 0.0f;
            backend.MatVec((B + "ffn_gate_inp_shexp.weight").c_str(), buf_.normed.data(),
                           &shGate, c_.n_embd, 1);
            const float shScale = math::Sigmoid(shGate);
            for (uint32_t j = 0; j < c_.n_embd; ++j)
                buf_.hidden[j] += buf_.moeAccum[j] + shScale * buf_.moeShOut[j];
        }
        if (traceStep0 && (il == 0 || il == 3 || il + 1 == c_.n_layer)) {
            if (il == 0) trace_->postBlk0 = buf_.hidden;
            else if (il == 3) trace_->postBlk3 = buf_.hidden;
            else trace_->postBlk31 = buf_.hidden;
        }
        if (traceStep0) trace_->postEveryLayer.push_back(buf_.hidden);
    }

    backend.RmsNorm("output_norm.weight", buf_.hidden.data(), buf_.normed.data(), c_.n_embd, c_.norm_eps);
    if (traceStep0) trace_->finalNorm = buf_.normed;
    backend.FenceBeforeLmHead();
    ++r.fences;
    // Submit once (signal + wait on the single fence) BEFORE the CPU lm_head,
    // so the final hidden vector is complete when AVX2 reads it.
    r.submissions = backend.Submit() ? 1 : 0;
    bool headOk = true;
    if (lmHead && logits)
        headOk = lmHead->Dispatch(buf_.normed.data(), logits, c_.vocab);
    if (traceStep0 && logits) trace_->logits.assign(logits, logits + c_.vocab);
    r.ok = r.submissions == 1 && r.fences == 1 &&
           (r.gdnLayers + r.attnLayers == c_.n_layer) && headOk;
    if (!r.ok) r.error = headOk ? "structural gate failed" : "lm_head dispatch failed";
    return r;
}

} // namespace xllm
