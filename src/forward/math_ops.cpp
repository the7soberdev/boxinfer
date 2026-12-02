#include "math_ops.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

namespace xllm { namespace math {

void RmsNorm(const float* x, const float* w, float* y, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

void L2NormHeads(const float* x, float* y, uint32_t nHeads, uint32_t headDim, float eps) {
    for (uint32_t h = 0; h < nHeads; ++h) {
        const float* p = x + (size_t)h * headDim;
        float* o = y + (size_t)h * headDim;
        double ss = 0.0;
        for (uint32_t i = 0; i < headDim; ++i) ss += (double)p[i] * p[i];
        float inv = 1.0f / sqrtf((float)ss + eps);
        for (uint32_t i = 0; i < headDim; ++i) o[i] = p[i] * inv;
    }
}

void DeinterleaveQG(const float* src, float* q, float* gate, uint32_t nHeads, uint32_t headDim) {
    for (uint32_t h = 0; h < nHeads; ++h) {
        const float* p = src + (size_t)h * 2 * headDim;
        memcpy(q + (size_t)h * headDim, p, headDim * sizeof(float));
        memcpy(gate + (size_t)h * headDim, p + headDim, headDim * sizeof(float));
    }
}

void RopePartialNeox(const float* x, float* y, uint32_t nHeads, uint32_t headDim,
                     uint32_t nRot, uint32_t pos, float base, float scale,
                     float origCtx, float betaFast, float betaSlow) {
    // Text path of llama.cpp ggml_rope_multi() + rope_yarn(): MRoPE sections
    // [11,11,10,0] all receive the same position, so frequencies reduce to
    // theta_k = pos * base^(-2k/nRot); YaRN then interpolates the high dims.
    const float freqScale = scale > 0.0f ? 1.0f / scale : 1.0f;
    const float extFactor = scale > 1.0f ? 1.0f : 0.0f; // GGUF has no yarn_ext_factor => 1 for YARN
    const float thetaScale = powf(base, -2.0f / (float)nRot);
    auto corrDim = [&](float beta) {
        return (float)nRot * logf(origCtx / (beta * 2.0f * 3.14159265f)) /
               (2.0f * logf(base));
    };
    float low  = floorf(corrDim(betaFast));  if (low  < 0.0f) low = 0.0f;
    float high = ceilf(corrDim(betaSlow));   if (high > (float)nRot - 1.0f) high = (float)nRot - 1.0f;
    // ggml-cpu/ops.cpp::rope_yarn() multiplies cos/sin by
    // (1 + 0.1*log(1/freq_scale)) whenever ext_factor != 0. llama-context.cpp
    // cancels the *separate* yarn_attn_factor first (yarn_ext_factor != 0), so
    // the incoming mscale is 1 and this internal factor remains: for factor=4
    // the net rotation magnitude is 1 + 0.1*log(4) = 1.1386294365.
    const float mscale = extFactor != 0.0f
        ? 1.0f + 0.1f * logf(1.0f / freqScale) : 1.0f;
    memcpy(y, x, (size_t)nHeads * headDim * sizeof(float));
    // Qwen3.5 is LLAMA_ROPE_TYPE_IMROPE (llama.cpp llama_model_rope_type()).
    // ggml-cpu/ops.cpp calls rotate_pairs(n_dims, n_dims/2, cache, ...), whose
    // pair index is ic = i0/2 and partner is ic + n_dims/2. Therefore the
    // rotated pairs are (i, i+nRot/2) for i in [0, nRot/2) -- split-half /
    // NEOX ordering, NOT consecutive (i, i+1). The latter was a root cause of
    // step-0 logits divergence on the 8 full-attention layers.
    const uint32_t half = nRot / 2;
    for (uint32_t h = 0; h < nHeads; ++h) {
        float* p = y + (size_t)h * headDim;
        float theta = (float)pos;
        for (uint32_t i = 0; i < half; ++i) {
            float thetaInterp = freqScale * theta;
            float yr = ((float)i - low) / std::max(0.001f, high - low);
            float ramp = 1.0f - std::min(1.0f, std::max(0.0f, yr));
            float mix = ramp * extFactor;
            float ang = thetaInterp * (1.0f - mix) + theta * mix;
            float c = cosf(ang) * mscale, s = sinf(ang) * mscale;
            float a = p[i], b = p[i + half];
            p[i] = a * c - b * s;
            p[i + half] = a * s + b * c;
            theta *= thetaScale;
        }
    }
}

static uint16_t RD16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t F32Bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float F32FromBits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

// Exact ggml b29c606 ggml_compute_fp16_to_fp32 (ggml-impl.h:396-417). The old
// manual subnormal branch produced mant*2^-25 instead of mant*2^-24 (2x low).
static float HalfToFloat(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const float normalized = F32FromBits((two_w >> 4) + (0xE0u << 23)) * 0x1.0p-112f;
    const float denorm = F32FromBits((two_w >> 17) | (126u << 23)) - 0.5f;
    const uint32_t bits = sign | (two_w < (1u << 27) ? F32Bits(denorm) : F32Bits(normalized));
    return F32FromBits(bits);
}

void DequantQ8_0(const uint8_t* blocks, float* out, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t* blk = blocks + (size_t)(i / 32) * 34;
        float d = HalfToFloat(RD16(blk));
        out[i] = (float)(int8_t)blk[2 + (i % 32)] * d;
    }
}

// Exact ggml b29c606 ggml_compute_fp32_to_fp16 (ggml-impl.h:418-437):
// round-to-nearest-even, including subnormals. The old version truncated the
// mantissa and flushed subnormals to zero.
static uint16_t FloatToHalf(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    const uint32_t w = F32Bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    base = F32FromBits((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = F32Bits(base);
    const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits & 0x00000FFFu;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

// Mirrors ggml-quants.c:276-298 quantize_row_q8_0_ref.
void QuantizeQ8_0(const float* x, uint8_t* blocks, uint32_t n) {
    for (uint32_t i = 0; i < n; i += 32) {
        uint8_t* blk = blocks + (size_t)(i / 32) * 34;
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32 && i + j < n; ++j) amax = std::max(amax, fabsf(x[i + j]));
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;   // d == 0 stays zero (half 0x0000)
        const uint16_t dh = FloatToHalf(d);
        blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
        for (uint32_t j = 0; j < 32; ++j) {
            const float v = (i + j < n) ? x[i + j] * id : 0.0f;
            const int q = (int)roundf(v);
            blk[2 + j] = (uint8_t)(int8_t)std::max(-127, std::min(127, q));
        }
    }
}

void GdnStep(const float* q, const float* k, const float* v, const float* z,
             const float* gate, const float* beta, const float* normW, float* S,
             float* out, uint32_t nKHeads, uint32_t nVHeads, uint32_t headDim,
             float eps) {
    const size_t mat = (size_t)headDim * headDim;
    // llama.cpp b29c606 build_delta_net_autoregressive() (delta-net-base.cpp:289-371):
    //   g = exp(gate); s *= g;
    //   sk[j] = sum_i s[i][j]*k[i]   (ggml_sum_rows on s*k, k broadcast on dim0)
    //   d[j]  = (v[j] - sk[j])*beta
    //   s[i][j] += k[i]*d[j]
    //   o[j] = sum_i s[i][j]*q[i] * (1/sqrt(S_k))
    // Here i is the KEY index and j the VALUE index. The previous version
    // used u[i]=v[i]-g*(S@k)[i] and outer(u,k), i.e. the transposed recurrence.
    // qScale, exp(gate), beta, normW, Silu(z) and the float/double order are
    // preserved; only the state orientation follows llama.cpp now.
    const float qScale = 1.0f / sqrtf((float)headDim);
    std::vector<float> sk(headDim), d(headDim);
    size_t vOff = 0;
    for (uint32_t h = 0; h < nVHeads; ++h) {
        const uint32_t kh = h % nKHeads;   // ggml_repeat_4d order: head % nKHeads
        const float* qh = q + (size_t)kh * headDim;
        const float* khv = k + (size_t)kh * headDim;
        const float* vh = v + vOff;
        const float* zh = z + vOff;
        float* s = S + (size_t)h * mat;
        const float g = expf(gate[h]), b = beta[h];

        // sk[j] = sum_i (g*S[i][j]) * k[i]; finish before touching the state.
        for (uint32_t j = 0; j < headDim; ++j) {
            double dot = 0.0;
            for (uint32_t i = 0; i < headDim; ++i) {
                const float sd = g * s[(size_t)i * headDim + j];
                dot += (double)sd * (double)khv[i];
            }
            sk[j] = (float)dot;
        }
        for (uint32_t j = 0; j < headDim; ++j)
            d[j] = b * (vh[j] - sk[j]);

        // S = g*S + outer(k, d): slot [i][j] receives k[i]*d[j].
        for (uint32_t i = 0; i < headDim; ++i) {
            const float ki = khv[i];
            float* si = s + (size_t)i * headDim;
            for (uint32_t j = 0; j < headDim; ++j)
                si[j] = g * si[j] + ki * d[j];
        }

        // o = rms_norm(S^T q) * silu(z)  (ssm_norm weight has +1 baked in)
        float* oh = out + vOff;
        double ss = 0.0;
        for (uint32_t j = 0; j < headDim; ++j) {
            double dot = 0.0;
            for (uint32_t i = 0; i < headDim; ++i)
                dot += (double)s[(size_t)i * headDim + j] * (double)qh[i];
            oh[j] = (float)dot * qScale; ss += (double)oh[j] * oh[j];
        }
        const float inv = 1.0f / sqrtf((float)(ss / headDim) + eps);
        for (uint32_t j = 0; j < headDim; ++j)
            oh[j] = oh[j] * inv * normW[j] * Silu(zh[j]);
        vOff += headDim;
    }
}

void Softmax(float* x, uint32_t n) {
    float mx = x[0];
    for (uint32_t i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = 1.0f / (float)sum;
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

void AttentionStep(const float* q, const uint8_t* kCache, const uint8_t* vCache,
                   uint32_t nQHeads, uint32_t nKVHeads, uint32_t headDim,
                   uint32_t seqLen, uint32_t cacheSeq, float scale, float* out) {
    std::vector<float> kd((size_t)headDim), vd((size_t)headDim);
    std::vector<float> scores(seqLen);
    for (uint32_t h = 0; h < nQHeads; ++h) {
        const uint32_t kh = h / (nQHeads / nKVHeads);
        const float* qh = q + (size_t)h * headDim;
        float* oh = out + (size_t)h * headDim;
        memset(oh, 0, headDim * sizeof(float));
        for (uint32_t t = 0; t < seqLen; ++t) {
            DequantQ8_0(kCache + ((size_t)kh * cacheSeq + t) * ((headDim / 32) * 34), kd.data(), headDim);
            double dot = 0.0;
            for (uint32_t i = 0; i < headDim; ++i) dot += (double)qh[i] * kd[i];
            scores[t] = (float)dot * scale;
        }
        Softmax(scores.data(), seqLen);
        for (uint32_t t = 0; t < seqLen; ++t) {
            DequantQ8_0(vCache + ((size_t)kh * cacheSeq + t) * ((headDim / 32) * 34), vd.data(), headDim);
            float a = scores[t];
            for (uint32_t i = 0; i < headDim; ++i) oh[i] += a * vd[i];
        }
    }
}

// ggml b29c606 nearest_int() (ggml-quants.c:621): round-to-nearest-even via
// the 2^23 magic-add bit trick.
static int NNInt(float f) {
    float v = f + 12582912.f;
    uint32_t u; memcpy(&u, &v, 4);
    return (int)(u & 0x007fffffu) - 0x00400000;
}

// ggml b29c606 quantize_row_q8_K_ref (ggml-quants.c:2768) on the activation.
// K-quant mul_mat_vec kernels consume a Q8_K activation, so an exact-F32
// dequant * F32 activation dot differs from ground truth by ~5% even when the
// dequantized weight is bit-exact. W is the already dequantized FP32 weight
// row-major [outRows][inCols]; its sub-block scales are already applied, so
// dotting it with (d_q8k * q) reproduces ggml's integer sub-block dot.
static void MatVecQ8K(const float* W, const float* x, float* y, uint32_t inCols, uint32_t outRows) {
    const uint32_t nb = (inCols + 255u) / 256u;
    std::vector<int8_t> q(inCols, 0);
    std::vector<float> dq(nb, 0.f);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t off = b * 256u;
        const uint32_t cnt = std::min<uint32_t>(256u, inCols - off);
        const float* xb = x + off;
        float mx = 0.f, amx = 0.f;
        for (uint32_t j = 0; j < cnt; ++j) {
            const float ax = fabsf(xb[j]);
            if (ax > amx) { amx = ax; mx = xb[j]; }
        }
        if (!amx) { dq[b] = 0.f; continue; }   // qs stay zero
        const float iscale = -127.f / mx;      // signed max, not -128/max
        for (uint32_t j = 0; j < cnt; ++j)
            q[off + j] = (int8_t)std::min(127, NNInt(iscale * xb[j]));
        dq[b] = 1.f / iscale;                  // exact ggml d = 1/iscale
    }
    for (uint32_t r = 0; r < outRows; ++r) {
        const float* row = W + (size_t)r * inCols;
        double s = 0.0;
        for (uint32_t c = 0; c < inCols; ++c)
            s += (double)row[c] * ((double)dq[c / 256u] * (double)q[c]);
        y[r] = (float)s;
    }
}

// ggml b29c606 quantize_row_q8_0_ref (ggml-quants.c:276-298): 32-element
// blocks, d = amax/127 (never a fallback 1/127), q = roundf(x * (1/d)).
static void MatVecQ8_0(const float* W, const float* x, float* y, uint32_t inCols, uint32_t outRows) {
    const uint32_t nb = (inCols + 31u) / 32u;
    std::vector<int8_t> q(inCols, 0);
    std::vector<float> dq(nb, 0.f);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t off = b * 32u;
        const uint32_t cnt = std::min<uint32_t>(32u, inCols - off);
        float amx = 0.f;
        for (uint32_t j = 0; j < cnt; ++j) amx = std::max(amx, fabsf(x[off + j]));
        const float d = amx / 127.f;
        if (!d) continue;
        const float id = 1.f / d;
        dq[b] = d;
        for (uint32_t j = 0; j < cnt; ++j)
            q[off + j] = (int8_t)std::max(-127, std::min(127, (int)roundf(x[off + j] * id)));
    }
    for (uint32_t r = 0; r < outRows; ++r) {
        const float* row = W + (size_t)r * inCols;
        double s = 0.0;
        for (uint32_t c = 0; c < inCols; ++c)
            s += (double)row[c] * ((double)dq[c / 32u] * (double)q[c]);
        y[r] = (float)s;
    }
}

// ----------------------------------------- exact ggml quantized raw-block dot
struct Q8KAct {
    std::vector<float> d;        // per 256-block (K-quants) or 32-block (Q8_0)
    std::vector<int8_t> qs;
    std::vector<int16_t> bsums;  // per 16-element group, K-quants only
};

static void QuantizeQ8KAct(const float* x, uint32_t n, Q8KAct& a) {
    const uint32_t nb = (n + 255u) / 256u;
    // Pad to whole 256-blocks: full-block readers must not see an unpadded tail.
    a.d.assign(nb, 0.f); a.qs.assign((size_t)nb * 256u, 0); a.bsums.assign((size_t)nb * 16, 0);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t off = b * 256u;
        const uint32_t cnt = std::min<uint32_t>(256u, n - off);
        float mx = 0.f, amx = 0.f;
        for (uint32_t j = 0; j < cnt; ++j) {
            const float ax = fabsf(x[off + j]);
            if (ax > amx) { amx = ax; mx = x[off + j]; }
        }
        if (!amx) continue;
        const float iscale = -127.f / mx;
        for (uint32_t j = 0; j < cnt; ++j)
            a.qs[off + j] = (int8_t)std::min(127, NNInt(iscale * x[off + j]));
        a.d[b] = 1.f / iscale;
        for (uint32_t g = 0; g < 16; ++g) {
            int s = 0;
            for (int l = 0; l < 16; ++l) s += a.qs[off + g * 16 + l];
            a.bsums[b * 16 + g] = (int16_t)s;
        }
    }
}

static void QuantizeQ8_0Act(const float* x, uint32_t n, Q8KAct& a) {
    const uint32_t nb = (n + 31u) / 32u;
    // Pad to whole 32-blocks for the same tail-safety reason.
    a.d.assign(nb, 0.f); a.qs.assign((size_t)nb * 32u, 0); a.bsums.clear();
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t off = b * 32u;
        const uint32_t cnt = std::min<uint32_t>(32u, n - off);
        float amx = 0.f;
        for (uint32_t j = 0; j < cnt; ++j) amx = std::max(amx, fabsf(x[off + j]));
        const float d = amx / 127.f;
        if (!d) continue;
        a.d[b] = d;
        const float id = 1.f / d;
        for (uint32_t j = 0; j < cnt; ++j)
            a.qs[off + j] = (int8_t)std::max(-127, std::min(127, (int)roundf(x[off + j] * id)));
    }
}

static bool RawGeom(uint32_t type, uint32_t& be, uint32_t& bb) {
    switch (type) {
        case 0:  be = 1;   bb = 4;   return true;   // F32
        case 8:  be = 32;  bb = 34;  return true;   // Q8_0
        case 11: be = 256; bb = 110; return true;   // Q3_K
        case 12: be = 256; bb = 144; return true;   // Q4_K
        case 13: be = 256; bb = 176; return true;   // Q5_K
        case 14: be = 256; bb = 210; return true;   // Q6_K
        default: return false;
    }
}

// ggml-cpu/quants.c::ggml_vec_dot_q3_K_q8_K_generic
static float DotQ3K(const uint8_t* w, const Q8KAct& a, uint32_t blk) {
    int8_t aux8[256];
    {
        // block_q3_K: hmask[0..31], qs[32..95], scales[96..107], d[108..109]
        const uint8_t* q3 = w + 32; const uint8_t* hm = w;
        int8_t* p = aux8; uint8_t m = 1;
        for (int j = 0; j < 256; j += 128) {
            for (int l = 0; l < 32; ++l) p[l] = (int8_t)(q3[l] & 3);
            for (int l = 0; l < 32; ++l) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) p[l] = (int8_t)((q3[l] >> 2) & 3);
            for (int l = 0; l < 32; ++l) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) p[l] = (int8_t)((q3[l] >> 4) & 3);
            for (int l = 0; l < 32; ++l) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) p[l] = (int8_t)((q3[l] >> 6) & 3);
            for (int l = 0; l < 32; ++l) p[l] -= (hm[l] & m ? 0 : 4);
            p += 32; m <<= 1;
            q3 += 32;
        }
    }
    uint32_t auxs[4]; memcpy(auxs, w + 96, 12);
    const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    const uint32_t tmp = auxs[2];
    auxs[2] = ((auxs[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    auxs[3] = ((auxs[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    auxs[0] = (auxs[0] & km2) | (((tmp >> 0) & km1) << 4);
    auxs[1] = (auxs[1] & km2) | (((tmp >> 2) & km1) << 4);
    const int8_t* sc = (const int8_t*)auxs;
    const int8_t* q8 = a.qs.data() + (size_t)blk * 256;
    int32_t aux32[8] = {0}; int16_t aux16[8];
    for (int j = 0; j < 16; ++j) {
        for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * aux8[j * 16 + l];
        for (int l = 0; l < 8; ++l) aux32[l] += (sc[j] - 32) * aux16[l];
        q8 += 8;
        for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * aux8[j * 16 + 8 + l];
        for (int l = 0; l < 8; ++l) aux32[l] += (sc[j] - 32) * aux16[l];
        q8 += 8;
    }
    const float d = HalfToFloat(RD16(w + 108)) * a.d[blk];
    float sums[8] = {0}; for (int l = 0; l < 8; ++l) sums[l] += d * (float)aux32[l];
    float s = 0; for (int l = 0; l < 8; ++l) s += sums[l];
    return s;
}

// `u` must be owned by the caller: returning pointers into a local array would
// dangle. ggml-cpu/quants.c unpacks the 12 packed bytes the same way.
static void DecodeKScales(const uint8_t* src, uint32_t u[4],
                          const uint8_t** sc, const uint8_t** mn) {
    static const uint32_t km1 = 0x3f3f3f3fu, km2 = 0x0f0f0f0fu, km3 = 0x03030303u;
    memcpy(u, src, 12);
    u[3] = ((u[2] >> 4) & km2) | (((u[1] >> 6) & km3) << 4);
    const uint32_t uaux = u[1] & km1;
    u[1] = (u[2] & km2) | (((u[0] >> 6) & km3) << 4);
    u[2] = uaux;
    u[0] &= km1;
    *sc = (const uint8_t*)u;
    *mn = (const uint8_t*)&u[2];
}

// Same 6-bit scale/min unpack as ggml get_scale_min_k4 / DequantBlock's
// GetScaleMin. Defined here so the exact-dot code does not depend on the
// later dequant section.
static void K4ScaleMin(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else {
        d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// shared 32-chunk accumulator for Q4_K/Q5_K. Scales/mins are decoded with the
// same helper as the verified DequantBlock, so the dot agrees with ggml's
// dequantized-result path exactly (one scale+min per 32 elements).
static float AccumK(const int8_t* aux8, const Q8KAct& a, uint32_t blk,
                    const uint8_t* scales12, float dw, float dminw) {
    const int8_t* q8 = a.qs.data() + (size_t)blk * 256;
    float s = 0.f;
    float sums[8] = {0};
    for (int j = 0; j < 8; ++j) {
        uint8_t sc = 0, mn = 0;
        K4ScaleMin(j, scales12, sc, mn);
        int32_t aux32[8] = {0}; int16_t aux16[8];
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * aux8[j * 32 + g * 8 + l];
            for (int l = 0; l < 8; ++l) aux32[l] += (int32_t)sc * aux16[l];
            q8 += 8;
        }
        for (int l = 0; l < 8; ++l) sums[l] += dw * (float)aux32[l];
        const int bsum = a.bsums[blk * 16 + 2 * j] + a.bsums[blk * 16 + 2 * j + 1];
        s -= dminw * (float)(bsum * (int)mn);
    }
    for (int l = 0; l < 8; ++l) s += sums[l];
    return s;
}

// ggml_vec_dot_q4_K_q8_K_generic
static float DotQ4K(const uint8_t* w, const Q8KAct& a, uint32_t blk) {
    int8_t aux8[256];
    const uint8_t* q4 = w + 16;
    for (int j = 0; j < 4; ++j) {
        for (int l = 0; l < 32; ++l) aux8[j * 64 + l] = (int8_t)(q4[l] & 0xF);
        for (int l = 0; l < 32; ++l) aux8[j * 64 + 32 + l] = (int8_t)(q4[l] >> 4);
        q4 += 32;
    }
    // ggml uses d = d_w * d_x and dmin = dmin_w * d_x for every block.
    return AccumK(aux8, a, blk, w + 4,
                  HalfToFloat(RD16(w)) * a.d[blk],
                  HalfToFloat(RD16(w + 2)) * a.d[blk]);
}

// ggml_vec_dot_q5_K_q8_K_generic
static float DotQ5K(const uint8_t* w, const Q8KAct& a, uint32_t blk) {
    int8_t aux8[256];
    const uint8_t* q4 = w + 48; const uint8_t* qh = w + 16;
    int8_t* p = aux8; uint8_t m = 1;
    for (int j = 0; j < 4; ++j) {
        for (int l = 0; l < 32; ++l) p[l] = (int8_t)(q4[l] & 0xF);
        for (int l = 0; l < 32; ++l) p[l] += (qh[l] & m ? 16 : 0);
        p += 32; m <<= 1;
        for (int l = 0; l < 32; ++l) p[l] = (int8_t)(q4[l] >> 4);
        for (int l = 0; l < 32; ++l) p[l] += (qh[l] & m ? 16 : 0);
        p += 32; m <<= 1;
        q4 += 32;
    }
    // ggml uses d = d_w * d_x and dmin = dmin_w * d_x for every block.
    return AccumK(aux8, a, blk, w + 4,
                  HalfToFloat(RD16(w)) * a.d[blk],
                  HalfToFloat(RD16(w + 2)) * a.d[blk]);
}

// ggml_vec_dot_q6_K_q8_K_generic
static float DotQ6K(const uint8_t* w, const Q8KAct& a, uint32_t blk) {
    int8_t aux8[256];
    const uint8_t* ql = w; const uint8_t* qh = w + 128;
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; ++l) {
            aux8[j + l + 0]  = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            aux8[j + l + 32] = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            aux8[j + l + 64] = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            aux8[j + l + 96] = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        }
        ql += 64; qh += 32;
    }
    const int8_t* sc = (const int8_t*)(w + 192);
    const int8_t* q8 = a.qs.data() + (size_t)blk * 256;
    int32_t aux32[8] = {0}; int16_t aux16[8];
    int is = 0;
    for (int j = 0; j < 16; ++j) {
        const int32_t scale = sc[is++];
        for (int g = 0; g < 2; ++g) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * aux8[j * 16 + g * 8 + l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8;
        }
    }
    const float d = HalfToFloat(RD16(w + 208)) * a.d[blk];
    float s = 0;
    for (int l = 0; l < 8; ++l) s += d * (float)aux32[l];
    return s;
}

// Exact ggml dot for raw GGUF weight rows. W is [m][rowBytes] in GGUF block
// layout; type is the GGUF tensor type. No dequantized FP32 mirror involved.
void MatVecQuantRaw(uint32_t type, const uint8_t* W, const float* x, float* y,
                    uint32_t inCols, uint32_t outRows, uint32_t rowBytesHint) {
    // F32 GGUF tensors: ggml mul_mat uses an exact F32 dot (no activation
    // quantization). Raw rows are plain floats, stride n*4 unless hinted.
    if (type == 0) {
        const size_t rowBytes = rowBytesHint ? (size_t)rowBytesHint : (size_t)inCols * 4u;
        for (uint32_t r = 0; r < outRows; ++r) {
            const float* row = (const float*)(W + (size_t)r * rowBytes);
            double s = 0.0;
            for (uint32_t c = 0; c < inCols; ++c) s += (double)row[c] * (double)x[c];
            y[r] = (float)s;
        }
        return;
    }
    uint32_t be = 0, bb = 0;
    if (!RawGeom(type, be, bb)) { memset(y, 0, outRows * sizeof(float)); return; }
    const size_t rowBytes = rowBytesHint
        ? (size_t)rowBytesHint : ((size_t)(inCols + be - 1) / be) * bb;
    const uint32_t nb = (inCols + be - 1) / be;
    if (type == 8) {
        Q8KAct a; QuantizeQ8_0Act(x, inCols, a);
        for (uint32_t r = 0; r < outRows; ++r) {
            const uint8_t* w = W + (size_t)r * rowBytes;
            float s = 0;
            for (uint32_t b = 0; b < nb; ++b) {
                int sumi = 0;
                for (int j = 0; j < 32; ++j) sumi += (int8_t)w[b * 34 + 2 + j] * (int)a.qs[b * 32 + j];
                s += (float)sumi * (HalfToFloat(RD16(w + b * 34)) * a.d[b]);
            }
            y[r] = s;
        }
        return;
    }
    Q8KAct a; QuantizeQ8KAct(x, inCols, a);
    for (uint32_t r = 0; r < outRows; ++r) {
        const uint8_t* w = W + (size_t)r * rowBytes;
        float s = 0;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = w + (size_t)b * bb;
            switch (type) {
                case 11: s += DotQ3K(blk, a, b); break;
                case 12: s += DotQ4K(blk, a, b); break;
                case 13: s += DotQ5K(blk, a, b); break;
                case 14: s += DotQ6K(blk, a, b); break;
                default: break;
            }
        }
        y[r] = s;
    }
}

// Exact raw-block API (explicit row stride from the GGUF tensor index).
void MatVecTypedRaw(uint32_t type, const uint8_t* rawRow, const float* x, float* y,
                    uint32_t n, uint32_t m, uint32_t rowBytes) {
    MatVecQuantRaw(type, rawRow, x, y, n, m, rowBytes);
}

// Weight-type aware entry point (GGUF/ggml type IDs). F32 keeps the exact
// double dot; Q8_0 uses 32-element blocks; Q3_K/Q4_K/Q5_K/Q6_K use Q8_K.
// NOTE: IComputeBackend/IWeightProvider do not currently carry the GGUF type
// to this layer; wire this overload in qwen35_forward.cpp + engine_bridge.cpp
// when file ownership permits. The default MatVec below uses the K-quant path.
void MatVecTyped(uint32_t weightType, const float* W, const float* x, float* y,
                 uint32_t inCols, uint32_t outRows) {
    if (weightType == 0) {  // F32: no activation quantization in ggml
        for (uint32_t r = 0; r < outRows; ++r) {
            const float* row = W + (size_t)r * inCols;
            double s = 0.0;
            for (uint32_t c = 0; c < inCols; ++c) s += (double)row[c] * (double)x[c];
            y[r] = (float)s;
        }
        return;
    }
    if (weightType == 8) { MatVecQ8_0(W, x, y, inCols, outRows); return; }
    MatVecQ8K(W, x, y, inCols, outRows);   // Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14)
}

void MatVec(const float* W, const float* x, float* y, uint32_t inCols, uint32_t outRows) {
    MatVecQ8K(W, x, y, inCols, outRows);
}

void SiluMul(const float* gate, const float* up, float* out, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) out[i] = Silu(gate[i]) * up[i];
}

// ------------------------------------------------- portable block dequant
static void GetScaleMin(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

uint32_t DequantBlock(uint32_t type, const uint8_t* p, float* out) {
    switch (type) {
    case 0: memcpy(out, p, 4); return 4;                        // F32: one float per block
    case 8: {                                                  // Q8_0 (llama.cpp b10964)
        // One Q8_0 block is 34 B and holds exactly 32 values. Reading 256
        // int8 values from it overran the block/tensor on the last block.
        float d = HalfToFloat(RD16(p));
        const int8_t* q = (const int8_t*)(p + 2);
        for (int i = 0; i < 32; ++i) out[i] = (float)q[i] * d;
        return 34;
    }
    case 11: {                                                 // Q3_K (llama.cpp b10964)
        const uint8_t* hm = p; const uint8_t* q = p + 32;
        uint32_t aux[4] = { 0, 0, 0, 0 }; memcpy(aux, p + 96, 12);
        const int8_t* sc = (const int8_t*)aux;
        float d_all = HalfToFloat(RD16(p + 108));
        const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
        aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
        aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
        aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
        int is = 0; uint8_t m = 1;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (float)(sc[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int v = (int)((q[l + 0] >> shift) & 3);
                    out[n + j * 32 + l] = dl * ((float)v - ((hm[l + 0] & m) ? 0.f : 4.f));
                }
                dl = d_all * (float)(sc[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int v = (int)((q[l + 16] >> shift) & 3);
                    out[n + j * 32 + 16 + l] = dl * ((float)v - ((hm[l + 16] & m) ? 0.f : 4.f));
                }
                shift += 2; m <<= 1;
            }
            q += 32;
        }
        return 110;
    }
    case 12: case 13: {                                        // Q4_K / Q5_K (b10964)
        float d = HalfToFloat(RD16(p)), mn = HalfToFloat(RD16(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qh = type == 13 ? (p + 16) : nullptr;
        const uint8_t* qs = type == 13 ? (p + 48) : (p + 16);
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            GetScaleMin(is + 0, scales, sc, m); float d1 = d * (float)sc, m1 = mn * (float)m;
            GetScaleMin(is + 1, scales, sc, m); float d2 = d * (float)sc, m2 = mn * (float)m;
            for (int l = 0; l < 32; ++l) {
                float q0 = (float)(qs[l] & 0xF), q1 = (float)(qs[l] >> 4);
                if (qh) { q0 += (qh[l] & u1) ? 16.f : 0.f; q1 += (qh[l] & u2) ? 16.f : 0.f; }
                out[j + l] = d1 * q0 - m1; out[j + 32 + l] = d2 * q1 - m2;
            }
            qs += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
        return type == 12 ? 144 : 176;
    }
    case 14: {                                                 // Q6_K (b10964)
        const uint8_t* ql = p, * qh = p + 128;
        const int8_t* sc = (const int8_t*)(p + 192);
        float d = HalfToFloat(RD16(p + 208));
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[n + l + 0] = d * (float)sc[is + 0] * (float)q1;
                out[n + l + 32] = d * (float)sc[is + 2] * (float)q2;
                out[n + l + 64] = d * (float)sc[is + 4] * (float)q3;
                out[n + l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
        return 210;
    }
    default: return 0;
    }
}

void QuantizeQ6K(const float* x, uint8_t* block) {
    // Exact inverse of DequantBlock(12). Element e within a 128-half maps to
    // (l = e % 32, component = e / 32); component c uses ql[l+32*(c&1)] with
    // the low (c<2) or high (c>=2) nibble, and qh[l] bits (c*2).
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) amax = std::max(amax, fabsf(x[i]));
    float d = amax / 32.0f;
    float id = d > 0 ? 1.0f / d : 0.0f;
    uint8_t* ql = block;
    uint8_t* qh = block + 128;
    int8_t* sc = (int8_t*)(block + 192);
    memset(block, 0, 210);
    for (int n = 0; n < 256; n += 128) {
        uint8_t* qlh = ql + (n / 128) * 64;
        uint8_t* qhh = qh + (n / 128) * 32;
        int8_t*  sch = sc + (n / 128) * 8;
        for (int i = 0; i < 8; ++i) {
            float smax = 0.0f;
            for (int j = 0; j < 16; ++j) smax = std::max(smax, fabsf(x[n + i * 16 + j]));
            int qs = (int)lroundf(smax * id / 8.0f);
            qs = std::max(1, std::min(127, qs));
            sch[i] = (int8_t)qs;
            float ds = d * (float)qs;
            float ids = ds > 0 ? 1.0f / ds : 0.0f;
            for (int j = 0; j < 16; ++j) {
                int e = i * 16 + j;
                int v = (int)lroundf(x[n + e] * ids) + 32;
                v = std::max(0, std::min(63, v));
                int l = e % 32, c = e / 32;
                uint8_t lo = (uint8_t)(v & 15), hi = (uint8_t)((v >> 4) & 3);
                uint8_t& byte = qlh[l + (c & 1) * 32];
                if (c < 2) byte = (uint8_t)((byte & 0xF0) | lo);
                else       byte = (uint8_t)((byte & 0x0F) | (lo << 4));
                qhh[l] = (uint8_t)(qhh[l] | (hi << (c * 2)));
            }
        }
    }
    uint16_t dh = FloatToHalf(d > 0 ? d : 1.0f / 32.0f);
    block[208] = (uint8_t)(dh & 0xff);
    block[209] = (uint8_t)(dh >> 8);
}

} } // namespace xllm::math
