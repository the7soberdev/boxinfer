// Pure FP32 reference math for Qwen3.5 GDN + attention. No external deps.
// Every function takes explicit strides/sizes so the same code can validate a
// D3D12 shader's numeric contract on the CPU (see tests/model/test_math.cpp).
#pragma once
#include <cstdint>
#include <cstddef>
#include <cmath>

namespace xllm { namespace math {

inline float Silu(float x) { return x / (1.0f + expf(-x)); }
inline float Sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
inline float Softplus(float x) { return x > 20.f ? x : logf(1.0f + expf(x)); }

// RMSNorm. `w` already contains the (1 + weight) offset baked into the GGUF.
void RmsNorm(const float* x, const float* w, float* y, uint32_t n, float eps);

// Per-head L2 normalization, used on GDN q/k after the depthwise conv.
void L2NormHeads(const float* x, float* y, uint32_t nHeads, uint32_t headDim, float eps);

// Deinterleave a fused Q/gate projection [nHeads][2*headDim] into two
// [nHeads][headDim] buffers. llama.cpp qwen35::build_layer_attn views the
// attn_q output with stride 2*headDim: Q at offset 0, gate at offset headDim,
// i.e. INTERLEAVED PER HEAD. Splitting the output into two contiguous halves
// is wrong and produces degenerate tokens.
void DeinterleaveQG(const float* src, float* q, float* gate, uint32_t nHeads, uint32_t headDim);

// Partial NeoX RoPE on the first `nRot` dims of every `headDim`-sized head.
// `pos` is the absolute token position; `base`, `scale` control frequencies.
void RopePartialNeox(const float* x, float* y, uint32_t nHeads, uint32_t headDim,
                     uint32_t nRot, uint32_t pos, float base, float scale,
                     float origCtx = 262144.0f, float betaFast = 32.0f, float betaSlow = 1.0f);

// Q8_0 block dequantization: 32 int8 values + FP16 scale (34 bytes/block).
void DequantQ8_0(const uint8_t* blocks, float* out, uint32_t n);
void QuantizeQ8_0(const float* x, uint8_t* blocks, uint32_t n);

// One gated-delta-net recurrence step for all V heads.
// q,k: [nKHeads=16][128] (k already L2-normalized), v,z: [nVHeads=32][128],
// gate: [nVHeads] already equal to softplus(alpha+dt)*ssm_a (decay is exp(gate)),
// beta: [nVHeads] sigmoid(beta_proj), S: [nVHeads][128][128] in/out.
// normW: [128] ssm_norm; output is rms_norm((S@q)/sqrt(128)) * silu(z).
void GdnStep(const float* q, const float* k, const float* v, const float* z,
             const float* gate, const float* beta, const float* normW, float* S,
             float* out, uint32_t nKHeads, uint32_t nVHeads, uint32_t headDim,
             float eps);

// Softmax over `n` floats (in-place).
void Softmax(float* x, uint32_t n);

// GQA attention step with a Q8_0 KV cache.
// q: [nQHeads=16][headDim=256], K/V cache: [nKVHeads=4][seq][headDim] Q8_0,
// kScale/vScale carry cached dequant scales; out: [nQHeads][headDim].
void AttentionStep(const float* q, const uint8_t* kCache, const uint8_t* vCache,
                   uint32_t nQHeads, uint32_t nKVHeads, uint32_t headDim,
                   uint32_t seqLen, uint32_t cacheSeq, float scale, float* out);

// SiLU gated FFN: down(silu(gate(x)) * up(x)) using pre-dequantized matrices.
// W: [outRows][inCols] row-major.
void MatVec(const float* W, const float* x, float* y, uint32_t inCols, uint32_t outRows);
// GGUF-type-aware matvec: 0=F32 direct dot, 8=Q8_0 (32-block activation),
// 11/12/13/14=K-quants (Q8_K 256-block activation, ggml b29c606).
void MatVecTyped(uint32_t weightType, const float* W, const float* x, float* y,
                 uint32_t inCols, uint32_t outRows);
// Exact ggml b29c606 vec_dot_qX_K_q8_K on raw GGUF weight rows (no FP32 mirror).
// type: 0=F32 (exact double dot), 8=Q8_0, 11=Q3_K, 12=Q4_K, 13=Q5_K,
// 14=Q6_K; W is [outRows][rowBytes].
void MatVecQuantRaw(uint32_t type, const uint8_t* W, const float* x, float* y,
                    uint32_t inCols, uint32_t outRows, uint32_t rowBytesHint = 0);
// Exact raw-block API: rowBytes comes from the GGUF tensor index (0 = derive).
void MatVecTypedRaw(uint32_t type, const uint8_t* rawRow, const float* x, float* y,
                    uint32_t n, uint32_t m, uint32_t rowBytes);
void SiluMul(const float* gate, const float* up, float* out, uint32_t n);

// Portable 256-element block dequantization (port of src/quant.cpp, no windows.h).
// `type` is the GGUF tensor type integer. Returns bytes consumed (0 if unknown).
uint32_t DequantBlock(uint32_t type, const uint8_t* p, float* out256);

// Quantize 256 floats into one canonical Q6_K block (210 bytes) for the
// lmhead_avx2 integer-dot path.
void QuantizeQ6K(const float* x, uint8_t* block);

} } // namespace xllm::math
