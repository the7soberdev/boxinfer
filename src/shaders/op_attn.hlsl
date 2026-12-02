// GPU-authoritative forward -- gated-attention ops.
// MIRRORED-S1: K/V cache blocks are Q8_0 = 34 B / exactly 32 values (defect
// #13). attn_kv_main writes 32 int8 + one FP16 scale per block; attn_main
// indexes byte 2+(d%32) of block (d/32) for the q and bytes 0..1 of that SAME
// block for the FP16 scale, so neither read spans a 34-byte block boundary.
// IMROPE Q/K rotation is applied upstream in op_norm.hlsl
// (defect #12); GDN/Q-gate/ssm_a are S1-verified (defect #4).
// Shared root signature: b0 Params, t0 W, t1 Helpers, u0 Act, u1 State, u2 KV.

ByteAddressBuffer W : register(t0);
StructuredBuffer<float> Helpers : register(t1);
RWStructuredBuffer<float> Act : register(u0);
RWStructuredBuffer<float> State : register(u1);
RWStructuredBuffer<uint> KV : register(u2);

cbuffer Params : register(b0)
{
    uint4 P;
    uint4 Q;
    uint4 R;
    uint4 S;
}

uint KvByte(uint base, uint off) { return (KV[(base + off) >> 2u] >> (((base + off) & 3u) * 8u)) & 0xffu; }
int SByte(uint v) { return v > 127u ? (int)v - 256 : (int)v; }
float Silu(float x) { return x / (1.0f + exp(-x)); }

// ----------------------------------------------------------- attn_deinterleave_main
// P.x=nQHeads, P.y=headDim; R.x=qkvOff, R.y=qhOff, R.z=gateOff.
// Dispatch covers all nQHeads*2*headDim elements (not half). Interleaved
// [head][2*hd]: half 0 -> Q, half 1 -> gate (llama.cpp stride 2*hd).
[numthreads(64,1,1)]
void attn_deinterleave_main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= P.x * 2u * P.y) return;
    uint h = i / (2u * P.y);
    uint half = (i / P.y) & 1u;
    uint d = i % P.y;
    float v = Act[R.x + i];
    if (half == 0u) Act[R.y + h * P.y + d] = v;
    else Act[R.z + h * P.y + d] = v;
}

// ------------------------------------------------------------------ attn_kv_main
// P.x=nKVHeads, P.y=headDim(256), P.z=pos; R.x=khOff, R.y=vhOff;
// R.z=kvLayerByteBase, R.w=cacheSeq(maxSeq); Q.x=kvTokenBytes(272).
// H3 race-free packing: ONE writer per aligned 4-byte KV word. 34-B Q8_0
// blocks straddle word boundaries, so per-block byte RMWs would race; instead
// each thread packs the four bytes of one word and stores it once.
// ggml b29c606 quantize_row_q8_0_ref: d=amax/127, dh=fp32->fp16(d) (IEEE
// RNE incl. subnormals), id = d ? 1/d : 0, q = round(x*id) clamped [-127,127].
// f32tof16/f16tof32 are IEEE RNE and match ggml's bit tricks; no manual
// half math here (no 2x-subnormal / truncation bug).
uint Q8ByteAt(uint srcOff, uint h, uint hd, uint blk, uint j) {
    uint ai = h * hd + blk * 32u;
    float amax = 0.0f;
    for (uint t = 0u; t < 32u; ++t) amax = max(amax, abs(Act[srcOff + ai + t]));
    float d = amax / 127.0f;
    float id = (d != 0.0f) ? (1.0f / d) : 0.0f;  // d==0 stays zero
    if (j == 0u) return f32tof16(d) & 0xffu;
    if (j == 1u) return (f32tof16(d) >> 8u) & 0xffu;
    int q = (int)round(Act[srcOff + ai + (j - 2u)] * id);
    q = clamp(q, -127, 127);
    return (uint)q & 0xffu;
}
[numthreads(64,1,1)]
void attn_kv_main(uint3 tid : SV_DispatchThreadID)
{
    uint wordsPerHead = Q.x >> 2u;              // 272 B / 4 = 68 words
    if (wordsPerHead == 0u || P.y == 0u) return;
    uint total = P.x * wordsPerHead;
    uint idx = tid.x;
    if (idx >= total) return;
    uint h = idx / wordsPerHead, w = idx % wordsPerHead;
    uint baseK = R.z + (h * R.w * 2u + P.z) * Q.x;
    uint baseV = baseK + R.w * Q.x;             // V region after maxSeq K tokens
    uint kw = 0u, vw = 0u;
    for (uint b = 0u; b < 4u; ++b) {
        uint o = w * 4u + b;                    // byte offset inside this token
        uint blk = o / 34u, j = o % 34u;        // 34-B Q8_0 block + byte-in-block
        kw |= Q8ByteAt(R.x, h, P.y, blk, j) << (b * 8u);
        vw |= Q8ByteAt(R.y, h, P.y, blk, j) << (b * 8u);
    }
    KV[(baseK >> 2u) + w] = kw;                 // exactly one writer per word
    KV[(baseV >> 2u) + w] = vw;
}

// --------------------------------------------------------------------- attn_main
// P.x=nQHeads, P.y=nKVHeads, P.z=headDim, P.w=seqLen;
// R.x=qhOff, R.y=attnOutOff, R.z=kvLayerByteBase, R.w=cacheSeq;
// Q.x=kvTokenBytes, Q.y=scale bits.
// Correct full attention: scores are computed once per token into a
// groupshared table; then EVERY output dim reduces over ALL tokens with
// WaveActiveSum. The prior version used lane as both token index and output
// dim index, so each token contributed to only 4 of 256 output dims.
#define ATTN_MAX_SEQ 6144
groupshared float gScore[ATTN_MAX_SEQ];
groupshared float gMaxScalar, gDenomScalar;

float ScoreForToken(uint h, uint t, uint qBase, uint tokBase, uint hd, float scale)
{
    uint kb = tokBase + t * Q.x;
    float dot = 0.0f;
    uint blocks = hd >> 5u;
    for (uint blk = 0u; blk < blocks; ++blk) {
        uint sb = blk * 34u;
        float dv = f16tof32(KvByte(kb, sb) | (KvByte(kb, sb + 1u) << 8u));
        float bdot = 0.0f;
        uint qoff = qBase + h * hd + blk * 32u;
        for (uint d = 0u; d < 32u; ++d) {
            int qv = SByte(KvByte(kb, sb + 2u + d));
            bdot += Act[qoff + d] * (float)qv;
        }
        dot += bdot * dv;
    }
    return dot * scale;
}

float VForToken(uint h, uint t, uint tokBase, uint d)
{
    uint vb = tokBase + R.w * Q.x + t * Q.x;
    uint sb = (d / 32u) * 34u;
    int qv = SByte(KvByte(vb, sb + 2u + (d % 32u)));
    float dv = f16tof32(KvByte(vb, sb) | (KvByte(vb, sb + 1u) << 8u));
    return (float)qv * dv;
}

[numthreads(64,1,1)]
void attn_main(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID)
{
    uint h = gid.x;
    uint lane = tid.x % 64u;
    uint hd = P.z, seqLen = min(P.w, (uint)ATTN_MAX_SEQ);
    if (P.x == 0u || P.y == 0u || hd == 0u || P.x % P.y != 0u || seqLen == 0u) return;
    uint kh = h / (P.x / P.y);
    float scale = asfloat(Q.y);
    uint qBase = R.x;
    uint tokBase = R.z + kh * (R.w * 2u) * Q.x;

    // Wave-size-independent attention: every score is published to groupshared
    // memory; one lane computes max/denominator, then each lane owns a subset
    // of output dimensions and reduces directly over all tokens. No
    // WaveActive* is used, so wave32 and wave64 produce identical results.
    for (uint chunk = 0u; chunk < seqLen; chunk += 64u) {
        uint t = chunk + lane;
        if (t < seqLen) gScore[t] = ScoreForToken(h, t, qBase, tokBase, hd, scale);
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u) {
        float m = -1e30f;
        for (uint t = 0u; t < seqLen; ++t) m = max(m, gScore[t]);
        gMaxScalar = m;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float denom = 0.0f;
        for (uint t = 0u; t < seqLen; ++t) denom += exp(gScore[t] - gMaxScalar);
        gDenomScalar = denom;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint passes = (hd + 63u) / 64u;
    for (uint pass = 0u; pass < passes; ++pass) {
        const uint d = lane + pass * 64u;
        if (d >= hd) continue;
        float sum = 0.0f;
        for (uint t = 0u; t < seqLen; ++t)
            sum += exp(gScore[t] - gMaxScalar) * VForToken(h, t, tokBase, d);
        Act[R.y + h * hd + d] = sum / max(gDenomScalar, 1e-12f);
    }
}

// ------------------------------------------------------------------- attn_out_main
// P.x=n_embd; R.x=attnOutOff, R.y=gateOff. sigmoid(gate) * attention.
[numthreads(64,1,1)]
void attn_out_main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= P.x) return;
    Act[R.x + i] *= 1.0f / (1.0f + exp(-Act[R.y + i]));
}
