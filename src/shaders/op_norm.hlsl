// GPU-authoritative forward -- normalisation / embedding ops.
// MIRRORED-S1: rope_main now follows S1 defect #12 (02-Parity-Diff-Log):
// Qwen3.5 is LLAMA_ROPE_TYPE_IMROPE, so ggml rotate_pairs(n_dims, n_dims/2)
// rotates split-half pairs (i, i+nRot/2), NOT consecutive (i, i+1). YaRN low
// /high corr dims 14/22 are unchanged; net mscale now follows S1's YaRN
// (1+0.1*log(1/freqScale) when extFactor != 0). rms_main/l2_main/
// embed_main match S1-verified math_ops.cpp. Default-OFF flag only.
// Root signature (shared by all graph ops):
//   b0 Params (P,Q,R,S), t0 ByteAddressBuffer W, t1 StructuredBuffer<float> Helpers,
//   u0 Act, u1 State, u2 KV. SM 6.4 / Wave64, no native FP16.
// Entry points are compiled to separate CSOs by .github/workflows/build.yml.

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
    uint4 S;}

// Hardware WaveActive* assumes a 64-lane wave, which is not guaranteed for
// cs_6_4 on every RDNA part. Use an explicit groupshared tree reduction so
// correctness is wave-size independent.
groupshared float gReduce[4];
float GroupSum(float v, uint lane) {
    float w = WaveActiveSum(v);
    uint wsz = WaveGetLaneCount();
    if (wsz >= 64u) return w;
    if (WaveIsFirstLane()) gReduce[lane / wsz] = w;
    GroupMemoryBarrierWithGroupSync();
    float tot = gReduce[0] + gReduce[1];
    if (wsz < 32u) tot += gReduce[2] + gReduce[3];
    return tot;
}

// Aligned 16-bit / 8-bit reads from a ByteAddressBuffer (byte address free).
uint HalfAt(uint base, uint off) {
    uint a = base + off;
    uint w = W.Load(a & ~3u);
    return (w >> ((a & 3u) * 8u)) & 0xffffu;
}
uint ByteAt(uint base, uint off) {
    uint a = base + off;
    uint w = W.Load(a & ~3u);
    return (w >> ((a & 3u) * 8u)) & 0xffu;
}
int SByte(uint v) { return v > 127u ? (int)v - 256 : (int)v; }

// ---------------------------------------------------------------- embed_main
// P.x=n_embd, P.y=256, P.z=110 (Q3_K block bytes), P.w=token.
// R.x=blocksPer EMBEDDING ROW (n_embd/256 = 16), R.y=Act dst offset.
// Row byte stride is (n_embd/256)*110 = 1760 B; vocab/256 would index ~60x
// past the token_embd.weight tensor and remove the device.
// Exact port of math::DequantBlock(Q3_K) for one element per thread.
[numthreads(64,1,1)]
void embed_main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= P.x) return;
    // Q3_K block = 256 elems split into two 128-element halves. hi is the
    // WITHIN-BLOCK half (0 for elems 0..127, 1 for 128..255) of block i/256.
    // The unmasked i/128 grows past 1 for every block >=1 and reads the wrong
    // q/hmask/scale byte offsets (silent misdecode of the whole token row).
    uint hi = (i / 128u) & 1u;          // 0..1 half within the 256-element block
    uint j  = (i % 128u) / 32u;         // 0..3 scale group
    uint l  = i % 32u;
    uint shift = j * 2u;
    // ggml advances `m` across BOTH 128-element halves: for n=128 the bit
    // is 1<<(4+j), so hmask bit index is hi*4+j (not just j).
    uint mBit = hi * 4u + j;
    uint scaleIdx = hi * 8u + j * 2u + (l >= 16u ? 1u : 0u);

    uint block = i / P.y;
    // Token row: P.w = token id, R.x = blocksPerRow (vocab/256).
    uint b = (P.w * R.x + block) * P.z;

    // Q3_K scales are 16 signed 6-bit values packed into 12 bytes (96..107),
    // NOT one raw byte per scale. Decode exactly like q3k_full.hlsl::q3_scales.
    uint a0 = ByteAt(b, 96u) | (ByteAt(b, 97u) << 8u) |
              (ByteAt(b, 98u) << 16u) | (ByteAt(b, 99u) << 24u);
    uint a1 = ByteAt(b, 100u) | (ByteAt(b, 101u) << 8u) |
              (ByteAt(b, 102u) << 16u) | (ByteAt(b, 103u) << 24u);
    uint a2 = ByteAt(b, 104u) | (ByteAt(b, 105u) << 8u) |
              (ByteAt(b, 106u) << 16u) | (ByteAt(b, 107u) << 24u);
    const uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    uint sw0 = (a0 & km2) | ((a2 & km1) << 4u);
    uint sw1 = (a1 & km2) | (((a2 >> 2u) & km1) << 4u);
    uint sw2 = ((a0 >> 4u) & km2) | (((a2 >> 4u) & km1) << 4u);
    uint sw3 = ((a1 >> 4u) & km2) | (((a2 >> 6u) & km1) << 4u);
    // swN[i] holds scale indices 4N..4N+3 in bytes 0..3: select word with
    // scaleIdx/4 and byte with scaleIdx%4 (same as q3k_full::q3_scale).
    uint scaleWord = (scaleIdx >> 2u) == 0u ? sw0 :
                     ((scaleIdx >> 2u) == 1u ? sw1 :
                      ((scaleIdx >> 2u) == 2u ? sw2 : sw3));
    uint sb = (scaleWord >> ((scaleIdx & 3u) * 8u)) & 0xffu;
    int sc = (int)(sb ^ 0x80u) - 128 - 32;   // sign-extend byte, then -32

    // IEEE half decode (ggml-equivalent, incl. subnormal 2^-24); HalfAt only
    // extracts the 16 scale bits, it does not convert them.
    float d = f16tof32(HalfAt(b, 108u));
    uint q = ByteAt(b, 32u + hi * 32u + l);
    uint hm = ByteAt(b, l);
    float v = (float)((q >> shift) & 3u) - (((hm >> mBit) & 1u) ? 0.0f : 4.0f);
    Act[R.y + i] = d * (float)sc * v;
}

// ------------------------------------------------------------------ rms_main
// P.x=n, R.x=rows, R.y=srcOff, R.z=dstOff, R.w=helperWeightOff;
// Q.x=epsilon bits; S.x=srcRowStride, S.y=dstRowStride.
// One 64-lane wave per row; each lane owns n/64 strided elements.
[numthreads(64,1,1)]
void rms_main(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID)
{
    uint n = P.x;
    if (n == 0u) return;              // no divide-by-zero / empty loop
    uint row = gid.x;
    if (row >= R.x) return;                // one group per logical row
    uint lane = tid.x % 64u;
    float ss = 0.0f;
    for (uint i = lane; i < n; i += 64u) {
        float x = Act[R.y + row * S.x + i];
        ss += x * x;
    }
    float inv = rsqrt(GroupSum(ss, lane) / (float)n + asfloat(Q.x));
    for (uint i = lane; i < n; i += 64u) {
        float w = Helpers[R.w + i];
        Act[R.z + row * S.y + i] = Act[R.y + row * S.x + i] * inv * w;
    }
}

// -------------------------------------------------------------------- l2_main
// P.x=headDim, P.y=nHeads; R.x=actOff; Q.x=epsilon bits. Per-head L2 norm.
[numthreads(64,1,1)]
void l2_main(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID)
{
    uint h = gid.x;
    if (h >= P.y) return;                  // one group per head
    uint lane = tid.x % 64u;
    uint hd = P.x;
    float ss = 0.0f;
    for (uint i = lane; i < hd; i += 64u) {
        float x = Act[R.x + h * hd + i];
        ss += x * x;
    }
    // Parity ground truth is math::L2NormHeads (math_ops.cpp:22):
    // inv = 1/sqrtf(ss + eps), with NO division by headDim. The old /hd made
    // GPU L2 norms sqrt(hd) times too large versus the CPU forward path.
    float inv = rsqrt(GroupSum(ss, lane) + asfloat(Q.x));
    for (uint i = lane; i < hd; i += 64u)
        Act[R.x + h * hd + i] *= inv;
}

// ------------------------------------------------------------------- rope_main
// P.x=nHeads, P.y=headDim, P.z=nRot, P.w=pos; R.x=actOff;
// Q.x=base bits, Q.y=scale bits, Q.z=origCtx bits;
// S.x=betaFast bits, S.y=betaSlow bits. Exact YaRN + IMROPE port of
// math::RopePartialNeox (S1 defect #12).
[numthreads(64,1,1)]
void rope_main(uint3 tid : SV_DispatchThreadID)
{
    uint half = P.z >> 1u;                 // rotate_pairs(n_dims, n_dims/2)
    if (half == 0u) return;                // guard idx % half
    uint total = P.x * half;
    uint idx = tid.x;
    if (idx >= total) return;
    uint h = idx / half;
    uint i = idx % half;                   // partner is i+half (split-half)
    float base = asfloat(Q.x), scale = asfloat(Q.y), origCtx = asfloat(Q.z);
    float betaFast = asfloat(S.x), betaSlow = asfloat(S.y);

    float freqScale = scale > 0.0f ? 1.0f / scale : 1.0f;
    float extFactor = scale > 1.0f ? 1.0f : 0.0f;
    float logBase = log(base);
    float low = floor((float)P.z * log(origCtx / (betaFast * 6.2831853f)) / (2.0f * logBase));
    float high = ceil((float)P.z * log(origCtx / (betaSlow * 6.2831853f)) / (2.0f * logBase));
    low = max(low, 0.0f);
    high = min(high, (float)P.z - 1.0f);

    float theta = (float)P.w * pow(base, -2.0f * (float)i / (float)P.z);
    float thetaInterp = freqScale * theta;
    float yr = ((float)i - low) / max(0.001f, high - low);
    float ramp = 1.0f - min(1.0f, max(0.0f, yr));
    float mix = ramp * extFactor;
    float ang = thetaInterp * (1.0f - mix) + theta * mix;
    // MIRRORED-S1: YaRN net magnitude scale is 1+0.1*log(1/freqScale) when
    // extFactor != 0 (e.g. ~1.138606 for scale=0.25), otherwise 1.
    float mscale = (extFactor != 0.0f)
        ? (1.0f + 0.1f * log(1.0f / freqScale)) : 1.0f;
    float c = cos(ang) * mscale, s = sin(ang) * mscale;
    // IMROPE: rotate (i, i+half); dimensions >= nRot are left untouched.
    uint o = R.x + h * P.y + i;
    uint partner = o + half;
    float a = Act[o], bb = Act[partner];
    Act[o] = a * c - bb * s;
    Act[partner] = a * s + bb * c;
}
