// GPU-authoritative forward -- MoE softmax+top8 router and fused expert+shared accumulate.
// Shared root signature: b0 Params, t0 W, t1 Helpers, u0 Act, u1 State, u2 KV.
// Note: Helpers/KV are unused here; W/State are unused; Act holds all inputs/outputs.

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

// ------------------------------------------------------------ moe_router_main
// P.x = nExpert (e.g. 256), P.y = nUsed (e.g. 8)
// Q.x = asuint(weightScale) (0.0 -> 1.0), Q.y = normWeights (0/1)
// R.x = logitsActOff, R.y = outIdsActOff (asfloat(id)), R.z = outWeightsActOff
// Single group of 64 threads; stores probs in groupshared for exact softmax+topK.
groupshared float gProb[512];
groupshared float gBestVal[64];
groupshared uint  gBestIdx[64];
groupshared float gWaveRed[4];

float GroupMaxOrSum(float v, uint lane, bool isMax)
{
    float w = isMax ? WaveActiveMax(v) : WaveActiveSum(v);
    uint wsz = WaveGetLaneCount();
    if (wsz >= 64u) return w;
    if (WaveIsFirstLane()) gWaveRed[lane / wsz] = w;
    GroupMemoryBarrierWithGroupSync();
    float acc = gWaveRed[0];
    if (isMax) {
        acc = max(acc, gWaveRed[1]);
        if (wsz < 32u) acc = max(acc, max(gWaveRed[2], gWaveRed[3]));
    } else {
        acc += gWaveRed[1];
        if (wsz < 32u) acc += gWaveRed[2] + gWaveRed[3];
    }
    return acc;
}

[numthreads(64,1,1)]
void moe_router_main(uint3 tid : SV_DispatchThreadID)
{
    uint lane = tid.x & 63u;
    uint nExp = min(P.x, 512u);
    uint nUsed = min(P.y, 16u);
    if (nExp == 0u || nUsed == 0u) return;

    float lmax = -1e30f;
    for (uint i = lane; i < nExp; i += 64u) {
        float v = Act[R.x + i];
        gProb[i] = v;
        lmax = max(lmax, v);
    }
    float mx = GroupMaxOrSum(lmax, lane, true);
    GroupMemoryBarrierWithGroupSync();

    float lsum = 0.0f;
    for (uint i = lane; i < nExp; i += 64u) {
        float e = exp(gProb[i] - mx);
        gProb[i] = e;
        lsum += e;
    }
    float inv = 1.0f / max(GroupMaxOrSum(lsum, lane, false), 1e-30f);
    for (uint i = lane; i < nExp; i += 64u) {
        gProb[i] *= inv;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < nUsed; ++k) {
            float bv = -1.0f;
            uint bi = 0u;
            for (uint i = 0u; i < nExp; ++i) {
                float p = gProb[i];
                if (p > bv) {
                    bv = p;
                    bi = i;
                }
            }
            gProb[bi] = -2.0f;
            Act[R.y + k] = asfloat(bi);
            Act[R.z + k] = bv;
            wsum += bv;
        }
        float scale = asfloat(Q.x);
        float normInv = (Q.y != 0u) ? (1.0f / max(wsum, 6.103515625e-5f)) : 1.0f;
        float mult = (scale != 0.0f && scale != 1.0f) ? (normInv * scale) : normInv;
        if (mult != 1.0f) {
            for (uint k = 0u; k < nUsed; ++k) {
                Act[R.z + k] *= mult;
            }
        }
    }
}

// ------------------------------------------------------ moe_router_cached_main
// VRAM-resident-only top-K router for zero-NVMe cached_self draft tokens.
// P.x = nExpert (e.g. 256), P.y = nUsed (e.g. 8), P.z = hCacheOff + layer * nExpert
// Q.x = asuint(weightScale), Q.y = normWeights (0/1)
// R.x = logitsActOff, R.y = outIdsActOff, R.z = outWeightsActOff, R.w = outSlotOffActOff
// Helpers[P.z + i] holds asfloat(poolByteOffset) (0xffffffffu = uncached).
[numthreads(64,1,1)]
void moe_router_cached_main(uint3 tid : SV_DispatchThreadID)
{
    uint lane = tid.x & 63u;
    uint nExp = min(P.x, 512u);
    uint nUsed = min(P.y, 16u);
    if (nExp == 0u || nUsed == 0u) return;

    float lmax = -1e30f;
    for (uint i = lane; i < nExp; i += 64u) {
        float v = Act[R.x + i];
        gProb[i] = v;
        lmax = max(lmax, v);
    }
    float mx = GroupMaxOrSum(lmax, lane, true);
    GroupMemoryBarrierWithGroupSync();

    float lsum = 0.0f;
    for (uint i = lane; i < nExp; i += 64u) {
        float e = exp(gProb[i] - mx);
        gProb[i] = e;
        lsum += e;
    }
    float inv = 1.0f / max(GroupMaxOrSum(lsum, lane, false), 1e-30f);
    for (uint i = lane; i < nExp; i += 64u) {
        gProb[i] *= inv;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u) {
        uint picked = 0u;
        float wsum = 0.0f;
        // 1. Keep cached members of true top-nUsed (highest fidelity, zero noise).
        for (uint k = 0u; k < nUsed; ++k) {
            float bv = -1.0f;
            uint bi = 0u;
            for (uint i = 0u; i < nExp; ++i) {
                float p = gProb[i];
                if (p > bv) { bv = p; bi = i; }
            }
            gProb[bi] = -2.0f;
            uint soff = asuint(Helpers[P.z + bi]);
            if (soff != 0xffffffffu) {
                Act[R.y + picked] = asfloat(bi);
                Act[R.z + picked] = bv;
                Act[R.w + picked] = asfloat(soff);
                wsum += bv;
                ++picked;
            }
        }
        // 2. Fallback only if zero true top-K experts are cached: pick top-2 cached.
        if (picked == 0u) {
            uint fallbackWant = min(nUsed, 2u);
            for (uint f = 0u; f < fallbackWant; ++f) {
                float bv = -1.0f;
                uint bi = 0u;
                uint bsoff = 0xffffffffu;
                for (uint i = 0u; i < nExp; ++i) {
                    float p = gProb[i];
                    if (p <= -1.5f) continue;
                    uint soff = asuint(Helpers[P.z + i]);
                    if (soff != 0xffffffffu && p > bv) {
                        bv = p; bi = i; bsoff = soff;
                    }
                }
                if (bsoff == 0xffffffffu) break;
                gProb[bi] = -2.0f;
                Act[R.y + picked] = asfloat(bi);
                Act[R.z + picked] = bv;
                Act[R.w + picked] = asfloat(bsoff);
                wsum += bv;
                ++picked;
            }
        }
        // 3. Zero remaining slots cleanly so q{3,4,5,6}k_q8k short-circuit and accum ignores them.
        for (uint k = picked; k < nUsed; ++k) {
            Act[R.y + k] = 0.0f;
            Act[R.z + k] = 0.0f;
            Act[R.w + k] = asfloat(0xffffffffu);
        }
        if (picked > 0u) {
            float scale = asfloat(Q.x);
            float normInv = (Q.y != 0u) ? (1.0f / max(wsum, 6.103515625e-5f)) : 1.0f;
            float mult = (scale != 0.0f && scale != 1.0f) ? (normInv * scale) : normInv;
            if (mult != 1.0f) {
                for (uint k = 0u; k < picked; ++k) {
                    Act[R.z + k] *= mult;
                }
            }
        }
    }
}

// ------------------------------------------------------------- moe_accum_main
// P.x = nEmb, P.y = nUsed (routed count), P.z = expertOutStride
// R.x = routedOutBaseActOff, R.z = weightsActOff, R.w = dstHiddenActOff (added in-place)
// S.y = includeShared (0/1), S.z = sharedGateScalarActOff, S.w = sharedOutActOff
[numthreads(64,1,1)]
void moe_accum_main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= P.x) return;
    float sum = Act[R.w + i];
    for (uint k = 0u; k < P.y; ++k) {
        sum += Act[R.z + k] * Act[R.x + k * P.z + i];
    }
    if (S.y != 0u) {
        float g = 1.0f / (1.0f + exp(-Act[S.z]));
        sum += g * Act[S.w + i];
    }
    Act[R.w + i] = sum;
}
