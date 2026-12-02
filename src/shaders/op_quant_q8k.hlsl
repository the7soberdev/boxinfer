// Pre-quantize an FP32 activation vector in Act[P.x .. P.x + n) into Q8_K
// blocks in Q8Out (u2), ONCE per MatVec/shared-input group.
// Stride per 256-element block = 80 uints (320 bytes, 16-B aligned):
//   [0..63]  : 256 int8 qs packed 4/uint in natural element order
//   [64..71] : 16 int16 bsums packed 2/uint (g0=low16, g1=high16)
//   [72]     : asuint(float d)
//   [73..79] : padding
// Dispatch: (n / 256) groups of 64 threads (1 group per 256-element block).
ByteAddressBuffer W : register(t0);
StructuredBuffer<float> Helpers : register(t1);
RWStructuredBuffer<float> Act : register(u0);
RWStructuredBuffer<float> State : register(u1);
RWStructuredBuffer<uint> Q8Out : register(u2);

cbuffer Params : register(b0)
{
    uint4 P; // P.x = xOff (float offset in Act), P.y = dstWordOff (0)
    uint4 Q;
    uint4 R;
    uint4 S;
}

groupshared float s_mx[64];
groupshared int s_bsum[64];

int NNInt(float v) { return (asint(v + 12582912.0f) & 0x007fffff) - 0x00400000; }

[numthreads(64,1,1)]
void quant_q8k_main(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID)
{
    uint blk = gid.x;
    uint lane = tid.x & 63u;
    uint base = P.x + blk * 256u + lane * 4u;
    float4 xv = float4(Act[base], Act[base + 1u], Act[base + 2u], Act[base + 3u]);

    float lmx = xv.x;
    if (abs(xv.y) > abs(lmx)) lmx = xv.y;
    if (abs(xv.z) > abs(lmx)) lmx = xv.z;
    if (abs(xv.w) > abs(lmx)) lmx = xv.w;
    s_mx[lane] = lmx;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lane < s) {
            float a = s_mx[lane];
            float b = s_mx[lane + s];
            if (abs(b) > abs(a)) s_mx[lane] = b;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float mx = s_mx[0];
    float iscale = (mx != 0.0f) ? (-127.0f / mx) : 0.0f;
    float d = (mx != 0.0f) ? (1.0f / iscale) : 0.0f;

    int q0 = min(127, NNInt(xv.x * iscale));
    int q1 = min(127, NNInt(xv.y * iscale));
    int q2 = min(127, NNInt(xv.z * iscale));
    int q3 = min(127, NNInt(xv.w * iscale));

    uint outBase = P.y + blk * 80u;
    Q8Out[outBase + lane] = ((uint)q0 & 0xffu) | (((uint)q1 & 0xffu) << 8u) |
                            (((uint)q2 & 0xffu) << 16u) | (((uint)q3 & 0xffu) << 24u);

    s_bsum[lane] = q0 + q1 + q2 + q3;
    GroupMemoryBarrierWithGroupSync();

    if (lane < 8u) {
        uint g0 = lane * 2u;
        int b0 = s_bsum[g0 * 4u + 0u] + s_bsum[g0 * 4u + 1u] +
                 s_bsum[g0 * 4u + 2u] + s_bsum[g0 * 4u + 3u];
        int b1 = s_bsum[(g0 + 1u) * 4u + 0u] + s_bsum[(g0 + 1u) * 4u + 1u] +
                 s_bsum[(g0 + 1u) * 4u + 2u] + s_bsum[(g0 + 1u) * 4u + 3u];
        Q8Out[outBase + 64u + lane] = ((uint)b0 & 0xffffu) | (((uint)b1 & 0xffffu) << 16u);
    }
    if (lane == 0u) {
        Q8Out[outBase + 72u] = asuint(d);
    }
}
