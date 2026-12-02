// Exact low-LDS Wave64 Q5_K GEMV: one wave per row, 8 blocks per chunk,
// 8 lanes per block (lane t = 2*j + sub), 32 outputs per lane.
// Row layout: 48 blocks x 176 B = 8448 B. X = 12288 floats shared by all rows.
// Mirrored by tests/kernels/full_kernels_parity_test.cpp.
ByteAddressBuffer W : register(t0);
// graphAct is bound once as UAV0 and read/written through the same resource.
// Q.x = output float offset, Q.y = input float offset; both are absolute.
RWStructuredBuffer<float> Act : register(u0);

cbuffer Params : register(b0)
{
    uint4 P; // P.x=rows, P.y=blocksPerRow, P.z=blockBytes, P.w=debug
    uint4 Q; // Q.x=compact output base (float index)
}

float ActLoad(uint byteOff) { return Act[Q.y + (byteOff >> 2u)]; }
float4 ActLoad4(uint byteOff) {
    uint i = Q.y + (byteOff >> 2u);
    return float4(Act[i], Act[i + 1u], Act[i + 2u], Act[i + 3u]);
}

groupshared uint s_w[352]; // 8 * 176 B = 1408 B
groupshared float s_mx[64]; // signed max-abs activation per lane (Q8_K)

// Wave-width-independent 64-lane tree reduction. The whole group handles one
// row, so every thread must call this and every barrier is uniformly reached.
groupshared float gSum[64];
float GroupSum(float v, uint lane)
{
    gSum[lane] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32u; s > 0u; s >>= 1u)
    {
        if (lane < s) gSum[lane] += gSum[lane + s];
        GroupMemoryBarrierWithGroupSync();
    }
    return gSum[0];
}

// S1/math_ops.cpp MatVecQ8K: mx = signed activation with greatest |value|;
// iscale = -127/mx; q = min(127, round(x*iscale)); d = 1/iscale = -mx/127.
// Dot uses d*q (float accumulation in the shader, double on CPU).
// ggml nearest_int: magic 2^23+2^22, exact RNE ties-to-even.
int NNInt(float v) { return (asint(v + 12582912.0f) & 0x007fffff) - 0x00400000; }
float QAct(float v, float iscale, float d) {
    int q = NNInt(v * iscale);
    q = min(127, q);
    return d * (float)q;
}

uint u16_at(uint off)
{
    uint w = s_w[off >> 2u];
    return ((off & 2u) != 0u) ? (w >> 16u) : (w & 0xffffu);
}
uint byte_at(uint off) { return (s_w[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu; }

[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint row = tid.x / 64u;
    uint lane = tid.x % 64u;
    float acc_total = 0;

    if (row < P.x)
    {
        // M1 consistency: ceil(P.y/8) chunks (the old floor loop dropped a
        // partial tail and did zero chunks for a 1-block row).
        const uint chunks = (P.y + 7u) >> 3u;
        for (uint chunk = 0; chunk < chunks; ++chunk)
        {
            uint blocksThisChunk = min(8u, P.y - chunk * 8u);
            uint chunkByte = row * (P.y * P.z) + chunk * (8u * P.z);
            // 88 Load4s across the wave, clamped to the valid tail bytes.
            uint fill = (blocksThisChunk * 176u + 15u) >> 4u;
            for (uint i = lane; i < fill; i += 64u)
            {
                uint4 v = W.Load4(chunkByte + i * 16u);
                s_w[i*4u+0u] = v.x; s_w[i*4u+1u] = v.y;
                s_w[i*4u+2u] = v.z; s_w[i*4u+3u] = v.w;
            }
            GroupMemoryBarrierWithGroupSync();

            uint blk = lane >> 3u;
            uint t   = lane & 7u;
            float localMx = 0.0f;
            if (blk < blocksThisChunk) {
                uint abase = (chunk * 8u + blk) * 1024u + t * 128u;
                for (uint e = 0u; e < 32u; ++e) {
                    float v = ActLoad(abase + e * 4u);
                    if (abs(v) > abs(localMx)) localMx = v;   // SIGNED max
                }
            }
            s_mx[lane] = localMx;
            GroupMemoryBarrierWithGroupSync();
            float mx = 0.0f;
            for (uint k2 = 0u; k2 < 8u; ++k2) {
                float v = s_mx[blk * 8u + k2];
                if (abs(v) > abs(mx)) mx = v;
            }
            GroupMemoryBarrierWithGroupSync();
            float iscale = (mx != 0.0f) ? (-127.0f / mx) : 0.0f;
            float dAct = (mx != 0.0f) ? (1.0f / iscale) : 0.0f;
            if (blk < blocksThisChunk) // tail guard
            {
                uint j   = t >> 1u;
                uint sub = t & 1u;
                uint base = blk * 176u;
                float d  = f16tof32(u16_at(base + 0u));
                float mn = f16tof32(u16_at(base + 2u));

                uint sc = 0, m = 0;
                if (t < 4u)
                {
                    sc = byte_at(base + 4u + t) & 63u;
                    m  = byte_at(base + 8u + t) & 63u;
                }
                else
                {
                    sc = (byte_at(base + 8u + t) & 15u) | ((byte_at(base + t) >> 6u) << 4u);
                    m  = (byte_at(base + 8u + t) >> 4u) | ((byte_at(base + 4u + t) >> 6u) << 4u);
                }
                float d1 = d * (float)sc;
                float m1 = mn * (float)m;

                uint qsbase = base + 48u + j * 32u;
                uint qhbase = base + 16u;
                uint uhigh = (sub == 0u) ? (1u << (2u * j)) : (2u << (2u * j));
                uint xbase = (chunk * 8u + blk) * 1024u + t * 128u;
                // Exact ggml vec_dot_q5_K_q8_K: integer sub-block dot + min term.
                int aux[8] = {0,0,0,0,0,0,0,0};

                int bsum0 = 0, bsum1 = 0;
                [unroll] for (uint k = 0; k < 8u; ++k)
                {
                    float4 xv = ActLoad4(xbase + k * 16u);
                    [unroll] for (uint a = 0; a < 4u; ++a)
                    {
                        uint l = k * 4u + a;
                        uint qb = byte_at(qsbase + l);
                        int qw = (sub == 0u) ? (int)(qb & 15u) : (int)(qb >> 4u);
                        if ((byte_at(qhbase + l) & uhigh) != 0u) qw += 16;
                        int q8 = min(127, NNInt(xv[a] * iscale));
                        aux[l & 7u] += (int)sc * qw * q8;
                        // ggml q8_K bsums are SIGNED sums of q8 per 16-elem half.
                        if (l < 16u) bsum0 += q8; else bsum1 += q8;
                    }
                }
                float acc = 0.0f;
                [unroll] for (uint l2 = 0; l2 < 8u; ++l2) acc = acc + d * dAct * (float)aux[l2];
                acc -= mn * dAct * (float)((bsum0 + bsum1) * (int)m);
                acc_total += acc;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    float wave = GroupSum(acc_total, tid.x & 63u);
    if ((tid.x & 63u) == 0u) Act[Q.x + row] = wave;
}
