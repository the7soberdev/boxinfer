// Optimized low-LDS Wave64 Q6_K GEMV: one wave per row, 8 blocks per chunk,
// 8 lanes per block (lane t = 4*half + q), 32 outputs per lane.
// Row layout: 48 blocks x 210 B = 10080 B. X = 12288 floats shared by all rows.
// Double-buffered groupshared hides the fill barrier; the q==0..3 path is
// branchless and the two scales are hoisted. Parity mirrored by
// tests/kernels/full_kernels_parity_test.cpp (Mirror6).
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

groupshared uint s_w[2][420]; // 2 * 8 * 210 B = 3360 B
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

uint u16_at(uint buf, uint off)
{
    uint w = s_w[buf][off >> 2u];
    return ((off & 2u) != 0u) ? (w >> 16u) : (w & 0xffffu);
}
uint byte_at(uint buf, uint off) { return (s_w[buf][off >> 2u] >> ((off & 3u) * 8u)) & 0xffu; }
int sg(uint v) { return v > 127u ? (int)v - 256 : (int)v; }

[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint row = tid.x / 64u;
    uint lane = tid.x % 64u;
    float acc_total = 0;

    if (row < P.x)
    {
        uint rowByte = row * (P.y * P.z);
        uint cur = 0u;
        // M1: ceil(P.y/8) chunks. `P.y >> 3` was both an undercount for a
        // partial tail and a hard-coded 6 in the main loop.
        const uint chunks = (P.y + 7u) >> 3u;
        uint fill0 = (min(8u, P.y) * 210u + 15u) >> 4u;

        // Prime buffer 0 with chunk 0, clamped to the valid prefix.
        for (uint i = lane; i < fill0; i += 64u)
        {
            uint4 v = W.Load4(rowByte + i * 16u);
            s_w[0][i*4u+0u] = v.x; s_w[0][i*4u+1u] = v.y;
            s_w[0][i*4u+2u] = v.z; s_w[0][i*4u+3u] = v.w;
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint chunk = 0; chunk < chunks; ++chunk)
        {
            uint blocksThisChunk = min(8u, P.y - chunk * 8u);
            // Prefetch the NEXT chunk into the other buffer while the current
            // buffer is being read. Its writes become visible at the barrier
            // at the end of this iteration.
            if (chunk + 1u < chunks)
            {
                uint nxt = 1u - cur;
                uint nextByte = rowByte + (chunk + 1u) * (8u * P.z);
                uint fillNext = (min(8u, P.y - (chunk + 1u) * 8u) * 210u + 15u) >> 4u;
                for (uint i = lane; i < fillNext; i += 64u)
                {
                    uint4 v = W.Load4(nextByte + i * 16u);
                    s_w[nxt][i*4u+0u] = v.x; s_w[nxt][i*4u+1u] = v.y;
                    s_w[nxt][i*4u+2u] = v.z; s_w[nxt][i*4u+3u] = v.w;
                }
            }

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
                uint half = t >> 2u;
                uint q   = t & 3u;
                uint base = blk * 210u;
                float d = f16tof32(u16_at(cur, base + 208u));

                uint qlbase = base + half * 64u;
                uint qhbase = base + 128u + half * 32u;
                uint scb    = base + 192u + half * 8u;
                uint xbase = (chunk * 8u + blk) * 1024u + t * 128u;

                uint scbq = scb + q * 2u;
                int sc0 = sg(byte_at(cur, scbq));
                int sc1 = sg(byte_at(cur, scbq + 1u));
                // Exact ggml vec_dot_q6_K_q8_K: integer sub-block dot.
                int aux[8] = {0,0,0,0,0,0,0,0};

                [unroll] for (uint k = 0; k < 8u; ++k)
                {
                    float4 xv = ActLoad4(xbase + k * 16u);
                    [unroll] for (uint a = 0; a < 4u; ++a)
                    {
                        uint l = k * 4u + a;
                        int scw = (l < 16u) ? sc0 : sc1;
                        uint qlv = byte_at(cur, qlbase + l + ((q & 1u) << 5u));
                        uint qhv = byte_at(cur, qhbase + l);
                        uint lo = ((q >> 1u) & 1u) ? (qlv >> 4u) : (qlv & 15u);
                        uint hi = (qhv >> (q * 2u)) & 3u;
                        int qw = (int)(lo | (hi << 4u)) - 32;
                        int q8 = min(127, NNInt(xv[a] * iscale));
                        aux[l & 7u] += scw * qw * q8;
                    }
                }
                float acc = 0.0f;
                [unroll] for (uint l2 = 0; l2 < 8u; ++l2) acc = acc + d * dAct * (float)aux[l2];
                acc_total += acc;
            }
            GroupMemoryBarrierWithGroupSync();
            cur = 1u - cur;
        }
    }
    float wave = GroupSum(acc_total, tid.x & 63u);
    if ((tid.x & 63u) == 0u) Act[Q.x + row] = wave;
}
