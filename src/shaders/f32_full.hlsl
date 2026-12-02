// Exact low-LDS Wave64 F32 GEMV: F32 rows stay EXACT (no ggml Q8_K
// activation quantisation). One wave per row, 8 blocks per chunk,
// 8 lanes per block (32 contiguous floats per lane), 6 chunks = 48 blocks/row.
// Row layout: 48 blocks x 1024 B = 49152 B. X = 12288 floats shared by all rows.
// Mirrored by tests/kernels/full_kernels_parity_test.cpp.
ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWStructuredBuffer<float> Out : register(u0);

cbuffer Params : register(b0)
{
    uint4 P; // P.x=rows, P.y=blocksPerRow, P.z=blockBytes, P.w=debug
    uint4 Q; // Q.x=compact output base (float index)
}

groupshared uint s_w[2048]; // 8 * 1024 B = 8192 B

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

uint u32_at(uint off)
{
    uint idx = off >> 2u;
    return ((off & 2u) == 0u) ? s_w[idx] : ((s_w[idx] >> 16u) | (s_w[idx + 1u] << 16u));
}

[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint row = tid.x / 64u;
    uint lane = tid.x % 64u;
    float acc_total = 0;

    if (row < P.x)
    {
        // M1: ceil(P.y/8) chunks, never a fixed 6 (only valid for 48 blocks).
        const uint chunks = (P.y + 7u) >> 3u;
        for (uint chunk = 0; chunk < chunks; ++chunk)
        {
            uint blocksThisChunk = min(8u, P.y - chunk * 8u);
            uint chunkByte = row * (P.y * P.z) + chunk * (8u * P.z);
            // 64 Load4s per valid block across the wave, clamped for the tail.
            uint fill = blocksThisChunk * 64u;
            for (uint i = lane; i < fill; i += 64u)
            {
                uint4 v = W.Load4(chunkByte + i * 16u);
                s_w[i*4u+0u] = v.x; s_w[i*4u+1u] = v.y;
                s_w[i*4u+2u] = v.z; s_w[i*4u+3u] = v.w;
            }
            GroupMemoryBarrierWithGroupSync();

            uint blk = lane >> 3u;
            uint t   = lane & 7u;
            if (blk < blocksThisChunk) // tail guard
            {
                uint base = blk * 1024u + t * 128u; // byte offset of this lane's 32 floats
                uint xbase = (chunk * 8u + blk) * 1024u + t * 128u;
                float acc = 0;

                [unroll] for (uint k = 0; k < 8u; ++k)
                {
                    float4 xv = asfloat(X.Load4(xbase + k * 16u));
                    float4 wv = asfloat(uint4(
                        u32_at(base + k * 16u + 0u), u32_at(base + k * 16u + 4u),
                        u32_at(base + k * 16u + 8u), u32_at(base + k * 16u + 12u)));
                    [unroll] for (uint a = 0; a < 4u; ++a) acc += wv[a] * xv[a];
                }
                acc_total += acc;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    float wave = GroupSum(acc_total, tid.x & 63u);
    if ((tid.x & 63u) == 0u) Out[Q.x + row] = wave;
}
