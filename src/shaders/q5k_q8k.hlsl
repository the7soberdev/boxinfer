// Fast Wave64 4-row-per-group Q5_K GEMV consuming pre-quantized Q8_K
// activations from t1 (StructuredBuffer<uint> Q8Act, 80 uints / 256-elem block).
// Dispatch: (rows + 3) / 4 groups of 64 threads.
ByteAddressBuffer W : register(t0);
StructuredBuffer<uint> Q8Act : register(t1);
RWStructuredBuffer<float> Act : register(u0);

cbuffer Params : register(b0)
{
    uint4 P; // P.x=rows, P.y=blocksPerRow, P.z=176, P.w=0
    uint4 Q; // Q.x=outOff (float index in Act), Q.y=q8ActWordOff (0)
}

groupshared uint s_w[4][352]; // 4 * 8 * 176 B = 5632 B
groupshared float4 gSum4[4];

float4 WaveGroupSum4(float4 v, uint lane)
{
    float4 w = WaveActiveSum(v);
    uint wsz = WaveGetLaneCount();
    if (wsz >= 64u) return w;
    if (WaveIsFirstLane()) gSum4[lane / wsz] = w;
    GroupMemoryBarrierWithGroupSync();
    float4 tot = gSum4[0] + gSum4[1];
    if (wsz < 32u) tot += gSum4[2] + gSum4[3];
    return tot;
}

uint u16_at(uint r, uint off)
{
    uint w = s_w[r][off >> 2u];
    return ((off & 2u) != 0u) ? (w >> 16u) : (w & 0xffffu);
}
uint byte_at(uint r, uint off) { return (s_w[r][off >> 2u] >> ((off & 3u) * 8u)) & 0xffu; }

[numthreads(64,1,1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint row0 = gid.x * 4u;
    if (row0 >= P.x) return;

    uint lane = gtid.x;
    uint validRows = min(4u, P.x - row0);
    uint wBaseOff = 0u;
    if (Q.w != 0u) {
        uint slotOff = asuint(Act[Q.z]);
        if (slotOff == 0xffffffffu) {
            if (lane == 0u) {
                Act[Q.x + row0 + 0u] = 0.0f;
                if (validRows > 1u) Act[Q.x + row0 + 1u] = 0.0f;
                if (validRows > 2u) Act[Q.x + row0 + 2u] = 0.0f;
                if (validRows > 3u) Act[Q.x + row0 + 3u] = 0.0f;
            }
            return;
        }
        wBaseOff = slotOff + P.w;
    }
    uint rowBytes = P.y * P.z;
    const uint chunks = (P.y + 7u) >> 3u;

    uint blk = lane >> 3u;
    uint t = lane & 7u;
    uint j = t >> 1u;
    uint sub = t & 1u;
    uint qsWordOff = 12u + j * 8u; // (48 + j * 32) / 4

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint chunk = 0u; chunk < chunks; ++chunk)
    {
        uint blocksThisChunk = min(8u, P.y - chunk * 8u);
        uint chunkOff = chunk * (8u * 176u);
        uint fill = (blocksThisChunk * 176u + 15u) >> 4u;

        [unroll] for (uint r = 0u; r < 4u; ++r)
        {
            if (r < validRows) {
                uint baseByte = wBaseOff + (row0 + r) * rowBytes + chunkOff;
                for (uint i = lane; i < fill; i += 64u) {
                    uint4 v = W.Load4(baseByte + i * 16u);
                    s_w[r][i * 4u + 0u] = v.x;
                    s_w[r][i * 4u + 1u] = v.y;
                    s_w[r][i * 4u + 2u] = v.z;
                    s_w[r][i * 4u + 3u] = v.w;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (blk < blocksThisChunk)
        {
            uint ablk = Q.y + (chunk * 8u + blk) * 80u;
            float dAct = asfloat(Q8Act[ablk + 72u]);
            uint bw = Q8Act[ablk + 64u + t];
            int bsum = ((int)(bw << 16u) >> 16) + ((int)bw >> 16);
            uint q8[8];
            [unroll] for (uint k = 0u; k < 8u; ++k)
                q8[k] = Q8Act[ablk + t * 8u + k];

            [unroll] for (uint r = 0u; r < 4u; ++r)
            {
                if (r < validRows)
                {
                    uint base = blk * 176u;
                    float d = f16tof32(u16_at(r, base + 0u));
                    float mn = f16tof32(u16_at(r, base + 2u));

                    uint sc = 0u, m = 0u;
                    if (t < 4u) {
                        sc = byte_at(r, base + 4u + t) & 63u;
                        m  = byte_at(r, base + 8u + t) & 63u;
                    } else {
                        sc = (byte_at(r, base + 8u + t) & 15u) | ((byte_at(r, base + t) >> 6u) << 4u);
                        m  = (byte_at(r, base + 8u + t) >> 4u) | ((byte_at(r, base + 4u + t) >> 6u) << 4u);
                    }

                    uint bWord = base >> 2u;
                    uint qsWord = bWord + qsWordOff;
                    uint qhWord = bWord + 4u;
                    int sumq = 0;
                    [unroll] for (uint k = 0u; k < 8u; ++k)
                    {
                        uint qbw = s_w[r][qsWord + k];
                        uint qhw = s_w[r][qhWord + k];
                        uint nib = (sub == 0u) ? (qbw & 0x0f0f0f0fu) : ((qbw >> 4u) & 0x0f0f0f0fu);
                        uint hi5 = ((qhw >> t) & 0x01010101u) << 4u;
                        sumq = dot4add_i8packed(nib | hi5, q8[k], sumq);
                    }
                    acc[r] += dAct * (d * (float)((int)sc * sumq) - mn * (float)((int)m * bsum));
                }
            }
        }
        if (chunk + 1u < chunks)
            GroupMemoryBarrierWithGroupSync();
    }

    float4 wave = WaveGroupSum4(acc, lane);
    if (lane == 0u) {
        Act[Q.x + row0 + 0u] = wave.x;
        if (validRows > 1u) Act[Q.x + row0 + 1u] = wave.y;
        if (validRows > 2u) Act[Q.x + row0 + 2u] = wave.z;
        if (validRows > 3u) Act[Q.x + row0 + 3u] = wave.w;
    }
}
