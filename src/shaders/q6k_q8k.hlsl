// Fast Wave64 4-row-per-group Q6_K GEMV consuming pre-quantized Q8_K
// activations from t1 (StructuredBuffer<uint> Q8Act, 80 uints / 256-elem block).
// Dispatch: (rows + 3) / 4 groups of 64 threads.
ByteAddressBuffer W : register(t0);
StructuredBuffer<uint> Q8Act : register(t1);
RWStructuredBuffer<float> Act : register(u0);

cbuffer Params : register(b0)
{
    uint4 P; // P.x=rows, P.y=blocksPerRow, P.z=210, P.w=0
    uint4 Q; // Q.x=outOff (float index in Act), Q.y=q8ActWordOff (0)
}

groupshared uint s_w[4][424]; // 4 * (<= 2 B align pad + 8 * 210 B) <= 6784 B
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

uint u32_at(uint r, uint off)
{
    uint idx = off >> 2u;
    return ((off & 2u) == 0u) ? s_w[r][idx] : ((s_w[r][idx] >> 16u) | (s_w[r][idx + 1u] << 16u));
}

int sg(uint v) { return v > 127u ? (int)v - 256 : (int)v; }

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
    uint half = t >> 2u;
    uint q = t & 3u;
    uint qshift = q * 2u;
    uint qlShift = ((q >> 1u) & 1u) * 4u;
    uint qlSubOff = half * 64u + ((q & 1u) << 5u);
    uint qhSubOff = 128u + half * 32u;
    uint scSubOff = 192u + half * 8u + q * 2u;

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint chunk = 0u; chunk < chunks; ++chunk)
    {
        uint blocksThisChunk = min(8u, P.y - chunk * 8u);
        uint chunkOff = chunk * (8u * 210u);
        uint rowMis[4] = { 0u, 0u, 0u, 0u };

        [unroll] for (uint r = 0u; r < 4u; ++r)
        {
            if (r < validRows) {
                uint rs = wBaseOff + (row0 + r) * rowBytes + chunkOff;
                uint mis = rs & 3u;
                rowMis[r] = mis;
                uint fill = (mis + blocksThisChunk * 210u + 15u) >> 4u;
                for (uint i = lane; i < fill; i += 64u) {
                    uint4 v = W.Load4((rs & ~3u) + i * 16u);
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
            int bsum0 = (int)(bw << 16u) >> 16;
            int bsum1 = (int)bw >> 16;
            uint q8[8];
            [unroll] for (uint k = 0u; k < 8u; ++k)
                q8[k] = Q8Act[ablk + t * 8u + k];

            [unroll] for (uint r = 0u; r < 4u; ++r)
            {
                if (r < validRows)
                {
                    uint base = rowMis[r] + blk * 210u;
                    float d = f16tof32(u16_at(r, base + 208u));
                    uint scwPair = u16_at(r, base + scSubOff);
                    int sc0 = sg(scwPair & 0xffu);
                    int sc1 = sg(scwPair >> 8u);

                    uint qlbase = base + qlSubOff;
                    uint qhbase = base + qhSubOff;
                    int s0 = 0, s1 = 0;
                    [unroll] for (uint k = 0u; k < 4u; ++k)
                    {
                        uint qlw = u32_at(r, qlbase + k * 4u);
                        uint qhw = u32_at(r, qhbase + k * 4u);
                        uint u6 = ((qlw >> qlShift) & 0x0f0f0f0fu) | (((qhw >> qshift) & 0x03030303u) << 4u);
                        s0 = dot4add_i8packed(u6, q8[k], s0);
                    }
                    [unroll] for (uint k = 4u; k < 8u; ++k)
                    {
                        uint qlw = u32_at(r, qlbase + k * 4u);
                        uint qhw = u32_at(r, qhbase + k * 4u);
                        uint u6 = ((qlw >> qlShift) & 0x0f0f0f0fu) | (((qhw >> qshift) & 0x03030303u) << 4u);
                        s1 = dot4add_i8packed(u6, q8[k], s1);
                    }
                    int bsum = sc0 * (s0 - (bsum0 << 5)) + sc1 * (s1 - (bsum1 << 5));
                    acc[r] += d * dAct * (float)bsum;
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
