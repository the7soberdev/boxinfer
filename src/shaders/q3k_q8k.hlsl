// Fast Wave64 4-row-per-group Q3_K GEMV consuming pre-quantized Q8_K
// activations from t1 (StructuredBuffer<uint> Q8Act, 80 uints / 256-elem block).
// Dispatch: (rows + 3) / 4 groups of 64 threads.
ByteAddressBuffer W : register(t0);
StructuredBuffer<uint> Q8Act : register(t1);
RWStructuredBuffer<float> Act : register(u0);

cbuffer Params : register(b0)
{
    uint4 P; // P.x=rows, P.y=blocksPerRow, P.z=110, P.w=0
    uint4 Q; // Q.x=outOff (float index in Act), Q.y=q8ActWordOff (0)
}

groupshared uint s_w[4][224]; // 4 rows * (<= 2 B align pad + 8 * 110 B) <= 3584 B
groupshared float4 gSum4[4];  // Fallback reduction only when WaveGetLaneCount() < 64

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

uint scale_at(uint i, uint a, uint b, uint c, uint d)
{
    uint w = (i >> 2u) == 0u ? a : ((i >> 2u) == 1u ? b : ((i >> 2u) == 2u ? c : d));
    return (w >> ((i & 3u) * 8u)) & 0xffu;
}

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
    uint qj = t & 3u;
    uint qshift = qj * 2u;
    uint hmbit = half * 4u + qj;
    uint scBase = half * 8u + qj * 2u;

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint chunk = 0u; chunk < chunks; ++chunk)
    {
        uint blocksThisChunk = min(8u, P.y - chunk * 8u);
        uint chunkOff = chunk * (8u * 110u);
        uint rowMis[4] = { 0u, 0u, 0u, 0u };

        [unroll] for (uint r = 0u; r < 4u; ++r)
        {
            if (r < validRows) {
                uint rs = wBaseOff + (row0 + r) * rowBytes + chunkOff;
                uint mis = rs & 3u;
                rowMis[r] = mis;
                uint fill = (mis + blocksThisChunk * 110u + 15u) >> 4u;
                if (lane < fill) {
                    uint4 v = W.Load4((rs & ~3u) + lane * 16u);
                    s_w[r][lane * 4u + 0u] = v.x;
                    s_w[r][lane * 4u + 1u] = v.y;
                    s_w[r][lane * 4u + 2u] = v.z;
                    s_w[r][lane * 4u + 3u] = v.w;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (blk < blocksThisChunk)
        {
            uint ablk = Q.y + (chunk * 8u + blk) * 80u;
            float dAct = asfloat(Q8Act[ablk + 72u]);
            uint q8[8];
            [unroll] for (uint k = 0u; k < 8u; ++k)
                q8[k] = Q8Act[ablk + t * 8u + k];

            [unroll] for (uint r = 0u; r < 4u; ++r)
            {
                if (r < validRows)
                {
                    uint base = rowMis[r] + blk * 110u;
                    float d = f16tof32(u16_at(r, base + 108u));

                    uint aux0 = u32_at(r, base + 96u);
                    uint aux1 = u32_at(r, base + 100u);
                    uint aux2 = u32_at(r, base + 104u);
                    const uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
                    uint sw0 = (aux0 & km2) | (((aux2 >> 0u) & km1) << 4u);
                    uint sw1 = (aux1 & km2) | (((aux2 >> 2u) & km1) << 4u);
                    uint sw2 = ((aux0 >> 4u) & km2) | (((aux2 >> 4u) & km1) << 4u);
                    uint sw3 = ((aux1 >> 4u) & km2) | (((aux2 >> 6u) & km1) << 4u);

                    int sc0 = sg(scale_at(scBase + 0u, sw0, sw1, sw2, sw3)) - 32;
                    int sc1 = sg(scale_at(scBase + 1u, sw0, sw1, sw2, sw3)) - 32;

                    uint qbase0 = base + 32u + half * 32u;
                    int s_lo0 = 0, s_hi0 = 0;
                    [unroll] for (uint wi = 0u; wi < 4u; ++wi)
                    {
                        uint qbw = u32_at(r, qbase0 + wi * 4u);
                        uint hmw = u32_at(r, base + wi * 4u);
                        s_lo0 = dot4add_i8packed((qbw >> qshift) & 0x03030303u, q8[wi], s_lo0);
                        s_hi0 = dot4add_i8packed(((~hmw) >> hmbit) & 0x01010101u, q8[wi], s_hi0);
                    }
                    int s_lo1 = 0, s_hi1 = 0;
                    [unroll] for (uint wi = 0u; wi < 4u; ++wi)
                    {
                        uint qbw = u32_at(r, qbase0 + 16u + wi * 4u);
                        uint hmw = u32_at(r, base + 16u + wi * 4u);
                        s_lo1 = dot4add_i8packed((qbw >> qshift) & 0x03030303u, q8[4u + wi], s_lo1);
                        s_hi1 = dot4add_i8packed(((~hmw) >> hmbit) & 0x01010101u, q8[4u + wi], s_hi1);
                    }
                    int bsum = sc0 * (s_lo0 - (s_hi0 << 2)) + sc1 * (s_lo1 - (s_hi1 << 2));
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
