// Exact low-LDS Wave64 Q8_0 GEMV for TestFullCUGeneric:
//   rows x (n/32) Q8_0 blocks of 34 B, 8 blocks/chunk, 8 lanes/block,
//   4 elements/lane. X = n floats; block kk uses input[kk*32 + i].
// Mirrored by tests/kernels/full_kernels_parity_test.cpp (Mirror8).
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

groupshared uint s_w[68]; // 8 * 34 B = 272 B
groupshared float s_amax[64]; // Q8_0 activation amax per lane
groupshared float gSum[4];
float WaveGroupSum(float v, uint lane)
{
    float w = WaveActiveSum(v);
    uint wsz = WaveGetLaneCount();
    if (wsz >= 64u) return w;
    if (WaveIsFirstLane()) gSum[lane / wsz] = w;
    GroupMemoryBarrierWithGroupSync();
    float tot = gSum[0] + gSum[1];
    if (wsz < 32u) tot += gSum[2] + gSum[3];
    return tot;
}

// ggml nearest_int: magic 2^23+2^22, exact RNE ties-to-even.
int NNInt(float v) { return (asint(v + 12582912.0f) & 0x007fffff) - 0x00400000; }
float QAct(float v, float d, float id) {
    int q = NNInt(v * id);
    q = clamp(q, -127, 127);
    return d * (float)q;
}

uint u16_at(uint off)
{
    uint w = s_w[off >> 2u];
    return ((off & 2u) != 0u) ? (w >> 16u) : (w & 0xffffu);
}
uint u32_at(uint off)
{
    uint idx = off >> 2u;
    return ((off & 2u) == 0u) ? s_w[idx] : ((s_w[idx] >> 16u) | (s_w[idx + 1u] << 16u));
}
uint byte_at(uint off) { return (s_w[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu; }
int sg(uint v) { return v > 127u ? (int)v - 256 : (int)v; }

[numthreads(64,1,1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint row = gid.x;
    uint lane = gtid.x;
    if (row >= P.x) return;
    float acc_total = 0;

    // M1: ceil(P.y/8) chunks, never a fixed 6 (only valid for 48 blocks).
    const uint chunks = (P.y + 7u) >> 3u;
    for (uint chunk = 0; chunk < chunks; ++chunk)
    {
        uint blocksThisChunk = min(8u, P.y - chunk * 8u);
        uint chunkByte = row * (P.y * P.z) + chunk * (8u * P.z);
        uint fill = (blocksThisChunk * 34u + 15u) >> 4u;
        for (uint i = lane; i < fill; i += 64u)
        {
            uint4 v = W.Load4(chunkByte + i * 16u);
            s_w[i*4u+0u] = v.x; s_w[i*4u+1u] = v.y;
            s_w[i*4u+2u] = v.z; s_w[i*4u+3u] = v.w;
        }
        GroupMemoryBarrierWithGroupSync();

        uint blk = lane >> 3u;
        uint t   = lane & 7u;
        float localAmax = 0.0f;
        float4 av = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (blk < blocksThisChunk) {
            uint abase = (chunk * 8u + blk) * 128u + t * 16u;
            av = ActLoad4(abase);
            localAmax = max(max(abs(av.x), abs(av.y)), max(abs(av.z), abs(av.w)));
        }
        s_amax[lane] = localAmax;
        GroupMemoryBarrierWithGroupSync();
        float abamax = 0.0f;
        for (uint k2 = 0u; k2 < 8u; ++k2) abamax = max(abamax, s_amax[blk * 8u + k2]);
        float dAct = abamax / 127.0f;
        float idAct = (dAct != 0.0f) ? (1.0f / dAct) : 0.0f;
        if (blk < blocksThisChunk)
        {
            uint base = blk * 34u;
            float d = f16tof32(u16_at(base + 0u));
            int q0 = min(127, NNInt(av.x * idAct));
            int q1 = min(127, NNInt(av.y * idAct));
            int q2 = min(127, NNInt(av.z * idAct));
            int q3 = min(127, NNInt(av.w * idAct));
            uint q8p = ((uint)q0 & 0xffu) | (((uint)q1 & 0xffu) << 8u) |
                       (((uint)q2 & 0xffu) << 16u) | (((uint)q3 & 0xffu) << 24u);
            uint qwp = u32_at(base + 2u + t * 4u);
            int sumi = dot4add_i8packed(qwp, q8p, 0);
            acc_total += d * dAct * (float)sumi;
        }
        if (chunk + 1u < chunks)
            GroupMemoryBarrierWithGroupSync();
    }
    float wave = WaveGroupSum(acc_total, lane);
    if (lane == 0u) Act[Q.x + row] = wave;
}
