// Exact low-LDS Wave64 Q3_K GEMV: 880 B groupshared, 1 Load4 per lane, two barriers.
// Q3K_BLOCK_STRIDE is the per-block byte stride. GGUF packs Q3_K blocks at
// 110 B; q3k_padded_full.hlsl probes 112 B (16 B aligned). P.z must equal the
// same stride. Only the stride changes -- real block bytes stay at 110 and the
// two pad bytes are never read.
#ifndef Q3K_BLOCK_STRIDE
#define Q3K_BLOCK_STRIDE 110u
#endif
#define Q3K_GROUP_WORDS ((8u * Q3K_BLOCK_STRIDE) / 4u)
#define Q3K_LOAD_LANES  ((8u * Q3K_BLOCK_STRIDE) / 16u)
ByteAddressBuffer W : register(t0);
// graphAct is bound once as UAV0 and read/written through the same resource.
// Q.x = output float offset, Q.y = input float offset; both are absolute.
RWStructuredBuffer<float> Act : register(u0);

cbuffer Params : register(b0)
{
    uint4 P; // P.x=rows, P.y=blocksPerRow, P.z=blockBytes, P.w=debug
    uint4 Q; // Q.x=compact output base (float index), packed slots
}

float ActLoad(uint byteOff) { return Act[Q.y + (byteOff >> 2u)]; }
float4 ActLoad4(uint byteOff) {
    uint i = Q.y + (byteOff >> 2u);
    return float4(Act[i], Act[i + 1u], Act[i + 2u], Act[i + 3u]);
}

groupshared uint s_w[Q3K_GROUP_WORDS];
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

// ggml b29c606 mul_mat with K-quant weights quantises F32 activations to
// Q8_K per 256-element block: d=-amax/127, q=clamp(round(x/d),-127,127),
// then the dot uses d*q (float accumulation).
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
uint u32_at(uint off)
{
    uint idx = off >> 2u;
    return ((off & 2u) == 0u) ? s_w[idx] : ((s_w[idx] >> 16u) | (s_w[idx + 1u] << 16u));
}
// Read the byte directly from its containing word. Routing through u32_at()
// is WRONG: u32_at's unaligned path returns a word whose byte 0 is at off-2,
// so a subsequent (off&3)*8 shift skips a byte for off%4==2 or 3.
uint byte_at(uint off) { return (s_w[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu; }
int sg(uint v) { return v > 127u ? (int)v - 256 : (int)v; }
uint scale_at(uint i, uint a, uint b, uint c, uint d)
{
    uint w = (i >> 2u) == 0u ? a : ((i >> 2u) == 1u ? b : ((i >> 2u) == 2u ? c : d));
    return (w >> ((i & 3u) * 8u)) & 0xffu;
}

[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint row = tid.x / 64u;
    uint lane = tid.x % 64u;
    float acc_total = 0;

    if (row < P.x)
    {
        // M1: the old fixed `chunk < 6` assumed every row had exactly 48
        // blocks (n=12288). A 256-wide row has P.y=1, so the old loop read 47
        // blocks past the row and the X buffer. Iterate ceil(P.y/8) chunks and
        // mask off blocks that do not exist in the tail chunk.
        const uint chunks = (P.y + 7u) >> 3u;
        for (uint chunk = 0; chunk < chunks; ++chunk)
        {
            uint blocksThisChunk = min(8u, P.y - chunk * 8u);
            uint chunkByte = row * (P.y * P.z) + chunk * (8u * P.z);
            // Clamp 16-B loads to the valid prefix. A partial final Load4 may
            // touch <=15 B past the row inside the heap, but those bytes are
            // never consumed because blk >= blocksThisChunk is masked below.
            uint fillLanes = (blocksThisChunk * Q3K_BLOCK_STRIDE + 15u) >> 4u;
            if (lane < fillLanes)
            {
                uint4 v = W.Load4(chunkByte + lane * 16u);
                s_w[lane*4u+0u] = v.x; s_w[lane*4u+1u] = v.y;
                s_w[lane*4u+2u] = v.z; s_w[lane*4u+3u] = v.w;
            }
            GroupMemoryBarrierWithGroupSync();

            uint blk = lane >> 3u;
            uint t = lane & 7u;
            // Q8_K activation quant: amax over this lane's 32 elements, then
            // reduce across the 8 lanes sharing the 256-element block.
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
            if (blk < blocksThisChunk) // tail guard: no row/X over-read
            {
                uint base = blk * Q3K_BLOCK_STRIDE;
                float d = f16tof32(u16_at(base + 108u));

                uint aux0 = u32_at(base + 96u);
                uint aux1 = u32_at(base + 100u);
                uint aux2 = u32_at(base + 104u);
                const uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
                uint sw0 = (aux0 & km2) | (((aux2 >> 0u) & km1) << 4u);
                uint sw1 = (aux1 & km2) | (((aux2 >> 2u) & km1) << 4u);
                uint sw2 = ((aux0 >> 4u) & km2) | (((aux2 >> 4u) & km1) << 4u);
                uint sw3 = ((aux1 >> 4u) & km2) | (((aux2 >> 6u) & km1) << 4u);

                uint half = t >> 2u;
                uint qj = t & 3u;
                uint qshift = qj * 2u;
                // ggml advances the hmask bit across both 128-element halves:
                // bit index = half*4 + qj (0..7), matching m=1<<(4+j) at n=128.
                uint hmbit = half * 4u + qj;
                uint scBase = half * 8u + qj * 2u;
                uint qbase = base + 32u + half * 32u;
                uint hbase = base;
                // X holds n floats shared by every row (blocksPerRow*256).
                // Input float index = (chunk*8+blk)*256 + t*32 + sub*16 + l.
                // Byte offset = krow*1024 + t*128 (+ sub*64 + l*4 in the loops).
                uint xbase = (chunk * 8u + blk) * 1024u + t * 128u;
                // Exact ggml vec_dot_q3_K_q8_K: int32 sub-block accumulators.
                int aux[8] = {0,0,0,0,0,0,0,0};

                [unroll] for (uint sub = 0; sub < 2u; ++sub)
                {
                    int scw = sg(scale_at(scBase + sub, sw0,sw1,sw2,sw3)) - 32;
                    float4 xv0 = ActLoad4(xbase + sub * 64u);
                    float4 xv1 = ActLoad4(xbase + sub * 64u + 16u);
                    float4 xv2 = ActLoad4(xbase + sub * 64u + 32u);
                    float4 xv3 = ActLoad4(xbase + sub * 64u + 48u);
                    [unroll] for (uint l = 0; l < 16; ++l)
                    {
                        uint qb = byte_at(qbase + sub * 16u + l);
                        uint hm = byte_at(hbase + sub * 16u + l);
                        int qw = (int)((qb >> qshift) & 3u) - (((hm >> hmbit) & 1u) ? 0 : 4);
                        float x = l < 4u ? xv0[l] : (l < 8u ? xv1[l-4u] : (l < 12u ? xv2[l-8u] : xv3[l-12u]));
                        int q8 = min(127, NNInt(x * iscale));
                        aux[l & 7u] += scw * qw * q8;
                    }
                }
                float acc = 0.0f;
                [unroll] for (uint l = 0; l < 8u; ++l) acc = acc + d * dAct * (float)aux[l];
                acc_total += acc;
                if (P.w != 0u && row == 0u && chunk == 0u && lane < 2u)
                {
                    Act[Q.x + 4096u + blk * 4u + lane] = d;
                    Act[Q.x + 4104u + blk * 4u + lane] = acc;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    float wave = GroupSum(acc_total, tid.x & 63u);
    if ((tid.x & 63u) == 0u) Act[Q.x + row] = wave;
}
