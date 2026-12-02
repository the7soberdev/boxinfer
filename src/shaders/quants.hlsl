// Wave64 GEMV verification kernels for all six quant formats present in Q3_K_S GGUF.
// Root signature: b0 = StructuredBuffer<uint> packed bytes, b1 = StructuredBuffer<float> input,
// u0 = RWStructuredBuffer<float> output.

StructuredBuffer<uint> Bytes : register(t0);
StructuredBuffer<float> Input : register(t1);
RWStructuredBuffer<float> Output : register(u0);

// Wave-width-independent 64-lane tree reduction. Each entry point dispatches
// one 64-thread group, so every thread reaches every barrier.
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

uint ByteAt(uint base, uint i)
{
    return (Bytes[(base + i) >> 2] >> (((base + i) & 3) * 8)) & 0xff;
}

// VERIFIED MATCH vs ggml b29c606 ggml_compute_fp16_to_fp32: HLSL f16tof32
// decodes IEEE half (RNE, subnormal 0x0001 -> 2^-24). No manual 2x-subnormal
// branch exists here (the old CPU bug is not reproduced in HLSL).
float H2F(uint h) { return f16tof32(h); }

int Signed(uint v) { return v > 127 ? (int)v - 256 : (int)v; }

void GetScaleMin(uint base, int j, out uint sc, out uint m)
{
    if (j < 4) { sc = ByteAt(base, j) & 63; m = ByteAt(base, j + 4) & 63; }
    else { sc = (ByteAt(base, j + 4) & 0xF) | ((ByteAt(base, j - 4) >> 6) << 4);
           m = (ByteAt(base, j + 4) >> 4) | ((ByteAt(base, j) >> 6) << 4); }
}

float DotQ3K(uint block)
{
    uint b = block * 110;
    uint hb = b;
    float d = H2F(ByteAt(b, 108) | (ByteAt(b, 109) << 8));
    uint a0 = ByteAt(b, 96) | (ByteAt(b, 97) << 8) | (ByteAt(b, 98) << 16) | (ByteAt(b, 99) << 24);
    uint a1 = ByteAt(b, 100) | (ByteAt(b, 101) << 8) | (ByteAt(b, 102) << 16) | (ByteAt(b, 103) << 24);
    uint a2 = ByteAt(b, 104) | (ByteAt(b, 105) << 8) | (ByteAt(b, 106) << 16) | (ByteAt(b, 107) << 24);
    uint a3 = 0;
    uint tmp = a2;
    a2 = ((a0 >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
    a3 = ((a1 >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
    a0 = (a0 & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4);
    a1 = (a1 & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
    uint words[4]; words[0]=a0; words[1]=a1; words[2]=a2; words[3]=a3;

    int is = 0;
    uint m = 1;
    float sum = 0;
    for (uint n = 0; n < 256; n += 128)
    {
        uint shift = 0;
        for (uint j = 0; j < 4; ++j)
        {
            int sc = Signed((words[is >> 2] >> ((is & 3) * 8)) & 0xff); ++is;
            float dl = d * (float)(sc - 32);
            for (uint l = 0; l < 16; ++l)
            {
                uint hmByte = ByteAt(hb, l);
                float q = (float)((ByteAt(b, 32 + l) >> shift) & 3);
                q -= (hmByte & m) ? 0.0f : 4.0f;
                sum += dl * q * Input[n + j * 32 + l];
            }
            sc = Signed((words[is >> 2] >> ((is & 3) * 8)) & 0xff); ++is;
            dl = d * (float)(sc - 32);
            for (uint l = 0; l < 16; ++l)
            {
                uint hmByte = ByteAt(hb, 16 + l);
                float q = (float)((ByteAt(b, 32 + 16 + l) >> shift) & 3);
                q -= (hmByte & m) ? 0.0f : 4.0f;
                sum += dl * q * Input[n + j * 32 + 16 + l];
            }
            shift += 2;
            m <<= 1;
        }
        b += 32;
    }
    return sum;
}

float DotQ4K(uint block, bool hasHigh)
{
    uint b = block * (hasHigh ? 176 : 144);
    float d = H2F(ByteAt(b, 0) | (ByteAt(b, 1) << 8));
    float mn = H2F(ByteAt(b, 2) | (ByteAt(b, 3) << 8));
    uint qbase = b + (hasHigh ? 48 : 16);
    uint hbase = b + 16;
    int is = 0;
    uint u1 = 1, u2 = 2;
    float sum = 0;
    for (uint j = 0; j < 256; j += 64)
    {
        uint sc, m;
        GetScaleMin(b + 4, is + 0, sc, m); float d1 = d * (float)sc, m1 = mn * (float)m;
        GetScaleMin(b + 4, is + 1, sc, m); float d2 = d * (float)sc, m2 = mn * (float)m;
        for (uint l = 0; l < 32; ++l)
        {
            float q0 = (float)(ByteAt(qbase, l) & 0xF);
            float q1 = (float)(ByteAt(qbase, l) >> 4);
            if (hasHigh)
            {
                if (ByteAt(hbase, l) & u1) q0 += 16.0f;
                if (ByteAt(hbase, l) & u2) q1 += 16.0f;
            }
            sum += (d1 * q0 - m1) * Input[j + l];
            sum += (d2 * q1 - m2) * Input[j + 32 + l];
        }
        qbase += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
    return sum;
}

float DotQ6K(uint block)
{
    uint b = block * 210;
    float d = H2F(ByteAt(b, 208) | (ByteAt(b, 209) << 8));
    float sum = 0;
    uint ql = b, qh = b + 128, scb = b + 192;
    for (uint n = 0; n < 256; n += 128)
    {
        for (uint l = 0; l < 32; ++l)
        {
            uint is_ = l / 16;
            int sc0 = Signed(ByteAt(scb, is_ + 0)), sc2 = Signed(ByteAt(scb, is_ + 2));
            int sc4 = Signed(ByteAt(scb, is_ + 4)), sc6 = Signed(ByteAt(scb, is_ + 6));
            int q1 = (int)((ByteAt(ql, l) & 0xF) | ((ByteAt(qh, l) >> 0) & 3) << 4) - 32;
            int q2 = (int)((ByteAt(ql, l + 32) & 0xF) | ((ByteAt(qh, l) >> 2) & 3) << 4) - 32;
            int q3 = (int)((ByteAt(ql, l) >> 4) | ((ByteAt(qh, l) >> 4) & 3) << 4) - 32;
            int q4 = (int)((ByteAt(ql, l + 32) >> 4) | ((ByteAt(qh, l) >> 6) & 3) << 4) - 32;
            sum += d * (float)sc0 * (float)q1 * Input[n + l];
            sum += d * (float)sc2 * (float)q2 * Input[n + l + 32];
            sum += d * (float)sc4 * (float)q3 * Input[n + l + 64];
            sum += d * (float)sc6 * (float)q4 * Input[n + l + 96];
        }
        ql += 64; qh += 32; scb += 8;
    }
    return sum;
}

float DotQ8_0(uint block)
{
    uint b = block * 34;
    float d = H2F(ByteAt(b, 0) | (ByteAt(b, 1) << 8));
    float sum = 0;
    for (uint i = 0; i < 32; ++i) sum += (float)Signed(ByteAt(b, 2 + i)) * d * Input[block * 256 + i];
    return sum;
}

// For Q8_0 and F32 tests we use a shared 256-float input, so use block-local index.
float DotQ8_0Shared(uint block)
{
    uint b = block * 34;
    float d = H2F(ByteAt(b, 0) | (ByteAt(b, 1) << 8));
    float sum = 0;
    for (uint i = 0; i < 32; ++i) sum += (float)Signed(ByteAt(b, 2 + i)) * d * Input[i];
    return sum;
}

float DotF32(uint block)
{
    float sum = 0;
    uint b = block * 1024;
    for (uint i = 0; i < 256; ++i)
    {
        uint bits = ByteAt(b, i*4) | (ByteAt(b, i*4+1) << 8) | (ByteAt(b, i*4+2) << 16) | (ByteAt(b, i*4+3) << 24);
        float w;
        w = asfloat(bits);
        sum += w * Input[i];
    }
    return sum;
}

void WaveStore(float s, uint tid)
{
    float total = GroupSum(s, tid & 63u);
    if ((tid & 63u) == 0u) Output[0] = total;
}

[numthreads(64,1,1)] void q3k_main(uint3 tid : SV_DispatchThreadID) { WaveStore(DotQ3K(tid.x), tid.x); }
[numthreads(64,1,1)] void q4k_main(uint3 tid : SV_DispatchThreadID) { WaveStore(DotQ4K(tid.x, false), tid.x); }
[numthreads(64,1,1)] void q5k_main(uint3 tid : SV_DispatchThreadID) { WaveStore(DotQ4K(tid.x, true), tid.x); }
[numthreads(64,1,1)] void q6k_main(uint3 tid : SV_DispatchThreadID) { WaveStore(DotQ6K(tid.x), tid.x); }
[numthreads(64,1,1)] void q8_0_main(uint3 tid : SV_DispatchThreadID) { WaveStore(DotQ8_0Shared(tid.x), tid.x); }
[numthreads(64,1,1)] void f32_main(uint3 tid : SV_DispatchThreadID) { WaveStore(DotF32(tid.x), tid.x); }
