StructuredBuffer<uint> Src : register(t0);
RWStructuredBuffer<uint> Out : register(u0);

// Wave-width-independent 64-lane tree reduction (uint sanity kernel).
groupshared uint gSum[64];
uint GroupSum(uint v, uint lane)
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

// Wave64 reduction sanity kernel (Milestone 2.1 kernel scaffold).
// Q3_K unpack/GEMV math is added after storage + parser verification.
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint v = Src[tid.x];
    uint total = GroupSum(v, tid.x & 63u);
    if ((tid.x & 63u) == 0u)
        Out[0] = total;
}
