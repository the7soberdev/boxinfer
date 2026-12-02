// Correct F32 GEMV for arbitrary column counts (e.g. 32-row ssm_beta/ssm_alpha
// projections). The legacy f32_full assumes 256-element/1024-byte blocks and
// over-reads small tensors by 128x. This shader uses one lane per element.
// F32 stays EXACT: no ggml activation quantisation is applied (VERIFY).
// Root signature: b0 Params, t0 W (ByteAddressBuffer of FP32 rows),
// t1 X (ByteAddressBuffer of FP32 activations), u0 Out (RWStructuredBuffer<float>).
// P.x = rows, P.y = columns (elements per row); Q.x = output base.
ByteAddressBuffer W : register(t0);
// graphAct is bound once as UAV0 and read/written through the same resource.
// Q.x = output float offset, Q.y = input float offset; both are absolute.
RWStructuredBuffer<float> Act : register(u0);

cbuffer Params : register(b0)
{
    uint4 P;
    uint4 Q;
}

float ActLoad(uint byteOff) { return Act[Q.y + (byteOff >> 2u)]; }
float4 ActLoad4(uint byteOff) {
    uint i = Q.y + (byteOff >> 2u);
    return float4(Act[i], Act[i + 1u], Act[i + 2u], Act[i + 3u]);
}

// Wave-width-independent 64-lane tree reduction. The whole group handles one
// row, so every thread must call this and every barrier is uniformly reached.
groupshared float gSum[4];
float GroupSum(float v, uint lane)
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

[numthreads(64,1,1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint row = gid.x;
    uint lane = gtid.x;
    if (row >= P.x) return;
    float acc = 0.0f;
    uint rowBase = row * P.y;
    uint vec4s = P.y >> 2u;
    for (uint i = lane; i < vec4s; i += 64u) {
        float4 wv = asfloat(W.Load4((rowBase + i * 4u) * 4u));
        float4 xv = ActLoad4(i * 16u);
        acc += dot(wv, xv);
    }
    for (uint j = (vec4s << 2u) + lane; j < P.y; j += 64u) {
        float w = asfloat(W.Load((rowBase + j) * 4u));
        float x = ActLoad(j * 4u);
        acc += w * x;
    }
    float sum = GroupSum(acc, lane);
    if (lane == 0u) Act[Q.x + row] = sum;
}
