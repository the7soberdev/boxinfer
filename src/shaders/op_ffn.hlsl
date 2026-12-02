// GPU-authoritative forward -- FFN / elementwise ops.
// MIRRORED-S1: silu_mul/add/split3 are elementwise and unchanged by S1's
// published root causes (#11 conv, #12 IMROPE, #13 Q8_0 32-value block).
// Default-OFF flag only.
// Shared root signature: b0 Params, t0 W, t1 Helpers, u0 Act, u1 State, u2 KV.

ByteAddressBuffer W : register(t0);
StructuredBuffer<float> Helpers : register(t1);
RWStructuredBuffer<float> Act : register(u0);
RWStructuredBuffer<float> State : register(u1);
RWStructuredBuffer<uint> KV : register(u2);

cbuffer Params : register(b0)
{
    uint4 P;
    uint4 Q;
    uint4 R;
    uint4 S;
}

float Silu(float x) { return x / (1.0f + exp(-x)); }

// ------------------------------------------------------------------ split3_main
// P.x=size0, P.y=size1, P.z=size2; R.x=srcOff, R.y=dst0, R.z=dst1, R.w=dst2.
// Split fused GDN conv output into q / k / v contiguous regions.
[numthreads(64,1,1)]
void split3_main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    uint total = P.x + P.y + P.z;
    if (i >= total) return;
    float v = Act[R.x + i];
    if (i < P.x) Act[R.y + i] = v;
    else if (i < P.x + P.y) Act[R.z + (i - P.x)] = v;
    else Act[R.w + (i - P.x - P.y)] = v;
}

// ----------------------------------------------------------------- silu_mul_main
// P.x=n; R.x=gateOff, R.y=upOff, R.z=outOff. out = silu(gate)*up.
[numthreads(64,1,1)]
void silu_mul_main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= P.x) return;
    Act[R.z + i] = Silu(Act[R.x + i]) * Act[R.y + i];
}

// ------------------------------------------------------------------------ add_main
// P.x=n; R.x=aOff, R.y=bOff, R.z=dstOff. dst = a + b (in-place residual).
[numthreads(64,1,1)]
void add_main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= P.x) return;
    Act[R.z + i] = Act[R.x + i] + Act[R.y + i];
}
