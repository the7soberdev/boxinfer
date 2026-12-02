// GPU-authoritative forward -- persistent state / KV reset (C7).
// Uses the SAME graph root signature as all other graph ops:
//   b0 Params (P,Q,R,S), t0 W, t1 Helpers, u0 Act, u1 State, u2 KV.
// No descriptor heap and no ClearUnorderedAccessView* call: the two persistent
// resources are zeroed through root UAV descriptors by a compute dispatch.
// P.x = number of State floats, P.y = number of KV uint words,
// P.z = dispatch group count (<= 65535). Each thread strides by P.z*64 so a
// 17.8M-float State clear never exceeds D3D12's per-dimension group limit.
RWStructuredBuffer<float> State : register(u1);
RWStructuredBuffer<uint> KV : register(u2);

cbuffer Params : register(b0)
{
    uint4 P;
    uint4 Q;
    uint4 R;
    uint4 S;
}

[numthreads(64,1,1)]
void clear_main(uint3 tid : SV_DispatchThreadID)
{
    uint stride = P.z * 64u;
    for (uint i = tid.x; i < P.x; i += stride) State[i] = 0.0f;
    for (uint i = tid.x; i < P.y; i += stride) KV[i] = 0u;
}
