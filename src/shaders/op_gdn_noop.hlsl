// Diagnostic no-op replacement for gdn_step_main (kGdnStepNoop toggle).
// Keeps the exact root signature and thread geometry so the ONLY difference
// from GDN_STEP is the shader body. No memory is touched.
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

[numthreads(64,1,1)]
void noop_main(uint3 tid : SV_DispatchThreadID)
{
    // Intentionally empty: no Act / State / KV reads or writes.
}
