// GPU-authoritative forward -- Gated DeltaNet ops.
// MIRRORED-S1: conv_silu_main now follows S1 defect #11 (02-Parity-Diff-Log):
// output uses the PRE-update state plus x*w[k-1]; state advances only AFTER
// the output is computed, never reading the old OOB slot k-1. gdn_step_main
// (exp(gate), 1/sqrt(headDim), h % nKHeads) and gdn_params_main (sigmoid,
// softplus(alpha+dt)*ssm_a) were VERIFIED by S1 (defect #4) and unchanged.
// Shared root signature: b0 Params, t0 W, t1 Helpers, u0 Act, u1 State, u2 KV.
// All state is persistent across decode steps (State UAV is never reset).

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
float Softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

// ------------------------------------------------------------- conv_silu_main
// P.x=convDim, P.y=k; R.x=layer, R.y=convInOff, R.z=convOutOff,
// R.w=stateConvBase (per-layer stride convDim*k); Q.x=helperConvBase.
// Depthwise causal conv + SiLU. MIRRORED-S1 defect #11: llama.cpp feeds
// ggml_ssm_conv the window [state[0..k-2], x], so w[k-1] multiplies x. The
// recurrence state advances only after out is computed. MIRRORED-S1: the
// helper tensor is CHANNEL-MAJOR w[d*k+t] (GGUF dims [k,conv_dim]), not
// tap-major; the old Helpers[wt + t*dim] indexing mixed channels/taps.
// The conv STATE is also CHANNEL-MAJOR: state[d*(k-1)+t] within each layer.
// Layer stride stays k*dim (allocation unchanged); only the within-layer
// slot mapping changes from tap-major to channel-major.
[numthreads(64,1,1)]
void conv_silu_main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= P.x) return;
    uint k = P.y;
    uint dim = P.x;
    if (k == 0u || dim == 0u) return;      // guard k-2 underflow / empty loop
    uint st = R.w + R.x * k * dim;         // per-layer base (stride k*dim kept)
    uint wt = Q.x + R.x * k * dim;         // channel-major weight w[i*k + t]
    uint sc = i * (k - 1u);                // channel-major state slot index
    float acc = 0.0f;
    if (k < 2u) {
        acc = Act[R.y + i] * Helpers[wt + i * k];
    } else {
        // PRE-update state: t = 0..k-2 at state[i*(k-1)+t]. Slot k-1 unused.
        for (uint t = 0u; t + 1u < k; ++t)
            acc += State[st + sc + t] * Helpers[wt + i * k + t];
        // Current token supplies the final coefficient.
        acc += Act[R.y + i] * Helpers[wt + i * k + (k - 1u)];
    }
    Act[R.z + i] = Silu(acc);
    if (k >= 2u) {
        // Advance to [old slots 1..k-2, x] within this channel's state.
        for (uint t = 0u; t + 2u < k; ++t)
            State[st + sc + t] = State[st + sc + t + 1u];
        State[st + sc + (k - 2u)] = Act[R.y + i];
    }
}

// -------------------------------------------------------------- gdn_params_main
// P.x=nVHeads; Q.x=helperDtBase, Q.y=helperABase;
// R.x=betaOff, R.y=alphaOff; R.w=layer. In-place sigmoid / softplus*aDecay.
[numthreads(64,1,1)]
void gdn_params_main(uint3 tid : SV_DispatchThreadID)
{
    uint h = tid.x;
    if (h >= P.x) return;
    uint layer = R.w;
    float dt = Helpers[Q.x + layer * P.x + h];
    float a = Helpers[Q.y + layer * P.x + h];
    Act[R.x + h] = 1.0f / (1.0f + exp(-Act[R.x + h]));
    Act[R.y + h] = Softplus(Act[R.y + h] + dt) * a;
}

// ----------------------------------------------------------------- gdn_step_main
// P.x=nKHeads, P.y=nVHeads, P.z=headDim, P.w=layer;
// R.x=qhOff, R.y=khOff, R.z=vhOff, R.w=gateOff(z);
// S.x=alphaOff, S.y=betaOff, S.z=helperNormBase, S.w=gdnOutOff;
// Q.x=stateSBase (per-layer stride nVHeads*headDim*headDim), Q.y=epsilon bits.
// One wave per V head; each lane owns two state rows. MIRRORED-S1 math with
// float accumulators and groupshared staging (no per-thread float[128], no
// emulated double loops -- both are resource-heavy enough to hang the GPU).
// MIRRORED-S1 (transpose fix): i is the KEY index, j the VALUE index:
// sk[j]=sum_i (g*S[i][j])*k[i]; d[j]=b*(v[j]-sk[j]);
// S[i][j]=g*S[i][j]+k[i]*d[j]; o[j]=sum_i S_new[i][j]*q[i]*qScale.
groupshared float s_k[128], s_q[128], s_v[128], s_z[128], s_norm[128],
                s_sk[128], s_d[128], s_o[128];

[numthreads(64,1,1)]
void gdn_step_main(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID)
{
    uint vh = gid.x;
    uint lane = tid.x % 64u;
    uint nkh = P.x, hd = P.z;
    if (nkh == 0u || vh >= P.y || hd == 0u) return;
    uint khHead = vh % nkh;
    uint mat = hd * hd;
    uint sBase = Q.x + P.w * P.y * mat + vh * mat;
    uint vo = vh * hd;
    float qScale = 1.0f / sqrt((float)hd);
    float eps = asfloat(Q.y);

    // Single load phase: k/q/v/z/normW into groupshared, one barrier.
    for (uint i = lane; i < hd; i += 64u) {
        s_k[i]    = Act[R.y + khHead * hd + i];
        s_q[i]    = Act[R.x + khHead * hd + i];
        s_v[i]    = Act[R.z + vo + i];
        s_z[i]    = Act[R.w + vo + i];
        s_norm[i] = Helpers[S.z + P.w * hd + i];
    }
    GroupMemoryBarrierWithGroupSync();

    float g = exp(Act[S.x + vh]);
    float b = Act[S.y + vh];
    // Phase 1: one lane per VALUE index j (two per lane for hd=128). Compute
    // sk[j] from the PRE-update state; d[j] needs sk before any state write.
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint j = lane + pass * 64u;
        if (j >= hd) continue;
        float sk = 0.0f;
        for (uint i = 0u; i < hd; ++i)
            sk += (g * State[sBase + i * hd + j]) * s_k[i];
        s_sk[j] = sk;
        s_d[j] = b * (s_v[j] - sk);
    }
    GroupMemoryBarrierWithGroupSync(); // all sk/d complete before state writes

    // Phase 2: each lane writes ONLY its own value column j across all key
    // rows i, and accumulates o[j] from the NEW state. No lane cross-talk.
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint j = lane + pass * 64u;
        if (j >= hd) continue;
        float dj = s_d[j];
        float oj = 0.0f;
        for (uint i = 0u; i < hd; ++i) {
            uint a = sBase + i * hd + j;
            float nv = g * State[a] + s_k[i] * dj;
            State[a] = nv;
            oj += nv * s_q[i];
        }
        s_o[j] = oj * qScale;
    }
    GroupMemoryBarrierWithGroupSync(); // all o[j] complete before RMS norm

    float ss = 0.0f;
    for (uint j = 0u; j < hd; ++j) { float o = s_o[j]; ss += o * o; }
    float inv = 1.0f / sqrt(ss / (float)hd + eps);
    for (uint j = lane; j < hd; j += 64u)
        Act[S.w + vo + j] = s_o[j] * inv * s_norm[j] * Silu(s_z[j]);
}
