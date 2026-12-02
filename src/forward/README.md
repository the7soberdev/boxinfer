# src/forward — exact 32-layer Qwen3.5 decode

## Files
- `math_ops.h/.cpp` — FP32 reference primitives: RMSNorm (`w` has +1 baked in),
  per-head L2 norm, partial NeoX RoPE (64 dims), Q8_0 quant/dequant,
  Gated DeltaNet recurrence, GQA attention, SiLU FFN.
- `qwen35_forward.h/.cpp` — `Qwen35Forward::DecodeStep()` and the backend
  contract; `RunBuffers` owns GDN FP32 states, conv states and Q8_0 KV cache.

## Single-submission / one-fence contract
`DecodeStep()` performs exactly one `BeginFrame()`, one `FenceBeforeLmHead()`
(after all 32 layers, before `ILmHead::Dispatch`), and one `Submit()`.
The `CpuBackend` reference executes ops immediately; the D3D12 backend must
record every `IComputeBackend` call into one command list, signal the fence
before the lm_head dispatch, and call `ExecuteCommandLists` once.

## Layer map (from GGUF + llama.cpp `qwen35.cpp`)
* 24 GDN layers `(il+1)%4 != 0`: `attn_qkv` → conv(4)+SiLU → L2-norm q/k →
  `beta=sigmoid(proj)`, `gate=softplus(alpha+dt)*ssm_a` → gated delta-net
  recurrence over FP32 `S[32 heads][128][128]` → `rms_norm(o)*silu(z)` →
  `ssm_out` → residual.
* 8 attention layers `blk.3,7,...,31`: gated Q projection, QK-RMSNorm, partial
  NeoX RoPE on 64 dims, GQA 16→4 with Q8_0 KV cache (8192 tokens default),
  `sigmoid(gate)` output gate, `attn_output` → residual.
* Every layer: `attn_norm` → block → residual → `post_attention_norm` →
  SwiGLU FFN (12288) → residual. Final `output_norm` → one fence → lm_head.

## Integration with Subagent 2
1. Implement `IComputeBackend` with D3D12 command-list recording.
2. Implement `ILmHead::Dispatch` using `ArenaPlan::lmHead*` from `src/model`.
3. Provide an `IWeightProvider` that exposes dequantized FP32 weights by GGUF
   tensor name (or bind GPU views directly inside your backend).
4. Call `Qwen35Forward::DecodeStep(token,pos,seqLen,backend,lmHead,logits,weights)`.
   `DecodeResult.ok` enforces 24 GDN + 8 attention + 1 fence + 1 submission.

## D3D12 backend (`d3d12_backend.h/.cpp`)
`D3D12ComputeBackend` implements `IComputeBackend` on Windows with a
`D3D_FEATURE_LEVEL_11_0` device. `Initialize()` loads the verified
`*_full.cso` kernels directly (no pipeline library / cached blob), `BindModel()`
creates DEFAULT-heap buffers for all 32 layer tensors, and each decode step
records one command list, one fence-before-lm_head and one
`ExecuteCommandLists`. Readback uses a READBACK heap with ranged `Map`.
`MatVec` dispatches the fixed-shape 4096x12288 FFN-down GEMVs on GPU and keeps
a CPU shadow for dependent ops; `parityMismatches()` reports GPU/shadow
disagreement after the fence. Non-GEMV ops remain portable FP32 reference.
On Linux `gpuAvailable()` is false and the class is the CPU reference.

## Honest limitations
* No numeric parity has been measured (exact GGUF unavailable — see
  `tools/parity/README.md`). The op sequence and primitives are unit-tested;
  bit-exact agreement with llama.cpp is **not** claimed.
* Per-head QK RMSNorm and the attention output gate are currently computed
  host-side in `DecodeStep`; move them into D3D12 dispatches when integrating.
* YaRN's `beta_fast/beta_slow/attn_factor` correction is not applied — only
  NTK-aware base scaling. Must be parity-checked before long-context use.
