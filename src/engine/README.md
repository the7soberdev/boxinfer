# src/engine — parent integration bridge

## Public API (exact, no extra overloads)
```cpp
namespace xbox::llm::engine {
class EngineBridge {
public:
    static EngineBridge& Instance();
    bool LoadModel(const std::string& path, std::string* err);
    void UnloadModel();
    bool Generate(const std::string& prompt, int maxTokens,
                  std::string* out, std::string* err);
    std::string HealthJson();
    std::string ModelsJson();
};
}
```
Header: `src/engine/engine_bridge.h` (dependency-free except `<string>`, PIMPL).

## LoadModel sequence
1. `GgufFile::Open` → `ModelConfig::FromGguf` → `BpeTokenizer::Load`.
2. `StaticArena::BuildPlan`: `blk.32.*` and `*.nextn.*` are strictly excluded;
   32 real layers only. **Truncation guard**: if the mapped file is shorter than
   the highest tensor end offset, LoadModel fails early (the local 16 MiB header
   is rejected this way instead of allocating 700 MB).
3. `StaticArena::AllocateCpu` (`VirtualAllocFromApp` on Xbox) + embedding copy.
4. `D3D12ComputeBackend::Initialize` (`D3D_FEATURE_LEVEL_11_0`) + `BindModel`:
   all layer weights live in `D3D12_HEAP_TYPE_DEFAULT`.
5. Tied `output.weight` / embedding is dequantized and re-quantized to canonical
   **Q6_K** blocks; `lmhead::avx2::Dispatch` runs the full 248,320-row matvec on
   **CPU** (6 threads). No lm_head buffer is created in the GPU DEFAULT heap —
   respects the measured 4.00 GiB ceiling.
6. `Qwen35Forward` owns the 8192-token Q8_0 KV cache and FP32 DeltaNet states.

`UnloadModel()` tears down in dependency order, zeroes the Q6_K buffer, frees
the CPU arena, KV/DeltaNet state and unmaps the GGUF. Idempotent.

## Generate
Chat-tokenizes via `BpeTokenizer::EncodeChat("", prompt, true)`, prefills every
prompt token, then samples with `ConstrainedJsonSampler::argmax()` (JSON tool
mode masks logits with `constrainLogits()` when the prompt asks for a tool
call), stops on EOS / `<|im_end|>` / `</think>`, and decodes tokens to UTF-8.
8192-token KV cache guard returns an error rather than overrunning.

## Parent build integration (parent-owned `src/Engine.vcxproj`)
Add these existing files to the project (I did NOT edit the vcxproj):
```
engine\engine_bridge.cpp
forward\d3d12_backend.cpp
```
plus includes `engine\engine_bridge.h`, `forward\d3d12_backend.h`.
The other dependencies (model, tokenizer, forward/math_ops, qwen35_forward,
lmhead_avx2, sampler) are already in the vcxproj. Deploy the verified CSOs
`src/shaders/{q3k,q4k,q5k,q6k,q8_0,f32}_full.cso` into a `shaders/` directory
next to the running app; `D3D12BackendConfig::shaderDir` defaults to `"shaders"`.

## D3D12 contract / constraints
- Device created with `D3D_FEATURE_LEVEL_11_0` only (higher levels fail with
  `0x887A0004` on the target).
- Exactly one `BeginFrame()`, one `FenceBeforeLmHead()` and one
  `ExecuteCommandLists()` per decode step. No `CreatePipelineLibrary` /
  `GetCachedBlob`. Result readback uses a READBACK heap with ranged `Map`.
- The verified full-CU kernels are fixed-shape (4096 rows x 12288 inputs), so
  they are dispatched for the 32 FFN-down GEMVs; all other ops use the
  portable FP32 reference. GPU GEMV outputs are parity-checked against the CPU
  shadow after the single fence (`parityMismatches()`), and the CPU shadow is
  authoritative for dependent ops until on-target parity is signed off.
- On non-Windows, `Initialize()` reports `gpuAvailable()==false` and the class
  degrades to the CPU reference. No local D3D12 execution is claimed.

## Local verification (Linux, no D3D12)
`make -C tests/engine`: 19/19 PASS. `make -C tests/model`: 37+24+19 PASS.
The test host exposes SSE4.2 but **not AVX2**, so `lmhead_avx2.cpp` compiles to
its scalar fallback locally; the measured 24.51 ms AVX2 full-vocab result was
obtained by the parent on the Series X and is not re-claimed here.

## Known constraints for the real model
The 16 MiB header available locally is Q5_K (~5.12 GiB of layer weights) and
would exceed the measured 4.00 GiB DEFAULT ceiling; the parent's Q3_K_S model
(~3.264 GiB of layers) is the intended target. `LoadModel` will fail cleanly if
a DEFAULT allocation exceeds device memory. The tied embedding is converted to
Q6_K on CPU (~834 MB); no lm_head buffer is allocated on the GPU.

## Status
2.3 / Slot B remain on HOLD — no GPU lm_head split, no deploy, no push.
