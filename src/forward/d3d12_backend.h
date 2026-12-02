// Real D3D12 compute backend for the Qwen3.5 decode op stream.
//
// Windows/Xbox: creates the device at D3D_FEATURE_LEVEL_11_0 (higher levels
// fail with 0x887A0004 on the target), loads the VERIFIED full-CU quant CSOs
// (src/shaders/{q3k,q4k,q5k,q6k,q8_0,f32}_full.cso), keeps all weights in one
// CPU-visible UMA L0 heap, and issues exactly ONE ExecuteCommandLists and ONE
// CPU fence wait per decode step. No CreatePipelineLibrary / GetCachedBlob.
//
// Phase 1 change (248-fence stall elimination):
//   MatVec() no longer flushes. It computes the CPU-reference result into y
//   (the forward op stream is sequential and CPU-authoritative in
//   qwen35_forward.cpp, which is owned by another agent) AND records one GPU
//   dispatch into the single command list. No Close/Execute/Wait/Map happens
//   inside MatVec. Submit() emits one bulk outBuf->rbBuf copy after a single
//   UAV->COPY_SOURCE barrier, executes the list once, waits once, then checks
//   every recorded slot against the CPU shadow. Result:
//       commandListsPerToken == 1, fenceWaitsPerToken == 1.
//
// Non-Windows: Initialize() returns false; the same class degrades to the
// portable CPU reference so local tests can exercise the full op stream.
// This is NOT a claim of local D3D12 execution.
#pragma once
#include "qwen35_forward.h"
#include "../model/gguf.h"
#include "../model/xmoe.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xllm {

// D3D12 root CBV descriptors must point to a GPU address aligned to 256 B
// (debug-layer validation). Every per-dispatch Params block therefore lives
// in its own 256-B slot of the upload buffer; the HLSL cbuffer layout stays
// `uint4 P,Q,R,S` (64 B) and simply occupies the first 64 B of the slot.
static constexpr uint32_t PARAM_SLOT_STRIDE = 256u;
static_assert(PARAM_SLOT_STRIDE % 256u == 0,
              "D3D12 root CBV addresses must be 256-byte aligned");

struct D3D12BackendConfig {
    std::string shaderDir = "shaders";  // directory holding *_full.cso files
    bool useGpuGemv = true;             // record FFN GEMVs into the step's list
    uint32_t maxGpuGemvsPerStep = 256;  // 248 projections per decode step

    // Locked-safe default: CPU-visible L0 WRITE_BACK heap (UMA). A literal
    // D3D12_HEAP_TYPE_DEFAULT cannot back the CPU-authoritative reference ops
    // without a banned duplicate mirror (see 01-Dead-Ends.md #16/#17), so it
    // is exposed here only as an on-target A/B probe; BindModel rejects it
    // with an explicit reason rather than silently breaking parity.
    enum class WeightHeap { CustomL0WriteBack, DefaultHeapL0 };
    WeightHeap weightHeap = WeightHeap::CustomL0WriteBack;

    // Probe only: pad the Q3_K block stride 110 -> 112 in the GPU shader.
    // Defaults OFF: the CPU dequantizer and the arena use packed 110 B blocks.
    bool usePaddedQ3K = false;

    // Batch the four small GDN projections that share one x pointer
    // (attn_qkv | attn_gate | ssm_beta | ssm_alpha) into one x upload plus four
    // dispatches in the same command list. CPU results remain authoritative.
    bool fuseSmallProjections = true;

    // GPU-AUTHORITATIVE FORWARD (default OFF).
    // false (locked default): the existing CPU-reference op stream stays
    //   byte-identical; GPU GEMVs remain parity shadows only.
    // true: BindModel additionally allocates the persistent Act/State/KV/
    //   Helpers/FinalRb buffers and DecodeStepGpu records the whole 32-layer
    //   op stream into ONE command list with ONE fence wait. Requires
    //   SetModelConfig(c) before BindModel. On-target only; local tests use
    //   the portable CPU reference.
    bool gpuAuthoritative = false;
};

// Result of one GPU-authoritative decode step. Guarded identically to the
// definition Subagent 1 added to qwen35_forward.h, so either include order
// compiles and neither header redefines the type.
#ifndef XLLM_GPU_STEP_RESULT_DEFINED
#define XLLM_GPU_STEP_RESULT_DEFINED
struct GpuStepResult {
    bool ok = false;
    uint32_t dispatches = 0, barriers = 0, matvecs = 0;
    std::string error;
};
#endif

struct WeightView {
    const uint8_t* cpu = nullptr;   // CPU-visible L0 address (Windows UMA)
    uint64_t gva = 0;               // GPU virtual address of the same bytes
    uint64_t bytes = 0;
    GgufType type = GgufType::UNKNOWN;
    uint32_t rows = 0, cols = 0;
};

class D3D12ComputeBackend : public IComputeBackend {
public:
    D3D12ComputeBackend();
    ~D3D12ComputeBackend();

    bool Initialize(const D3D12BackendConfig& cfg, std::string& err);
    // Creates the resident weight heap, loads CSOs, and caches GGUF-mapped
    // bytes for the portable reference ops. No reads occur after this call.
    bool BindModel(const GgufFile& gguf, const ArenaPlan& plan, std::string& err);
    // Slot B (.xmoe) bind: streams skeleton GPU weights into HEAP_TYPE_DEFAULT,
    // initializes the two-size-class HEAP_TYPE_DEFAULT ExpertCache + NO_BUFFERING
    // ExpertIoPool, and keeps token_embd/output in CPU RAM.
    bool BindXmoeModel(const slotb::XmoeFile& xmoe, const ArenaPlan& plan, std::string& err,
                       uint32_t smallCacheSlots = 900, uint32_t largeCacheSlots = 225);
    void SetCpuEmbedSource(const uint8_t* ptr, uint64_t bytes, GgufType type);
    void ShutdownMoe();

    // Non-null only on Windows after BindModel: CPU-visible view of a weight
    // that is simultaneously resident in the GPU-addressable heap.
    bool GetWeightView(const char* name, WeightView& out) const;

    bool gpuAvailable() const;
    uint64_t residentWeightBytes() const;
    uint32_t residentWeightCount() const;
    uint32_t submissions() const;
    uint32_t gpuGemvDispatches() const;
    uint32_t parityMismatches() const;
    std::string lastError() const;

    // ---- Phase 1 telemetry (exact field names requested by the orchestrator)
    uint64_t fenceWaitsPerToken() const;      // -> JSON "fenceWaitsPerToken"
    uint64_t commandListsPerToken() const;    // -> JSON "commandListsPerToken"
    uint64_t dxgiLocalBytes() const;          // -> JSON "dxgi_local_bytes"
    uint64_t gpuScratchBytes() const;         // xBuf + outBuf + rbBuf + paramBuf (compact)
    uint64_t fenceWaitsTotal() const;
    uint64_t commandListsTotal() const;
    uint32_t matVecsPerToken() const;
    uint32_t projectionFusionGroupsPerToken() const;
    uint32_t gpuGemvDispatchesPerToken() const;
    double bindMs() const;
    const char* weightHeapName() const;

    // Locked DXGI local ceiling incl. GPU scratch (3.90 GiB safe value within
    // Xbox Series X Dev Mode budget). Parent uses this guard before reserving
    // any additional GPU buffer such as a 50/50 lm_head.
    static constexpr uint64_t kDxgiLocalCeilingBytes = 4187593113ull; // floor(3.90 * 2^30)
    // Hard verifier cap: never let the projected GPU graph exceed 3.95 GiB.
    static constexpr uint64_t kDxgiVerifierCapBytes = 4241280204ull;   // floor(3.95 * 2^30)
    bool canReserveGpuBytes(uint64_t extraBytes) const;

    // GPU graph (approved blueprint, M2-M5). Subagent 1 has landed the
    // matching virtuals in qwen35_forward.h with safe defaults; `override`
    // here is a compile-time guarantee that every signature matches.
    void SetModelConfig(const ModelConfig& c);
    // Zero persistent GDN state + KV cache with ONE command-list submission
    // and ONE fence wait. Safe outside a frame; no-op when the graph is off
    // or the resources were never created (S5 calls this at Generate start
    // and before/after Step0Logits).
    void ResetGraphState();
    bool gpuAuthoritative() const override;
    bool DecodeStepGpu(uint32_t token, uint32_t pos, uint32_t seqLen,
                       ILmHead* lmHead, float* logits, GpuStepResult* result) override;
    const float* finalHidden() const override;        // [n_embd] FP32 after readback
    uint32_t gpuDispatchesPerToken() const override;
    uint32_t uavBarriersPerToken() const override;
    uint64_t readbackBytesPerToken() const override;
    // Prompt-boundary state snapshot/restore (P1-G4-CACHE, GPU-authoritative
    // only). Full graphState (GDN S + conv) plus ONLY the first `tokenCount`
    // KV tokens per layer/head of graphKv are copied into CPU-only vectors via
    // transient READBACK/UPLOAD resources with their own fence wait. No full
    // 8192-token KV mirror, no persistent GPU allocation, no change to
    // dxgi_local_bytes or per-token telemetry. Layout guard rejects a snapshot
    // captured under a different graph layout.
    bool SnapshotGraphState(GraphStateSnapshot& snap, uint32_t tokenCount) override;
    bool RestoreGraphState(const GraphStateSnapshot& snap) override;
    // Budget telemetry (exact verifier field names).
    uint64_t dxgiBudgetBytes() const;                 // adapter local budget / locked ceiling
    uint64_t dxgiCurrentUsageBytes() const;           // adapter local usage / projected total
    std::string stepTimingJson() const;               // last token CPU/GPU timing split

    // Slot B MoE telemetry & host/CPU expert fetcher.
    double nvmeMbs() const;
    double expertCacheHitPct() const;
    uint64_t expertCacheHits() const;
    uint64_t expertCacheMisses() const;
    uint64_t expertCacheEvictions() const;
    uint64_t expertCacheMissedBytes() const;
    bool nvmeUnbuffered() const;
    void ResetMoeStepTelemetry();
    slotb::XmoeFile* boundXmoe() const;
    IMoeExpertSource* moeCpuSource();

    // Phase 2B lossless cached_self speculative decoding GPU primitives.
    uint32_t maxVerifyBatch() const;
    bool SnapshotSpecState(uint32_t slotIdx);
    bool RestoreSpecState(uint32_t slotIdx);
    bool PrepareDraftCacheMap();
    bool DraftStepGpu(uint32_t token, uint32_t pos, uint32_t seqLen, float* outFinalHidden);
    bool VerifyBatchGpu(const uint32_t* tokens, uint32_t count, uint32_t startPos,
                        std::vector<float>& outFinalHiddens, GpuStepResult* result);

    // IComputeBackend (one BeginFrame / FenceBeforeLmHead / Submit per step).
    void BeginFrame() override;
    void Embed(uint32_t token, float* out, uint32_t n) override;
    void MatVec(const char* weight, const float* x, float* y, uint32_t n, uint32_t m) override;
    void RmsNorm(const char* weight, const float* x, float* y, uint32_t n, float eps) override;
    void Add(const float* a, const float* b, float* y, uint32_t n) override;
    void SiluMul(const float* gate, const float* up, float* y, uint32_t n) override;
    void L2NormHeads(const float* x, float* y, uint32_t nh, uint32_t hd, float eps) override;
    void RopePartialNeox(const float* x, float* y, uint32_t nh, uint32_t hd,
                         uint32_t nrot, uint32_t pos, float base, float scale) override;
    void GdnStep(const float* q, const float* k, const float* v, const float* z,
                 const float* gate, const float* beta, const float* normW, float* S,
                 float* out, uint32_t nkh, uint32_t nvh, uint32_t hd, float eps) override;
    void AttentionStep(const float* q, const uint8_t* kc, const uint8_t* vc,
                       uint32_t nqh, uint32_t nkvh, uint32_t hd, uint32_t seq,
                       uint32_t cacheSeq, float scale, float* out) override;
    void SigmoidInPlace(float* x, uint32_t n) override;
    void SoftplusBiasScale(float* x, const float* bias, const float* scale, uint32_t n) override;
    void Conv1dDepthwise(const float* x, const float* w, float* state, float* out,
                         uint32_t k, uint32_t dim) override;
    void QuantizeQ8_0(const float* x, uint8_t* blocks, uint32_t n) override;
    void FenceBeforeLmHead() override;
    bool Submit() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace xllm
