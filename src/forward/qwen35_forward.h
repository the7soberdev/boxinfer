// Qwen3.5 32-layer decoder: one D3D12 command-list submission per decode step.
//
// Backend contract for Subagent 2 (D3D12):
//   * BeginFrame() resets/records ONE command list for the whole step.
//   * Every op below enqueues dispatches into that list, no CPU sync.
//   * FenceBeforeLmHead() inserts a fence SIGNAL after all layer work; the
//     lm_head dispatch must wait on that fence (one fence per decode step).
//   * Submit() calls ExecuteCommandLists exactly once and presents the fence.
// The CPU reference backend runs the same op stream immediately for tests.
#pragma once
#include "../model/model_config.h"
#include "../model/gguf_arena.h"  // ILmHead
#include "math_ops.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace xllm {

// Supplies FP32 dequantized named weights. Subagent 2 may instead bind GPU
// buffer views; the CPU backend uses this interface directly.
class IWeightProvider {
public:
    virtual ~IWeightProvider() {}
    // data must be row-major [rows][cols]; rows/cols are logical element counts.
    virtual bool Get(const char* name, const float*& data, uint32_t& rows, uint32_t& cols) = 0;

    // Type-aware overload. Kept as a SEPARATE virtual with a default body so
    // existing 4-argument implementers (tests, engine bridge) still override
    // the pure virtual above and compile unchanged. Providers that know the
    // GGUF tensor type should override this overload as well; otherwise the
    // fallback below is used.
    static constexpr uint32_t kDefaultMatVecType = 11; // Q3_K (ggml b10964)
    virtual bool Get(const char* name, const float*& data, uint32_t& rows, uint32_t& cols,
                     uint32_t* type)
    {
        if (type) *type = kDefaultMatVecType;
        return Get(name, data, rows, cols);
    }

    // Optional raw GGUF block bytes for the EXACT ggml integer matvec. The
    // default returns nullptr, so existing 4-arg implementers are unaffected;
    // providers that expose resident weights should override this with the
    // GGUF type and the per-row byte stride.
    virtual const uint8_t* GetRaw(const char* name, uint32_t* type, uint32_t* rowBytes) {
        (void)name;
        if (type) *type = 0;
        if (rowBytes) *rowBytes = 0;
        return nullptr;
    }
};

struct RunBuffers {
    std::vector<float> hidden;       // [n_embd]
    std::vector<float> normed;       // [n_embd]
    std::vector<float> qkv;          // [max(qkv dims)]
    std::vector<float> gate;         // [value_dim] GDN z or attention gate
    std::vector<float> qh, kh, vh;   // per-head projections
    std::vector<float> gdnOut;       // [value_dim]
    std::vector<float> attnOut;      // [n_embd]
    std::vector<float> ffnGate, ffnUp, ffnDown;
    std::vector<float> moeLogits, moeAccum, moeExpOut, moeShOut;
    std::vector<float> beta, alphaGate;
    std::vector<float> convIn, convOut;
    std::vector<float> gdnState;     // [n_layer][nVHeads][128][128] FP32
    std::vector<float> convState;    // [n_layer][conv_kernel-1][convDim] FP32
    std::vector<uint8_t> kCache, vCache; // Q8_0 blocks, attention layers only

    bool Init(const ModelConfig& c, uint32_t maxSeq);
    size_t bytes() const;
};

// Packed recurrent-only state layout derived from ModelConfig. Qwen35 Slot A
// has 32 decoder layers but only 24 recurrent ones (isRecurrent(i) is false for
// every 4th layer). The GDN S matrix and conv taps of non-recurrent layers are
// never read by any op, so a snapshot stores ONLY the recurrent layers, packed
// in increasing original-layer order. Restore writes each packed slice back to
// its ORIGINAL layer offset, leaving attention-layer slices untouched.
//
// `convTaps` is the number of stored taps per channel: conv_kernel-1 on the CPU
// (RunBuffers::convState is channel-major [layer][dim][k-1]), and conv_kernel
// on the GPU (op_gdn.hlsl keeps a k-slot stride per layer; slot k-1 is unused).
struct RecurrentStateLayout {
    uint32_t layers = 0;            // total decoder layers in the config
    uint32_t recurrent = 0;         // count of i where cfg.isRecurrent(i)
    uint32_t gdnPerLayer = 0;       // floats of GDN S state per recurrent layer
    uint32_t convPerLayer = 0;      // floats of conv taps per recurrent layer
    uint64_t gdnFloats = 0;         // recurrent * gdnPerLayer
    uint64_t convFloats = 0;        // recurrent * convPerLayer

    explicit RecurrentStateLayout(const ModelConfig& c, uint32_t convTaps) {
        layers = c.n_layer;
        if (convTaps == 0) convTaps = c.conv_kernel ? c.conv_kernel - 1u : 0u;
        for (uint32_t i = 0; i < layers; ++i) if (c.isRecurrent(i)) ++recurrent;
        const uint64_t gdn = (uint64_t)c.gdnVHeads() * c.gdnHeadDim() * c.gdnHeadDim();
        const uint64_t conv = (uint64_t)convTaps *
                              ((uint64_t)c.gdnKeyDim() * 2u + c.gdnValueDim());
        gdnPerLayer = gdn > 0xFFFFFFFFull ? 0u : (uint32_t)gdn;
        convPerLayer = conv > 0xFFFFFFFFull ? 0u : (uint32_t)conv;
        gdnFloats = (uint64_t)recurrent * gdnPerLayer;
        convFloats = (uint64_t)recurrent * convPerLayer;
    }
    uint64_t bytes() const noexcept { return (gdnFloats + convFloats) * sizeof(float); }
};

// One CPU-only snapshot of the prompt-boundary recurrent / KV state. It lets a
// growing chat prompt resume from the previously prefilled boundary instead of
// replaying every token (P1-G4-CACHE). No GPU memory is retained: on the
// GPU-authoritative path the backend copies its persistent DEFAULT buffers
// here through transient READBACK/UPLOAD resources, then releases them.
//
// COMPACT (both backends): the fixed-size recurrent state is stored ONLY for
// layers where ModelConfig::isRecurrent(i), packed in layer order; the attention
// KV cache is stored ONLY for the first `tokenCount` tokens. The CPU KV layout
// is [layer][kvHead][maxSeq][kvTokenBytes] (K region, then V region); the GPU
// graphKv layout is head-interleaved [layer][head][2*maxSeq][kvTokenBytes].
// Each backend validates its own layout on restore. Positions >= tokenCount
// are left untouched: attention reads only t < seqLen and delta prefill
// overwrites them before any later read.
struct GraphStateSnapshot {
    // Packed recurrent state (required; independent of sequence length).
    // Layout: [recurrentLayer][gdnPerLayer] then [recurrentLayer][convPerLayer].
    std::vector<float> gdnState;
    std::vector<float> convState;
    // Compact KV prefix: [attnLayer][kvHead][tokenCount][kvTokenBytes] Q8_0
    // bytes, K and V in separate vectors. Shared by the CPU and GPU paths.
    std::vector<uint8_t> kPrefix;
    std::vector<uint8_t> vPrefix;
    uint32_t tokenCount = 0;     // exact prompt length at capture
    uint32_t kvHeads = 0;        // KV layout descriptor: validated on restore
    uint32_t kvTokenBytes = 0;
    uint32_t attnLayers = 0;
    uint64_t kvFullBytes = 0;    // full per-cache size in the source layout
    // Recurrent-state layout descriptor: validated on restore so a snapshot
    // from a different config / stride can never replay onto wrong offsets.
    uint32_t totalLayers = 0;
    uint32_t recurrentLayers = 0;
    uint32_t gdnFloatsPerLayer = 0;
    uint32_t convFloatsPerLayer = 0;
    bool valid = false;

    GraphStateSnapshot() = default;
    GraphStateSnapshot(GraphStateSnapshot&&) = default;
    GraphStateSnapshot(const GraphStateSnapshot&) = delete;
    GraphStateSnapshot& operator=(const GraphStateSnapshot&) = delete;
    GraphStateSnapshot& operator=(GraphStateSnapshot&& o) noexcept {
        if (this != &o) {
            reset();                       // secure-zero the previous snapshot
            gdnState = std::move(o.gdnState);
            convState = std::move(o.convState);
            kPrefix = std::move(o.kPrefix);
            vPrefix = std::move(o.vPrefix);
            tokenCount = o.tokenCount;
            kvHeads = o.kvHeads;
            kvTokenBytes = o.kvTokenBytes;
            attnLayers = o.attnLayers;
            kvFullBytes = o.kvFullBytes;
            totalLayers = o.totalLayers;
            recurrentLayers = o.recurrentLayers;
            gdnFloatsPerLayer = o.gdnFloatsPerLayer;
            convFloatsPerLayer = o.convFloatsPerLayer;
            valid = o.valid;
            o.valid = false;
        }
        return *this;
    }
    ~GraphStateSnapshot() { reset(); }

    // Secure-zero every secret-bearing buffer before releasing it.
    void reset() noexcept {
        std::fill(gdnState.begin(), gdnState.end(), 0.0f);
        std::fill(convState.begin(), convState.end(), 0.0f);
        std::fill(kPrefix.begin(), kPrefix.end(), 0);
        std::fill(vPrefix.begin(), vPrefix.end(), 0);
        std::vector<float>().swap(gdnState);
        std::vector<float>().swap(convState);
        std::vector<uint8_t>().swap(kPrefix);
        std::vector<uint8_t>().swap(vPrefix);
        tokenCount = kvHeads = kvTokenBytes = attnLayers = 0;
        kvFullBytes = 0;
        totalLayers = recurrentLayers = gdnFloatsPerLayer = convFloatsPerLayer = 0;
        valid = false;
    }
    // True total CPU bytes held by this snapshot (compact by construction).
    size_t bytes() const noexcept {
        return gdnState.size() * sizeof(float) + convState.size() * sizeof(float) +
               kPrefix.size() + vPrefix.size();
    }
};

// Telemetry payload for a GPU-authoritative decode step. Counters are
// per-token and are filled by the backend that overrides DecodeStepGpu().
// Defaults stay zero so CPU/reference paths need no edits.
// The guard matches the compatibility block in d3d12_backend.h so the two
// headers do not define the type twice when included in either order.
#ifndef XLLM_GPU_STEP_RESULT_DEFINED
#define XLLM_GPU_STEP_RESULT_DEFINED
struct GpuStepResult {
    bool ok = false;
    uint32_t dispatches = 0, barriers = 0, matvecs = 0;
    std::string error;
};
#endif

class IComputeBackend {
public:
    virtual ~IComputeBackend() {}
    virtual void BeginFrame() = 0;
    virtual void Embed(uint32_t token, float* out, uint32_t n) = 0;
    virtual void MatVec(const char* weight, const float* x, float* y, uint32_t n, uint32_t m) = 0;
    virtual void RmsNorm(const char* weight, const float* x, float* y, uint32_t n, float eps) = 0;
    virtual void Add(const float* a, const float* b, float* y, uint32_t n) = 0;
    virtual void SiluMul(const float* gate, const float* up, float* y, uint32_t n) = 0;
    virtual void L2NormHeads(const float* x, float* y, uint32_t nh, uint32_t hd, float eps) = 0;
    virtual void RopePartialNeox(const float* x, float* y, uint32_t nh, uint32_t hd,
                                 uint32_t nrot, uint32_t pos, float base, float scale) = 0;
    virtual void GdnStep(const float* q, const float* k, const float* v, const float* z,
                         const float* gate, const float* beta, const float* normW, float* S,
                         float* out, uint32_t nkh, uint32_t nvh, uint32_t hd, float eps) = 0;
    virtual void AttentionStep(const float* q, const uint8_t* kc, const uint8_t* vc,
                               uint32_t nqh, uint32_t nkvh, uint32_t hd, uint32_t seq,
                               uint32_t cacheSeq, float scale, float* out) = 0;
    virtual void SigmoidInPlace(float* x, uint32_t n) = 0;
    virtual void SoftplusBiasScale(float* x, const float* bias, const float* scale, uint32_t n) = 0;
    virtual void Conv1dDepthwise(const float* x, const float* w, float* state, float* out,
                                 uint32_t k, uint32_t dim) = 0;
    virtual void QuantizeQ8_0(const float* x, uint8_t* blocks, uint32_t n) = 0;
    virtual void FenceBeforeLmHead() = 0;
    virtual bool Submit() = 0;

    // ---- GPU-authoritative forward (default-OFF; Subagent 2 overrides) -----
    // Safe defaults keep CpuBackend, D3D12ComputeBackend (legacy path) and all
    // test doubles source- and behavior-compatible. The CPU path in
    // DecodeStep() is selected unless gpuAuthoritative() returns true.
    virtual bool gpuAuthoritative() const { return false; }
    virtual bool DecodeStepGpu(uint32_t token, uint32_t pos, uint32_t seqLen,
                               ILmHead* lmHead, float* logits, GpuStepResult* result)
    {
        (void)token; (void)pos; (void)seqLen; (void)lmHead; (void)logits;
        if (result) result->error = "GPU forward unsupported";
        return false;
    }
    virtual const float* finalHidden() const { return nullptr; }
    virtual uint32_t gpuDispatchesPerToken() const { return 0; }
    virtual uint32_t uavBarriersPerToken() const { return 0; }
    virtual uint64_t readbackBytesPerToken() const { return 0; }

    // ---- Prompt-boundary graph-state snapshot/restore (prefix reuse) -----
    // Safe defaults keep CpuBackend and all test doubles source-compatible;
    // the CPU-reference path snapshots RunBuffers directly in EngineBridge.
    // The GPU-authoritative D3D12 backend overrides these to copy its
    // persistent DEFAULT state/KV buffers through transient READBACK/UPLOAD
    // resources with their own submission/fence (never per-token telemetry).
    virtual bool SnapshotGraphState(GraphStateSnapshot& snap, uint32_t tokenCount) {
        (void)snap; (void)tokenCount; return false;
    }
    virtual bool RestoreGraphState(const GraphStateSnapshot& snap) {
        (void)snap; return false;
    }
};

// CPU reference backend: executes each op immediately.
class CpuBackend : public IComputeBackend {
public:
    explicit CpuBackend(IWeightProvider* w) : weights_(w) {}
    void BeginFrame() override {}
    void Embed(uint32_t token, float* out, uint32_t n) override;
    void MatVec(const char* name, const float* x, float* y, uint32_t n, uint32_t m) override;
    void RmsNorm(const char* name, const float* x, float* y, uint32_t n, float eps) override;
    void Add(const float* a, const float* b, float* y, uint32_t n) override;
    void SiluMul(const float* g, const float* u, float* y, uint32_t n) override;
    void L2NormHeads(const float* x, float* y, uint32_t nh, uint32_t hd, float eps) override;
    void RopePartialNeox(const float* x, float* y, uint32_t nh, uint32_t hd,
                         uint32_t nrot, uint32_t pos, float base, float scale) override;
    void GdnStep(const float* q, const float* k, const float* v, const float* z,
                 const float* g, const float* b, const float* nw, float* S, float* out,
                 uint32_t nkh, uint32_t nvh, uint32_t hd, float eps) override;
    void AttentionStep(const float* q, const uint8_t* kc, const uint8_t* vc,
                       uint32_t nqh, uint32_t nkvh, uint32_t hd, uint32_t seq,
                       uint32_t cacheSeq, float scale, float* out) override;
    void SigmoidInPlace(float* x, uint32_t n) override;
    void SoftplusBiasScale(float* x, const float* bias, const float* scale, uint32_t n) override;
    void Conv1dDepthwise(const float* x, const float* w, float* state, float* out,
                         uint32_t k, uint32_t dim) override;
    void QuantizeQ8_0(const float* x, uint8_t* blocks, uint32_t n) override;
    void FenceBeforeLmHead() override {}
    bool Submit() override { return true; }
    std::string lastError() const { return err_; }
private:
    IWeightProvider* weights_; std::string err_;
};

struct DecodeResult {
    uint32_t layers = 0, gdnLayers = 0, attnLayers = 0;
    uint32_t submissions = 0, fences = 0;
    bool ok = false;
    std::string error;
};

// Temporary parity trace. Disabled by default; when enabled the forward pass
// copies only at capturePos (a few KiB per layer + one vocab-sized logits
// copy), so it cannot stall /health or the decode loop. For step-0 logits the
// caller sets capturePos = last prompt token index (the step that produces the
// first generated token). HTTP wiring is left to the server owner.
struct ForwardTrace {
    bool enabled = false;
    uint32_t capturePos = 0;          // inclusive; set to promptTokens.size()-1
    uint32_t capturedPos = 0xFFFFFFFFu;
    std::vector<float> postEmbed;   // [n_embd]
    std::vector<float> postBlk0;    // [n_embd]
    std::vector<float> postBlk3;    // [n_embd]
    std::vector<float> postBlk31;   // [n_embd]
    std::vector<float> finalHidden; // [n_embd] post-output-norm vector fed to lm_head (GPU path)
    std::vector<float> finalNorm;   // [n_embd] CPU path: buf_.normed after output_norm
    std::vector<std::vector<float>> postEveryLayer; // [n_layer][n_embd], final hidden per layer
    std::vector<float> logits;      // [vocab], step 0
};

// MoE routed expert byte source (qwen35moe). Keeps qwen35_forward.cpp free of
// platform D3D12/Win32 headers while executing exact per-projection quant dots.
struct MoeExpertSlice {
    const uint8_t* rawBase = nullptr;
    uint32_t gateBytes = 0, upBytes = 0, downBytes = 0;
    uint32_t gateType = 0, upType = 0, downType = 0; // GgufType uint32
};

class IMoeExpertSource {
public:
    virtual ~IMoeExpertSource() {}
    virtual bool FetchExperts(uint32_t layer, const uint32_t* experts, uint32_t k,
                              MoeExpertSlice* outSlices, std::string& err) = 0;
};

class Qwen35Forward {
public:
    Qwen35Forward(const ModelConfig& c, uint32_t maxSeq = 8192, bool allocCpuBuffers = true);
    bool Init(std::string& err);

    // Execute one decode step. Calls exactly one Submit() and one
    // FenceBeforeLmHead(), and invokes lmHead->Dispatch after the fence.
    DecodeResult DecodeStep(uint32_t token, uint32_t pos, uint32_t seqLen,
                            IComputeBackend& backend, ILmHead* lmHead, float* logits,
                            IWeightProvider* weights = nullptr);

    RunBuffers& buffers() { return buf_; }
    const ModelConfig& config() const { return c_; }
    ForwardTrace* trace() { return trace_; }
    void setTrace(ForwardTrace* t) { trace_ = t; }
    void setMoeSource(IMoeExpertSource* m) { moe_ = m; }
private:
    ModelConfig c_;
    RunBuffers buf_;
    uint32_t maxSeq_ = 8192;
    ForwardTrace* trace_ = nullptr;
    IMoeExpertSource* moe_ = nullptr;
};

} // namespace xllm
