#include "d3d12_backend.h"
#include "../model/expert_cache.h"
#include "../model/expert_io_pool.h"
#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winrt/Windows.Storage.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
using Microsoft::WRL::ComPtr;
#endif

namespace xllm {
namespace {
#ifdef _WIN32
const char* CsoForType(GgufType t, bool paddedQ3K) {
    switch (t) {
    case GgufType::Q3_K: return paddedQ3K ? "q3k_padded_full.cso" : "q3k_full.cso";
    case GgufType::Q4_K: return "q4k_full.cso";
    case GgufType::Q5_K: return "q5k_full.cso";
    case GgufType::Q6_K: return "q6k_full.cso";
    case GgufType::Q8_0: return "q8_0_full.cso";
    case GgufType::F32:  return "f32_full.cso";
    default: return nullptr;
    }
}
#endif
uint32_t BlockElems(GgufType t) {
    if (t == GgufType::F32) return 1;
    if (t == GgufType::Q8_0) return 32;
    return 256; // all K-quants
}
uint32_t BlockBytesOf(GgufType t) { return GgufBlockBytes(t); }

// The four small GDN projections all read the same FP32 vector (buf_.normed)
// and are emitted consecutively by qwen35_forward.cpp. Batching their x
// upload saves 3 of 4 UPLOAD maps per layer without changing the op stream.
bool IsFusedProjection(const char* name) {
    if (!name) return false;
    return strstr(name, ".attn_qkv.weight")  != nullptr ||
           strstr(name, ".attn_gate.weight") != nullptr ||
           strstr(name, ".ssm_beta.weight")  != nullptr ||
           strstr(name, ".ssm_alpha.weight") != nullptr;
}

// Weight names consumed by IComputeBackend::MatVec in qwen35_forward.cpp.
// Used at bind time to size compact scratch exactly (no 12288-float slots).
bool IsProjectionWeight(const char* name) {
    if (!name) return false;
    static const char* kNames[] = {
        "attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight",
        "ssm_out.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };
    for (const char* n : kNames) {
        size_t len = strlen(n);
        size_t l = strlen(name);
        if (l >= len && strcmp(name + l - len, n) == 0) return true;
    }
    return false;
}
// ---------------------------------------------------------------------------
// GPU-authoritative graph layout (M2). Offsets are float indices into one Act
// RWStructuredBuffer<float>; state/KV/helpers use their own resources. All
// numbers are derived from ModelConfig, never hard-coded for one model.
struct GraphActLayout {
    uint32_t nEmb, nFf, kd, vd, convDim, qkvDim, gateDim, qhDim, khDim, vhDim, vHeads;
    uint32_t hidden, normed, qkv, gate, qh, kh, vh, gdnOut, attnOut;
    uint32_t ffnGate, ffnUp, ffnDown, beta, alpha, convIn, convOut, final;
    uint32_t moeLogits, moeIds, moeWeights, moeGate, moeUp, moeDown, moeOut;
    uint32_t moeCachedOff;
    uint32_t shGate, shUp, shDown, shOut, shScalar;
    uint32_t specHidden, specNormed, specFinal, specMoeIds, specMoeWeights, specShOut, specShScalar;
    uint32_t specMaxBatch;
    uint32_t total;
};
static constexpr uint32_t kSpecMaxBatch = 5u;
static GraphActLayout ComputeActLayout(const ModelConfig& c) {
    GraphActLayout L{};
    L.nEmb = c.n_embd; L.nFf = std::max(c.n_ff, std::max(c.n_ff_exp, c.n_ff_shexp));
    L.kd = c.gdnKeyDim(); L.vd = c.gdnValueDim(); L.vHeads = c.gdnVHeads();
    L.convDim = L.kd * 2u + L.vd;
    const uint32_t attnDim = std::max(L.nEmb, c.attnInnerDim());
    L.qkvDim = std::max(L.convDim, c.n_head * c.head_k_dim * 2u);
    L.gateDim = std::max(L.vd, c.n_head * c.head_k_dim);
    L.qhDim = std::max(c.gdnKHeads() * c.gdnHeadDim(), c.n_head * c.head_k_dim);
    L.khDim = std::max(c.gdnKHeads() * c.gdnHeadDim(), c.n_head_kv * c.head_k_dim);
    L.vhDim = std::max(L.vd, c.n_head_kv * c.head_k_dim);
    L.hidden = 0;
    L.normed = L.hidden + L.nEmb;
    L.qkv = L.normed + L.nEmb;
    L.gate = L.qkv + L.qkvDim;
    L.qh = L.gate + L.gateDim;
    L.kh = L.qh + L.qhDim;
    L.vh = L.kh + L.khDim;
    L.gdnOut = L.vh + L.vhDim;
    L.attnOut = L.gdnOut + L.vd;
    L.ffnGate = L.attnOut + attnDim;
    L.ffnUp = L.ffnGate + L.nFf;
    L.ffnDown = L.ffnUp + L.nFf;
    L.beta = L.ffnDown + std::max(L.nFf, L.nEmb);
    L.alpha = L.beta + L.vHeads;
    L.convIn = L.alpha + L.vHeads;
    L.convOut = L.convIn + L.convDim;
    L.final = L.convOut + L.convDim;
    uint32_t cur = L.final + L.nEmb;
    if (c.isMoe) {
        const uint32_t nExp = std::max(1u, c.n_expert);
        const uint32_t nUsed = std::max(1u, c.n_expert_used);
        const uint32_t nFfExp = std::max(1u, c.n_ff_exp);
        const uint32_t nSh = std::max(1u, c.n_ff_shexp ? c.n_ff_shexp : c.n_ff);
        L.moeLogits = cur;    cur += nExp;
        L.moeIds = cur;       cur += nUsed;
        L.moeWeights = cur;   cur += nUsed;
        L.moeCachedOff = cur; cur += nUsed;
        L.moeGate = cur;      cur += nUsed * nFfExp;
        L.moeUp = cur;        cur += nUsed * nFfExp;
        L.moeDown = cur;      cur += nUsed * nFfExp;
        L.moeOut = cur;       cur += nUsed * L.nEmb;
        L.shGate = cur;       cur += nSh;
        L.shUp = cur;         cur += nSh;
        L.shDown = cur;       cur += nSh;
        L.shOut = cur;        cur += L.nEmb;
        L.shScalar = cur;     cur += 4u; // 16-B aligned tail
        L.specMaxBatch = kSpecMaxBatch;
        L.specHidden = cur;     cur += L.specMaxBatch * L.nEmb;
        L.specNormed = cur;     cur += L.specMaxBatch * L.nEmb;
        L.specFinal = cur;      cur += L.specMaxBatch * L.nEmb;
        L.specMoeIds = cur;     cur += L.specMaxBatch * nUsed;
        L.specMoeWeights = cur; cur += L.specMaxBatch * nUsed;
        L.specShOut = cur;      cur += L.specMaxBatch * L.nEmb;
        L.specShScalar = cur;   cur += L.specMaxBatch * 4u;
    }
    L.total = cur;
    return L;
}
static uint32_t CountAttnLayers(const ModelConfig& c) {
    uint32_t n = 0;
    for (uint32_t il = 0; il < c.n_layer; ++il) if (!c.isRecurrent(il)) ++n;
    return n;
}
static uint32_t RecurrentLayerIndex(const ModelConfig& c, uint32_t il) {
    uint32_t n = 0;
    for (uint32_t j = 0; j < il; ++j) if (c.isRecurrent(j)) ++n;
    return n;
}
static uint32_t FBits(float f) { uint32_t u; memcpy(&u, &f, sizeof(u)); return u; }

#ifdef _WIN32
static void BLog(const char* line) {
    try {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
        std::wstring dir(folder.c_str()); dir += L"\\engine";
        CreateDirectoryW(dir.c_str(), nullptr);
        std::wstring file = dir + L"\\debug.txt";
        HANDLE h = CreateFileW(file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            SetFilePointer(h, 0, nullptr, FILE_END);
            std::string s = std::string(line) + "\n"; DWORD n = 0;
            WriteFile(h, s.data(), (DWORD)s.size(), &n, nullptr); CloseHandle(h);
        }
    } catch (...) {}
}
#else
static void BLog(const char*) {}
#endif

// DIAGNOSTIC BUILD TOGGLE: set kGpuTrace = false to silence per-op/layer
// markers after the device-removal root cause is found. UWP cannot reliably
// set env vars, so the compile-time flag is authoritative; XLLM_GPU_TRACE is
// only an optional extra for developer builds.
static constexpr bool kGpuTrace = false;

// BISECT TOGGLE: 0 = all 32 layers; N>0 = stop after N layers but still run
// the final output norm, readback and lm_head. Deploy 1,4,8,16 to isolate a
// hanging layer/op. Restore to 0 after diagnosis.
static constexpr uint32_t kDebugLayerLimit = 0u;

// CLEAR BISECT TOGGLE: true makes ResetGraphState a no-op for one diagnostic
// build, so a lingering DXGI_ERROR_DEVICE_HUNG can be attributed to (or ruled
// out from) op_clear.hlsl. Restore to false after diagnosis.
static constexpr bool kSkipGraphClear = false;

// OP BISECTION TOGGLE: 0 = all dispatches; N>0 = execute the first N graph
// dispatches of the step, then skip every later GrDispatch (including the
// final RMS once N is passed). N=21 includes all layer-0 ops + final RMS.
// Skipped dispatches leave their Act/State regions untouched but the final
// copy/readback/lmHead still run.
static constexpr uint32_t kDebugOpLimit = 0u;

// GDN_STEP BISECT TOGGLE: true dispatches a trivial no-op PSO in place of
// gdn_step_main, so a remaining hang can be attributed to the GDN_STEP shader
// (rather than the shared barrier/command-list machinery). Restore false.
static constexpr bool kGdnStepNoop = false;
static bool GpuTraceEnabled() {
    if (kGpuTrace) return true;
#ifdef _WIN32
    char buf[8] = {};
    DWORD n = GetEnvironmentVariableA("XLLM_GPU_TRACE", buf, (DWORD)sizeof(buf));
    return n > 0u && n < sizeof(buf) && strcmp(buf, "0") != 0;
#else
    const char* v = std::getenv("XLLM_GPU_TRACE");
    return v != nullptr && strcmp(v, "0") != 0;
#endif
}
static void BLogF(const char* fmt, ...) {
    char buf[256];
    va_list ap; va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    BLog(buf);
}
} // namespace

struct D3D12ComputeBackend::Impl {
    std::string err;
    std::mutex mu;
    D3D12BackendConfig cfg;
    bool gpu = false, initialized = false, bound = false, began = false, fenceMarked = false;
    uint32_t submissions = 0, gemvDispatches = 0, gemvDispatchesThisToken = 0,
             parityMismatches = 0;
    uint32_t slotsUsed = 0;          // recorded slots in the current frame
    uint64_t outFloatsUsed = 0, xFloatsUsed = 0; // compact packing cursors
    uint64_t compactOutFloats = 0, compactXFloats = 0; // bind-time exact bounds
    uint64_t fenceWaitsTotal = 0, commandListsTotal = 0;
    uint64_t fenceWaitsToken = 0, commandListsToken = 0;
    uint32_t matVecsToken = 0, fusionGroupsToken = 0;
    uint64_t dxgiLocalBytes = 0;
    double bindMs = 0.0;

    // ---- GPU-authoritative graph (M2-M5), default OFF.
    ModelConfig graphModel;
    bool graphModelSet = false, graphReady = false;
    GraphActLayout act{};
    // Live plan metadata for token_embd.weight. The EMBED shader is a Q3_K
    // dequant (110 B/block); any other type must fail instead of misdecoding.
    GgufType embedType = GgufType::UNKNOWN;
    uint32_t graphAttnLayers = 0, stateRecurrentLayers = 0;
    uint64_t stateSBase = 0, stateConvBase = 0, stateFloats = 0, stateBytes = 0;
    uint64_t kvTokenBytes = 0, kvLayerBytes = 0, kvBytes = 0;
    uint64_t hConv = 0, hDt = 0, hA = 0, hNorm = 0, hAttnQ = 0, hAttnK = 0,
             hPre = 0, hPost = 0, hOut = 0, hCacheOff = 0, hFloats = 0;
    uint32_t graphMaxSeq = 6144;
    static constexpr uint32_t kQ8ActMaxBlocks = 48u; // ceil(12288/256)
    static constexpr uint64_t kQ8ActBytes = (uint64_t)kQ8ActMaxBlocks * 320ull;
    std::vector<float> finalHidden, helperHost;
    uint32_t graphDispatchesToken = 0, graphBarriersToken = 0, graphMatvecsToken = 0;
    uint64_t readbackBytesToken = 0;
    static constexpr uint32_t kMaxGraphParams = 8192;
    // D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION (Microsoft Learn).
    static constexpr uint32_t kMaxDispatchGroups = 65535u;
    uint32_t graphParamSlot = 0;
    uint64_t dxgiBudgetValue = 0, dxgiUsageValue = 0;
    uint32_t lastQ8ActOff = 0xFFFFFFFFu;
    double tsRecordMs = 0, tsWaitMs = 0, tsMapMs = 0, tsLmHeadMs = 0;
    double tsGpuTotalMs = 0, tsEmbedUs = 0, tsGdnGemvUs = 0, tsGdnOpUs = 0,
           tsAttnGemvUs = 0, tsAttnOpUs = 0, tsFfnGemvUs = 0, tsFfnOpUs = 0;
    bool tsReady = false;

    // CPU-resident token embedding fallback (used when token_embd stays in RAM).
    const uint8_t* cpuEmbedPtr = nullptr;
    uint64_t cpuEmbedBytes = 0;
    GgufType cpuEmbedType = GgufType::UNKNOWN;

    // Slot B (.xmoe) streaming & two-class DEFAULT GPU expert cache.
    const slotb::XmoeFile* boundXmoe = nullptr;
    slotb::ExpertIoPool expertPool;
    slotb::ExpertCache expertCache;
    uint64_t moeStepMissedBytes = 0;
    uint64_t moeStepHits = 0;
    uint64_t moeStepMisses = 0;
    struct HostMoeSource : IMoeExpertSource {
        Impl* owner = nullptr;
        std::vector<slotb::ExpertCache::SlotInfo> slots;
        bool FetchExperts(uint32_t layer, const uint32_t* experts, uint32_t k,
                          MoeExpertSlice* out, std::string& err) override {
            if (!owner || !owner->boundXmoe) { err = "XMOE not bound"; return false; }
            std::vector<uint32_t> layers(k, layer);
            slots.resize(k);
            if (!owner->expertCache.LoadBatch(layers.data(), experts, k,
                                              owner->graphModel.n_expert,
                                              *owner->boundXmoe, owner->expertPool,
                                              slots.data(), &err))
                return false;
            auto et = owner->boundXmoe->LayerExpertTypes(layer);
            for (uint32_t i = 0; i < k; ++i) {
                out[i].rawBase = static_cast<const uint8_t*>(slots[i].cpu);
                out[i].gateBytes = slots[i].gateBytes;
                out[i].upBytes = slots[i].upBytes;
                out[i].downBytes = slots[i].downBytes;
                out[i].gateType = static_cast<uint32_t>(et.gate);
                out[i].upType = static_cast<uint32_t>(et.up);
                out[i].downType = static_cast<uint32_t>(et.down);
            }
            return true;
        }
    } hostMoeSource;

    std::vector<float> shadow;       // flat CPU results, one per recorded row
    std::vector<uint32_t> slotRows;  // shadow row count for each recorded slot

    // Fusion state (reset every BeginFrame / every non-fused MatVec).
    bool fusionValid = false;
    uint32_t fusionCount = 0;
    uint64_t fusionXOff = 0;

    struct RefWeight {
        const uint8_t* cpu = nullptr;   // into the CPU-visible UMA L0 heap
        uint64_t gva = 0;
        uint64_t bytes = 0;
        std::vector<uint8_t> local;     // Linux fallback storage
        GgufType type = GgufType::UNKNOWN;
        uint32_t rows = 0, cols = 0;
    };
    std::unordered_map<std::string, RefWeight> ref;
    uint8_t* weightCpuBase = nullptr;
    uint64_t weightHeapBytes = 0;

    void Note(const std::string& s) { if (err.empty()) err = s; }

    bool GetWeight(const char* name, RefWeight& w) const {
        auto it = ref.find(name);
        if (it == ref.end()) return false;
        if (!it->second.cpu && it->second.local.empty()) return false;
        w = it->second; return true;
    }

    // Portable dequantized matvec: authoritative for the sequential op stream
    // and the parity shadow for recorded GPU work.
    bool RefMatVec(const char* name, const float* x, float* y, uint32_t n, uint32_t m) {
        RefWeight w;
        if (!GetWeight(name, w)) { memset(y, 0, m * sizeof(float)); Note(std::string("missing weight ") + name); return false; }
        uint32_t be = BlockElems(w.type), bb = BlockBytesOf(w.type);
        if (!be || !bb) { memset(y, 0, m * sizeof(float)); return false; }
        size_t rowBytes = ((size_t)(w.cols ? w.cols : n) + be - 1) / be * bb;
        // S1 raw exact path: quantise the activation ONCE per GEMV, not once
        // per row. Q8_K/Q8_0 activation quant happens inside MatVecQuantRaw,
        // so call it once for the whole contiguous row block. F32 likewise
        // uses one exact double-dot call over the full matrix. Only a short
        // tensor falls back to a zeroed tail.
        const uint8_t* base = w.cpu ? w.cpu : (w.local.empty() ? nullptr : w.local.data());
        const size_t avail = w.cpu ? w.bytes : w.local.size();
        if (!base) { memset(y, 0, (size_t)m * sizeof(float)); return false; }
        // The bounds check above derived rowBytes from w.cols; pass that exact
        // stride to the raw dot so it cannot recompute a different (padded)
        // stride from `n`. Reject strides that cannot fit the 32-bit hint.
        if (rowBytes > (size_t)0xFFFFFFFFull) {
            memset(y, 0, (size_t)m * sizeof(float));
            Note(std::string("row stride too large: ") + name);
            return false;
        }
        const uint32_t rowBytesHint = (uint32_t)rowBytes;
        const uint32_t validRows = (uint32_t)std::min<size_t>(m, avail / rowBytes);
        if (validRows) {
            // F32 (type 0) uses the exact double-dot branch inside
            // MatVecQuantRaw; all quantized types use the ggml integer dot.
            math::MatVecQuantRaw((uint32_t)w.type, base, x, y, n, validRows, rowBytesHint);
        }
        if (validRows < m)
            memset(y + validRows, 0, (size_t)(m - validRows) * sizeof(float));
        return true;
    }

    bool RefEmbed(uint32_t token, float* out, uint32_t n) {
        RefWeight w;
        if (!GetWeight("token_embd.weight", w) || token >= w.rows) {
            memset(out, 0, n * sizeof(float)); Note("missing token_embd.weight"); return false;
        }
        uint32_t be = BlockElems(w.type), bb = BlockBytesOf(w.type);
        size_t rowBytes = ((size_t)w.cols + be - 1) / be * bb;
        const uint8_t* row = nullptr;
        if (w.cpu) {
            if ((size_t)(token + 1) * rowBytes > w.bytes) { memset(out, 0, n * sizeof(float)); return false; }
            row = w.cpu + (size_t)token * rowBytes;
        } else if (!w.local.empty()) {
            if ((size_t)(token + 1) * rowBytes > w.local.size()) { memset(out, 0, n * sizeof(float)); return false; }
            row = w.local.data() + (size_t)token * rowBytes;
        } else { memset(out, 0, n * sizeof(float)); return false; }
        float dq[256];
        for (uint32_t i = 0; i < n; i += be) {
            math::DequantBlock((uint32_t)w.type, row + (size_t)(i / be) * bb, dq);
            memcpy(out + i, dq, std::min(be, n - i) * sizeof(float));
        }
        return true;
    }

    void RefNorm(const char* name, const float* x, float* y, uint32_t n, float eps) {
        RefWeight w; std::vector<float> fb(n, 1.0f); const float* wt = fb.data();
        std::vector<float> fileBuf;
        if (GetWeight(name, w) && w.type == GgufType::F32 && (size_t)w.rows * w.cols >= n) {
            size_t want = (size_t)w.rows * w.cols;
            if (w.cpu && w.bytes >= want * sizeof(float)) wt = (const float*)w.cpu;
            else if (!w.local.empty()) {
                fileBuf.assign(want, 0.0f);
                memcpy(fileBuf.data(), w.local.data(), std::min(want * sizeof(float), w.local.size()));
                wt = fileBuf.data();
            }
        }
        math::RmsNorm(x, wt, y, n, eps);
    }

    std::vector<std::vector<uint8_t>> localBlobs; // Linux test fallback

    // ---------------- GPU graph layout / helper dequant (M2) ----------------
    void ComputeGraphLayout() {
        act = ComputeActLayout(graphModel);
        graphAttnLayers = CountAttnLayers(graphModel);
        graphMaxSeq = graphModel.isMoe ? 2048u : 6144u;
        const uint32_t nl = graphModel.n_layer, vh = graphModel.gdnVHeads();
        const uint32_t hd = graphModel.gdnHeadDim(), k = graphModel.conv_kernel;
        const RecurrentStateLayout R(graphModel, k);
        stateRecurrentLayers = R.recurrent;
        // Pack recurrent GDN + conv state to ONLY the 24 recurrent layers
        // (saves 17 MiB vs 32 layers and makes SnapshotGraphState 1 contiguous copy).
        stateSBase = 0;
        stateConvBase = R.gdnFloats;                            // float index
        stateFloats = stateConvBase + R.convFloats;             // float count
        stateBytes = stateFloats * sizeof(float);               // byte count
        kvTokenBytes = (graphModel.head_k_dim / 32u) * 34u;
        kvLayerBytes = (uint64_t)graphModel.n_head_kv * graphMaxSeq * kvTokenBytes * 2u; // K+V
        kvBytes = kvLayerBytes * graphAttnLayers;
        hConv = 0;
        hDt = hConv + R.convFloats;
        hA = hDt + (uint64_t)R.recurrent * vh;
        hNorm = hA + (uint64_t)R.recurrent * vh;
        hAttnQ = hNorm + (uint64_t)R.recurrent * hd;
        hAttnK = hAttnQ + (uint64_t)graphAttnLayers * graphModel.head_k_dim;
        hPre = hAttnK + (uint64_t)graphAttnLayers * graphModel.head_k_dim;
        hPost = hPre + (uint64_t)nl * act.nEmb;
        hOut = hPost + (uint64_t)nl * act.nEmb;
        hCacheOff = hOut + act.nEmb;
        const uint64_t cacheEntries = graphModel.isMoe ? ((uint64_t)nl * std::max(1u, graphModel.n_expert)) : 0ull;
        hFloats = hCacheOff + cacheEntries;
        finalHidden.assign(act.nEmb, 0.0f);
    }

    const uint8_t* WeightPtr(const RefWeight& w, size_t& sz) const {
        if (w.cpu) { sz = w.bytes; return w.cpu; }
        sz = w.local.size(); return w.local.empty() ? nullptr : w.local.data();
    }

    // Dequantize a named tensor once at load into FP32 helpers. All graph
    // helper tensors are F32 in GGUF; the generic path also handles quants.
    bool ReadFloats(const char* name, std::vector<float>& out, uint32_t want,
                    const GgufFile* gguf = nullptr, const slotb::XmoeFile* xmoe = nullptr) {
        std::vector<uint8_t> raw;
        const uint8_t* p = nullptr;
        size_t sz = 0;
        RefWeight w;
        if (GetWeight(name, w)) p = WeightPtr(w, sz);
        if (!p && gguf) {
            const GgufTensor* gt = gguf->Find(name);
            if (gt) {
                const uint64_t nb = gt->fileBytes ? gt->fileBytes : gt->nbytes;
                if (nb > 0) {
                    raw.resize((size_t)nb);
                    if (gguf->ReadTensor(*gt, raw.data(), raw.size())) {
                        p = raw.data();
                        sz = raw.size();
                        w.type = gt->type;
                    }
                }
            }
        }
        if (!p && xmoe) {
            if (const slotb::XmoeSkeletonTensor* st = xmoe->FindSkeleton(name)) {
                if (st->bytes > 0) {
                    raw.resize((size_t)st->bytes);
                    std::string rerr;
                    if (xmoe->ReadRange(st->fileOffset, raw.data(), raw.size(), &rerr)) {
                        p = raw.data();
                        sz = raw.size();
                        w.type = st->type;
                    }
                }
            }
        }
        if (!p) { Note(std::string("helper empty: ") + name); return false; }
        uint32_t be = BlockElems(w.type), bb = BlockBytesOf(w.type);
        if (!be || !bb) return false;
        out.assign(want, 0.0f);
        float dq[256];
        uint32_t blocks = (want + be - 1u) / be;
        for (uint32_t b = 0; b < blocks; ++b) {
            size_t off = (size_t)b * bb;
            if (off + bb > sz) break;
            uint32_t got = math::DequantBlock((uint32_t)w.type, p + off, dq);
            if (!got) break;
            uint32_t cnt = std::min(be, want - b * be);
            memcpy(out.data() + (size_t)b * be, dq, cnt * sizeof(float));
        }
        return true;
    }

    bool BuildHelpersCommon(const GgufFile* gguf, const slotb::XmoeFile* xmoe, std::string& err) {
        const ModelConfig& c = graphModel;
        helperHost.assign((size_t)hFloats, 0.0f);
        std::vector<float> tmp;
        auto put = [&](uint64_t dst, const std::vector<float>& v) {
            if (dst + v.size() > helperHost.size()) return false;
            memcpy(helperHost.data() + dst, v.data(), v.size() * sizeof(float));
            return true;
        };
        uint32_t recIdx = 0;
        uint32_t attnIdx = 0;
        for (uint32_t il = 0; il < c.n_layer; ++il) {
            std::string B = "blk." + std::to_string(il) + ".";
            if (!ReadFloats((B + "attn_norm.weight").c_str(), tmp, act.nEmb, gguf, xmoe) ||
                !put(hPre + (uint64_t)il * act.nEmb, tmp)) { err = "helper pre-norm failed: " + B; return false; }
            if (!ReadFloats((B + "post_attention_norm.weight").c_str(), tmp, act.nEmb, gguf, xmoe) ||
                !put(hPost + (uint64_t)il * act.nEmb, tmp)) { err = "helper post-norm failed: " + B; return false; }
            if (!c.isRecurrent(il)) {
                if (!ReadFloats((B + "attn_q_norm.weight").c_str(), tmp, c.head_k_dim, gguf, xmoe) ||
                    !put(hAttnQ + (uint64_t)attnIdx * c.head_k_dim, tmp)) { err = "helper attn_q_norm failed: " + B; return false; }
                if (!ReadFloats((B + "attn_k_norm.weight").c_str(), tmp, c.head_k_dim, gguf, xmoe) ||
                    !put(hAttnK + (uint64_t)attnIdx * c.head_k_dim, tmp)) { err = "helper attn_k_norm failed: " + B; return false; }
                ++attnIdx;
            } else {
                uint32_t bytes = c.conv_kernel * act.convDim;
                if (!ReadFloats((B + "ssm_conv1d.weight").c_str(), tmp, bytes, gguf, xmoe) ||
                    !put(hConv + (uint64_t)recIdx * bytes, tmp)) { err = "helper conv failed: " + B; return false; }
                if (!ReadFloats((B + "ssm_dt.bias").c_str(), tmp, c.gdnVHeads(), gguf, xmoe) ||
                    !put(hDt + (uint64_t)recIdx * c.gdnVHeads(), tmp)) { err = "helper dt failed: " + B; return false; }
                if (!ReadFloats((B + "ssm_a").c_str(), tmp, c.gdnVHeads(), gguf, xmoe) ||
                    !put(hA + (uint64_t)recIdx * c.gdnVHeads(), tmp)) { err = "helper a failed: " + B; return false; }
                if (!ReadFloats((B + "ssm_norm.weight").c_str(), tmp, c.gdnHeadDim(), gguf, xmoe) ||
                    !put(hNorm + (uint64_t)recIdx * c.gdnHeadDim(), tmp)) { err = "helper norm failed: " + B; return false; }
                ++recIdx;
            }
        }
        if (!ReadFloats("output_norm.weight", tmp, act.nEmb, gguf, xmoe) || !put(hOut, tmp)) {
            err = "helper output_norm failed"; return false;
        }
        return true;
    }
    bool BuildHelpers(const GgufFile& gguf, std::string& err) { return BuildHelpersCommon(&gguf, nullptr, err); }
    bool BuildHelpersFromXmoe(const slotb::XmoeFile& xmoe, std::string& err) { return BuildHelpersCommon(nullptr, &xmoe, err); }

    uint32_t specMaxBatch = 0;
    std::vector<uint32_t> layerPoolClass;

#ifdef _WIN32
    // ------------------------------- D3D12 resources
    struct Slot {
        uint64_t gva = 0;
        uint64_t bytes = 0;
        const char* cso = nullptr;
    };
    std::unordered_map<std::string, Slot> weights;
    std::unordered_map<int, ComPtr<ID3D12PipelineState>> psos;
    ComPtr<ID3D12PipelineState> f32TinyPso; // arbitrary-column F32 GEMV (legacy path)
    ComPtr<ID3D12Heap> weightHeap;
    ComPtr<ID3D12Resource> weightBuffer;

    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12CommandAllocator> allocOverlap;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12RootSignature> root;
    HANDLE event = nullptr;
    UINT64 fenceValue = 0;

    ComPtr<ID3D12Resource> xBuf, outBuf, rbBuf, paramBuf;
    static constexpr uint32_t OUT_SLOT_FLOATS = 4096 + 8192;
    static constexpr uint64_t ALIGN = 65536;

    static uint64_t Align(uint64_t x) { return (x + ALIGN - 1) / ALIGN * ALIGN; }

    bool listOpen = false;
    bool q8ActIsSrv = false;
    void* graphParamMapped = nullptr;

    // The single CPU fence wait of the decode step.
    bool WaitGpu() {
        if (!queue || !fence || !event) return false;
        if (FAILED(queue->Signal(fence.Get(), ++fenceValue))) return false;
        if (fence->GetCompletedValue() < fenceValue) {
            if (FAILED(fence->SetEventOnCompletion(fenceValue, event))) return false;
            WaitForSingleObject(event, INFINITE);
        }
        return true;
    }

    void EnsureListClosed() {
        if (listOpen && list) {
            list->Close();
            listOpen = false;
        }
    }

    bool BeginCmdList() {
        EnsureListClosed();
        if (!alloc || !list) return false;
        if (FAILED(alloc->Reset())) { Note("command allocator Reset failed"); return false; }
        if (FAILED(list->Reset(alloc.Get(), nullptr))) { Note("command list Reset failed"); return false; }
        listOpen = true;
        return true;
    }

    bool BeginCmdListOverlap() {
        EnsureListClosed();
        if (!allocOverlap || !list) return false;
        if (FAILED(allocOverlap->Reset())) { Note("overlap command allocator Reset failed"); return false; }
        if (FAILED(list->Reset(allocOverlap.Get(), nullptr))) { Note("overlap command list Reset failed"); return false; }
        listOpen = true;
        return true;
    }

    bool SubmitCmdListAsync() {
        if (!listOpen || !list || !queue) { Note("SubmitCmdListAsync invalid state"); return false; }
        HRESULT hrClose = list->Close();
        listOpen = false;
        if (FAILED(hrClose)) { Note("overlap command list Close failed"); return false; }
        ID3D12CommandList* lists[] = { list.Get() };
        queue->ExecuteCommandLists(1, lists);
        ++commandListsTotal;
        return true;
    }

    bool SubmitCmdList(bool countToken) {
        if (!listOpen || !list || !queue) { Note("SubmitCmdList invalid state"); return false; }
        HRESULT hrClose = list->Close();
        listOpen = false;
        if (FAILED(hrClose)) { Note("command list Close failed"); return false; }
        ID3D12CommandList* lists[] = { list.Get() };
        queue->ExecuteCommandLists(1, lists);
        ++commandListsTotal;
        if (countToken) ++commandListsToken;
        if (!WaitGpu()) { Note("WaitGpu failed"); return false; }
        ++fenceWaitsTotal;
        if (countToken) ++fenceWaitsToken;
        return true;
    }

    ComPtr<ID3D12Resource> MakeBuffer(uint64_t bytes, D3D12_HEAP_TYPE heap,
                                       D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags) {
        bytes = Align(bytes ? bytes : 4);
        ComPtr<ID3D12Resource> r;
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = heap; hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        hp.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = bytes;
        rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = flags;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r))))
            return nullptr;
        return r;
    }

    static std::vector<char> ReadCso(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return {};
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        if (n <= 0) { fclose(f); return {}; }
        std::vector<char> b((size_t)n);
        size_t got = fread(b.data(), 1, (size_t)n, f); fclose(f);
        if (got != (size_t)n) return {};
        return b;
    }

    // ------------------- GPU-authoritative graph resources (M3/M4/M5) -------
    enum GraphOp {
        G_Q3K = 0, G_Q4K, G_Q5K, G_Q6K, G_Q8_0, G_F32, G_F32_TINY,
        G_QUANT_Q8K, G_Q3K_Q8K, G_Q4K_Q8K, G_Q5K_Q8K, G_Q6K_Q8K,
        G_EMBED, G_RMS, G_L2, G_ROPE, G_CONV, G_GDN_PARAMS, G_GDN_STEP,
        G_SPLIT3, G_ATTN_DEINT, G_ATTN_KV, G_ATTN, G_ATTN_OUT,
        G_SILU_MUL, G_ADD, G_CLEAR, G_GDN_NOOP, G_MOE_ROUTER, G_MOE_ROUTER_CACHED, G_MOE_ACCUM, G_COUNT
    };
    static const char* GraphCsoName(GraphOp o) {
        switch (o) {
        case G_Q3K: return "q3k_full.cso"; case G_Q4K: return "q4k_full.cso";
        case G_Q5K: return "q5k_full.cso"; case G_Q6K: return "q6k_full.cso";
        case G_Q8_0: return "q8_0_full.cso"; case G_F32:  return "f32_full.cso";
        case G_F32_TINY: return "f32_tiny.cso";
        case G_QUANT_Q8K: return "op_quant_q8k.cso";
        case G_Q3K_Q8K: return "q3k_q8k.cso"; case G_Q4K_Q8K: return "q4k_q8k.cso";
        case G_Q5K_Q8K: return "q5k_q8k.cso"; case G_Q6K_Q8K: return "q6k_q8k.cso";
        case G_EMBED: return "op_embed.cso"; case G_RMS: return "op_rms.cso";
        case G_L2: return "op_l2.cso"; case G_ROPE: return "op_rope.cso";
        case G_CONV: return "op_conv_silu.cso"; case G_GDN_PARAMS: return "op_gdn_params.cso";
        case G_GDN_STEP: return "op_gdn_step.cso"; case G_SPLIT3: return "op_split3.cso";
        case G_ATTN_DEINT: return "op_attn_deint.cso"; case G_ATTN_KV: return "op_attn_kv.cso";
        case G_ATTN: return "op_attn.cso"; case G_ATTN_OUT: return "op_attn_out.cso";
        case G_SILU_MUL: return "op_silu_mul.cso"; case G_ADD: return "op_add.cso";
        case G_CLEAR: return "op_clear.cso";
        case G_GDN_NOOP: return "op_gdn_noop.cso";
        case G_MOE_ROUTER: return "op_moe_router.cso";
        case G_MOE_ROUTER_CACHED: return "op_moe_router_cached.cso";
        case G_MOE_ACCUM: return "op_moe_accum.cso";
        default: return nullptr;
        }
    }
    static const char* GraphOpName(GraphOp o) {
        switch (o) {
        case G_Q3K: return "Q3K_GEMV"; case G_Q4K: return "Q4K_GEMV";
        case G_Q5K: return "Q5K_GEMV"; case G_Q6K: return "Q6K_GEMV";
        case G_Q8_0: return "Q8_0_GEMV"; case G_F32: return "F32_GEMV";
        case G_F32_TINY: return "F32_TINY_GEMV";
        case G_QUANT_Q8K: return "QUANT_Q8K";
        case G_Q3K_Q8K: return "Q3K_Q8K"; case G_Q4K_Q8K: return "Q4K_Q8K";
        case G_Q5K_Q8K: return "Q5K_Q8K"; case G_Q6K_Q8K: return "Q6K_Q8K";
        case G_EMBED: return "EMBED"; case G_RMS: return "RMS";
        case G_L2: return "L2"; case G_ROPE: return "ROPE";
        case G_CONV: return "GDN_CONV"; case G_GDN_PARAMS: return "GDN_PARAMS";
        case G_GDN_STEP: return "GDN_STEP"; case G_SPLIT3: return "GDN_SPLIT";
        case G_ATTN_DEINT: return "ATTN_DEINT"; case G_ATTN_KV: return "ATTN_KV";
        case G_ATTN: return "ATTN_SCORE"; case G_ATTN_OUT: return "ATTN_OUT";
        case G_SILU_MUL: return "SILU_MUL"; case G_ADD: return "ADD";
        case G_CLEAR: return "CLEAR";
        case G_GDN_NOOP: return "GDN_STEP_NOOP";
        case G_MOE_ROUTER: return "MOE_ROUTER";
        case G_MOE_ROUTER_CACHED: return "MOE_ROUTER_CACHED";
        case G_MOE_ACCUM: return "MOE_ACCUM";
        default: return "UNKNOWN";
        }
    }
    ComPtr<IDXGIAdapter3> adapter3;
    ComPtr<ID3D12RootSignature> graphRoot;
    ComPtr<ID3D12PipelineState> graphPso[G_COUNT];
    ComPtr<ID3D12Resource> graphAct, graphState, graphKv, graphHelpers, graphFinalRb, graphParam, graphQ8Act;
    ComPtr<ID3D12Resource> graphEmbedUp, graphRouterRb, graphSpecState;
    void* graphEmbedUpMapped = nullptr;
    void* graphHelpersMapped = nullptr;
    uint32_t specStateSlots = 0;
    uint64_t specStateStrideBytes = 0;
    std::vector<uint32_t> hostCacheOff;
    std::vector<int> draftLayerPool;
    ComPtr<ID3D12QueryHeap> tsHeap;
    ComPtr<ID3D12Resource> tsRb;
    UINT64 tsFreq = 0;
    // Explicitly committed READBACK fallback (exact n_embd*4 bytes) used only
    // if the primary ranged/whole-buffer Map fails on the console.
    ComPtr<ID3D12Resource> graphFinalRbAlt;

    struct CachedWeight {
        uint64_t gva = 0;
        uint64_t bytes = 0;
        GgufType type = GgufType::UNKNOWN;
        GraphOp op = G_COUNT;
        bool valid = false;
        std::string name;
    };
    struct CachedLayer {
        CachedWeight qkv, gate, beta, alpha, ssmOut;
        CachedWeight attnQ, attnK, attnV, attnOut;
        CachedWeight ffnGate, ffnUp, ffnDown;
        CachedWeight router, shGate, shUp, shDown, shGateInp;
        slotb::XmoeLayerExpertTypes expTypes;
        uint32_t expGateBytes = 0, expUpBytes = 0, expDownBytes = 0;
    };
    std::vector<CachedLayer> cachedLayers;
    CachedWeight cachedEmbed;

    void BuildCachedWeights() {
        auto lookup = [&](const std::string& nm) -> CachedWeight {
            CachedWeight cw;
            cw.name = nm;
            auto wi = weights.find(nm);
            auto ri = ref.find(nm);
            if (wi == weights.end() || ri == ref.end() || !wi->second.cso) return cw;
            cw.gva = wi->second.gva;
            cw.bytes = wi->second.bytes;
            cw.type = ri->second.type;
            cw.op = GemvOp(cw.type);
            cw.valid = true;
            return cw;
        };
        cachedEmbed = lookup("token_embd.weight");
        cachedLayers.clear();
        cachedLayers.resize(graphModel.n_layer);
        for (uint32_t il = 0; il < graphModel.n_layer; ++il) {
            std::string B = "blk." + std::to_string(il) + ".";
            CachedLayer& L = cachedLayers[il];
            if (graphModel.isRecurrent(il)) {
                L.qkv = lookup(B + "attn_qkv.weight");
                L.gate = lookup(B + "attn_gate.weight");
                L.beta = lookup(B + "ssm_beta.weight");
                L.alpha = lookup(B + "ssm_alpha.weight");
                L.ssmOut = lookup(B + "ssm_out.weight");
            } else {
                L.attnQ = lookup(B + "attn_q.weight");
                L.attnK = lookup(B + "attn_k.weight");
                L.attnV = lookup(B + "attn_v.weight");
                L.attnOut = lookup(B + "attn_output.weight");
            }
            if (!graphModel.isMoe) {
                L.ffnGate = lookup(B + "ffn_gate.weight");
                L.ffnUp = lookup(B + "ffn_up.weight");
                L.ffnDown = lookup(B + "ffn_down.weight");
            } else {
                L.router = lookup(B + "ffn_gate_inp.weight");
                L.shGate = lookup(B + "ffn_gate_shexp.weight");
                L.shUp = lookup(B + "ffn_up_shexp.weight");
                L.shDown = lookup(B + "ffn_down_shexp.weight");
                L.shGateInp = lookup(B + "ffn_gate_inp_shexp.weight");
                if (boundXmoe) {
                    L.expTypes = boundXmoe->LayerExpertTypes(il);
                    if (const auto* e0 = boundXmoe->Entry(il, 0u)) {
                        L.expGateBytes = e0->gate;
                        L.expUpBytes = e0->up;
                        L.expDownBytes = e0->down;
                    }
                }
            }
        }
    }

    bool AdapterBudget(uint64_t& budget, uint64_t& usage) const {
        if (adapter3) {
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(
                    0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                budget = info.Budget; usage = info.CurrentUsage; return true;
            }
        }
        budget = kDxgiLocalCeilingBytes; usage = dxgiLocalBytes; return false;
    }

    static GraphOp GemvOp(GgufType t) {
        switch (t) {
        case GgufType::Q3_K: return G_Q3K; case GgufType::Q4_K: return G_Q4K;
        case GgufType::Q5_K: return G_Q5K; case GgufType::Q6_K: return G_Q6K;
        case GgufType::Q8_0: return G_Q8_0; case GgufType::F32:  return G_F32;
        // Never silently fall back to the F32 PSO: an unsupported quant would
        // be decoded with the wrong block geometry and mis-removes the device.
        default: return G_COUNT;
        }
    }

    static GraphOp GemvQ8kOp(GgufType t) {
        switch (t) {
        case GgufType::Q3_K: return G_Q3K_Q8K; case GgufType::Q4_K: return G_Q4K_Q8K;
        case GgufType::Q5_K: return G_Q5K_Q8K; case GgufType::Q6_K: return G_Q6K_Q8K;
        default: return G_COUNT;
        }
    }

    bool CreateGraphResources(std::string& err) {
        // Hard budget guard: projected DXGI local must not exceed the verifier
        // cap (3.95 GiB) or the adapter's reported local budget.
        uint64_t budget = 0, usage = 0;
        AdapterBudget(budget, usage);
        dxgiBudgetValue = budget; dxgiUsageValue = usage;
        uint64_t hardCap = std::min<uint64_t>(kDxgiVerifierCapBytes, budget ? budget : kDxgiVerifierCapBytes);
        // DXGI LOCAL projection counts DEFAULT resources only. graphHelpers /
        // graphFinalRb / graphParam are UPLOAD/READBACK and must not be added
        // here (they are reported by gpuScratchBytes(), not the local cap).
        uint64_t baseProjected = dxgiLocalBytes +
            Align((uint64_t)act.total * sizeof(float)) + Align(stateBytes) +
            Align(kvBytes) + Align(kQ8ActBytes) + expertCache.residentBytes();
        if (baseProjected > hardCap) {
            err = "GPU graph exceeds DXGI hard cap: projected=" + std::to_string(baseProjected) +
                  " cap=" + std::to_string(hardCap);
            Note(err); return false;
        }
        uint64_t projected = baseProjected;
        specStateSlots = 0;
        specStateStrideBytes = stateBytes ? Align(stateBytes) : 0ull;
        specMaxBatch = 0;
        if (graphModel.isMoe && specStateStrideBytes > 0) {
            const uint64_t avail = (hardCap > baseProjected) ? (hardCap - baseProjected) : 0ull;
            const uint32_t wantSlots = std::min<uint32_t>(kSpecMaxBatch - 1u, 1u);
            const uint32_t fitSlots = (uint32_t)(avail / specStateStrideBytes);
            specStateSlots = std::min(wantSlots, fitSlots);
            if (specStateSlots >= 1u) {
                specMaxBatch = std::min(act.specMaxBatch, specStateSlots + 1u);
                projected += (uint64_t)specStateSlots * specStateStrideBytes;
            }
        }

        D3D12_ROOT_PARAMETER gp[6]{};
        gp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;    gp[0].Descriptor.ShaderRegister = 0;
        gp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;    gp[1].Descriptor.ShaderRegister = 0;
        gp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;    gp[2].Descriptor.ShaderRegister = 1;
        gp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;    gp[3].Descriptor.ShaderRegister = 0;
        gp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;    gp[4].Descriptor.ShaderRegister = 1;
        gp[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;    gp[5].Descriptor.ShaderRegister = 2;
        D3D12_ROOT_SIGNATURE_DESC grsd{}; grsd.NumParameters = 6; grsd.pParameters = gp;
        ComPtr<ID3DBlob> gb, ge;
        if (FAILED(D3D12SerializeRootSignature(&grsd, D3D_ROOT_SIGNATURE_VERSION_1, &gb, &ge)) ||
            FAILED(dev->CreateRootSignature(0, gb->GetBufferPointer(), gb->GetBufferSize(),
                                            IID_PPV_ARGS(&graphRoot)))) {
            err = "graph root signature failed"; Note(err); return false;
        }

        graphAct = MakeBuffer((uint64_t)act.total * sizeof(float), D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        graphState = MakeBuffer(stateBytes, D3D12_HEAP_TYPE_DEFAULT,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        graphKv = MakeBuffer(kvBytes, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        graphQ8Act = MakeBuffer(kQ8ActBytes, D3D12_HEAP_TYPE_DEFAULT,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        graphHelpers = MakeBuffer(hFloats * sizeof(float), D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        const uint64_t finalRbCount = (graphModel.isMoe && act.specMaxBatch > 0u) ? act.specMaxBatch : 1ull;
        graphFinalRb = MakeBuffer(finalRbCount * (uint64_t)act.nEmb * sizeof(float), D3D12_HEAP_TYPE_READBACK,
                                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        graphParam = MakeBuffer((uint64_t)kMaxGraphParams * PARAM_SLOT_STRIDE, D3D12_HEAP_TYPE_UPLOAD,
                                D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        if (specStateSlots > 0u && specStateStrideBytes > 0ull) {
            graphSpecState = MakeBuffer((uint64_t)specStateSlots * specStateStrideBytes,
                                        D3D12_HEAP_TYPE_DEFAULT,
                                        D3D12_RESOURCE_STATE_COPY_DEST,
                                        D3D12_RESOURCE_FLAG_NONE);
            if (!graphSpecState) {
                specStateSlots = 0;
                specMaxBatch = 0;
                projected = baseProjected;
            }
        }
        if (!graphAct || !graphState || !graphKv || !graphQ8Act ||
            !graphHelpers || !graphFinalRb || !graphParam) {
            err = "GPU graph buffer creation failed"; Note(err); return false;
        }
        q8ActIsSrv = false;
        // Fallback readback: explicitly committed, exact n_embd*4 bytes, no
        // MakeBuffer 64 KiB rounding and no descriptor heap.
        {
            D3D12_HEAP_PROPERTIES rh{};
            rh.Type = D3D12_HEAP_TYPE_READBACK;
            rh.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
            rh.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
            D3D12_RESOURCE_DESC rr{};
            rr.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            rr.Width = (UINT64)act.nEmb * sizeof(float);
            rr.Height = 1; rr.DepthOrArraySize = 1; rr.MipLevels = 1;
            rr.Format = DXGI_FORMAT_UNKNOWN; rr.SampleDesc.Count = 1;
            rr.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rr.Flags = D3D12_RESOURCE_FLAG_NONE;
            if (FAILED(dev->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &rr,
                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&graphFinalRbAlt)))) {
                err = "fallback readback CreateCommittedResource failed"; Note(err); return false;
            }
        }
        void* hp = nullptr;
        if (FAILED(graphHelpers->Map(0, nullptr, &hp))) { err = "helpers Map failed"; return false; }
        memcpy(hp, helperHost.data(), helperHost.size() * sizeof(float));
        if (graphModel.isMoe) {
            graphHelpersMapped = hp;
        } else {
            graphHelpers->Unmap(0, nullptr);
        }
        std::vector<float>().swap(helperHost); // free duplicate ~3.1 MiB CPU copy immediately

        // Persistently map graphParam UPLOAD buffer (eliminates ~650 Map/Unmaps per token).
        if (FAILED(graphParam->Map(0, nullptr, &graphParamMapped)) || !graphParamMapped) {
            err = "graphParam persistent Map failed"; Note(err); return false;
        }
        if (graphModel.isMoe || cpuEmbedPtr != nullptr) {
            graphEmbedUp = MakeBuffer(65536ull, D3D12_HEAP_TYPE_UPLOAD,
                                      D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
            graphRouterRb = MakeBuffer(4096ull, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            if (!graphEmbedUp || !graphRouterRb) {
                err = "MoE/CPU-embed staging buffer creation failed"; Note(err); return false;
            }
            if (FAILED(graphEmbedUp->Map(0, nullptr, &graphEmbedUpMapped)) || !graphEmbedUpMapped) {
                err = "graphEmbedUp Map failed"; Note(err); return false;
            }
        }

        // No CreatePipelineLibrary / GetCachedBlob: one PSO per CSO, once.
        for (int i = 0; i < (int)G_COUNT; ++i) {
            std::string path = cfg.shaderDir + "/" + GraphCsoName((GraphOp)i);
            std::vector<char> bytes = ReadCso(path);
            if (bytes.empty()) {
                if (!graphModel.isMoe && (i == (int)G_MOE_ROUTER || i == (int)G_MOE_ROUTER_CACHED || i == (int)G_MOE_ACCUM))
                    continue;
                err = "missing graph CSO: " + path; Note(err); return false;
            }
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
            pd.pRootSignature = graphRoot.Get();
            pd.CS = { bytes.data(), bytes.size() };
            if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&graphPso[i])))) {
                err = "graph PSO failed: " + path; Note(err); return false;
            }
        }
        BuildCachedWeights();
        // Non-fatal GPU hardware timestamp query heap (18 slots = 144 B) for exact
        // per-token GEMV vs non-GEMV timing breakdown.
        if (queue && SUCCEEDED(queue->GetTimestampFrequency(&tsFreq)) && tsFreq > 0) {
            D3D12_QUERY_HEAP_DESC qhd{};
            qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
            qhd.Count = 24u;
            tsRb = MakeBuffer(24u * sizeof(UINT64), D3D12_HEAP_TYPE_READBACK,
                              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            if (tsRb && SUCCEEDED(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&tsHeap)))) {
                tsReady = true;
            }
        }
        dxgiLocalBytes = projected;
        graphReady = true;
        return true;
    }

    // Record one graph dispatch. `needBarrier` emits a global UAV barrier before
    // this op; consecutive independent dispatches pass needBarrier=false so they
    // execute concurrently without draining all CUs.
    void GrDispatch(GraphOp op, uint32_t groups, const uint32_t* par,
                    D3D12_GPU_VIRTUAL_ADDRESS srv0, D3D12_GPU_VIRTUAL_ADDRESS srv1,
                    D3D12_GPU_VIRTUAL_ADDRESS uav0, D3D12_GPU_VIRTUAL_ADDRESS uav1,
                    D3D12_GPU_VIRTUAL_ADDRESS uav2, bool ignoreOpLimit = false,
                    bool needBarrier = true) {
        if (!ignoreOpLimit && kDebugOpLimit != 0u && graphDispatchesToken >= kDebugOpLimit) {
            BLogF("DISPATCH SKIP n=%u op=%s", graphDispatchesToken, GraphOpName(op));
            return;   // no barrier, no param write, no Dispatch
        }
        if (op < 0 || op >= G_COUNT || !graphPso[op]) { Note("graph PSO unavailable"); return; }
        if (groups == 0u || groups > kMaxDispatchGroups) {
            Note("dispatch groups exceed D3D12 limit (65535)"); return;
        }
        if (needBarrier) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            b.UAV.pResource = nullptr;
            list->ResourceBarrier(1, &b);
            ++graphBarriersToken;
        }
        if (graphParamSlot >= kMaxGraphParams) { Note("graph param overflow"); return; }
        if (!graphParamMapped) { Note("graphParam not mapped"); return; }
        uint64_t pPar = (uint64_t)graphParamSlot * PARAM_SLOT_STRIDE; // 256-B root CBV align
        memcpy((uint8_t*)graphParamMapped + (size_t)pPar, par, 16u * sizeof(uint32_t));
        list->SetComputeRootSignature(graphRoot.Get());
        list->SetPipelineState(graphPso[op].Get());
        list->SetComputeRootConstantBufferView(0, graphParam->GetGPUVirtualAddress() + pPar);
        list->SetComputeRootShaderResourceView(1, srv0);
        list->SetComputeRootShaderResourceView(2, srv1);
        list->SetComputeRootUnorderedAccessView(3, uav0);
        list->SetComputeRootUnorderedAccessView(4, uav1);
        list->SetComputeRootUnorderedAccessView(5, uav2);
        if (GpuTraceEnabled())
            BLogF("DISPATCH %-12s groups=%u P=(%u,%u,%u,%u) Q=(%u,%u) R=(%u,%u,%u,%u) "
                  "S=(%u,%u,%u,%u) srv1=%llu uav0=%llu uav1=%llu uav2=%llu",
                  GraphOpName(op), groups, par[0], par[1], par[2], par[3],
                  par[4], par[5], par[8], par[9], par[10], par[11],
                  par[12], par[13], par[14], par[15],
                  (unsigned long long)srv1, (unsigned long long)uav0,
                  (unsigned long long)uav1, (unsigned long long)uav2);
        list->Dispatch(groups, 1, 1);
        ++graphParamSlot;
        ++graphDispatchesToken;
    }

    // Pre-quantize Act[xOff .. xOff + n) into graphQ8Act ONCE per unique activation
    // vector, then transition graphQ8Act UAV -> NON_PIXEL_SHADER_RESOURCE (t1).
    // Returns true if a barrier+quantize ran (caller needs no extra UAV barrier).
    bool EnsureQ8Act(uint32_t xOff, uint32_t n, uint64_t wGva, uint64_t hGva,
                     uint64_t aGva, uint64_t sGva, uint64_t kVa, bool needActBarrier) {
        if (lastQ8ActOff == xOff && q8ActIsSrv) return false;
        const uint32_t blocks = n / 256u;
        if (blocks == 0u || blocks > kQ8ActMaxBlocks) {
            Note("Q8Act block count out of bounds"); return false;
        }
        if (needActBarrier || q8ActIsSrv) {
            D3D12_RESOURCE_BARRIER bars[2]{};
            UINT nb = 0;
            if (needActBarrier) {
                bars[nb].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                bars[nb].UAV.pResource = nullptr;
                ++nb;
            }
            if (q8ActIsSrv) {
                bars[nb].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                bars[nb].Transition.pResource = graphQ8Act.Get();
                bars[nb].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                bars[nb].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                ++nb;
                q8ActIsSrv = false;
            }
            list->ResourceBarrier(nb, bars);
            ++graphBarriersToken;
        }
        uint32_t par[16] = {};
        par[0] = xOff;
        par[1] = 0u;
        GrDispatch(G_QUANT_Q8K, blocks, par, wGva, hGva, aGva, sGva,
                   graphQ8Act->GetGPUVirtualAddress(), false, false);
        {
            D3D12_RESOURCE_BARRIER tb{};
            tb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            tb.Transition.pResource = graphQ8Act.Get();
            tb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            tb.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            list->ResourceBarrier(1, &tb);
            ++graphBarriersToken;
            q8ActIsSrv = true;
        }
        (void)kVa;
        lastQ8ActOff = xOff;
        return true;
    }

    void GrGemvCached(const CachedWeight& cw, uint32_t xOff, uint32_t n,
                      uint32_t outOff, uint32_t rows, bool needBarrier,
                      uint64_t wGva, uint64_t hGva, uint64_t aGva,
                      uint64_t sGva, uint64_t kVa) {
        if (!cw.valid) { Note("graph GEMV weight missing: " + cw.name); return; }
        if ((uint64_t)xOff + n > act.total || (uint64_t)outOff + rows > act.total) {
            Note("graph GEMV Act bounds: " + cw.name); return;
        }
        const GgufType type = cw.type;
        const bool isKQuant = type == GgufType::Q3_K || type == GgufType::Q4_K ||
                              type == GgufType::Q5_K || type == GgufType::Q6_K;
        const bool supported = isKQuant || type == GgufType::F32 || type == GgufType::Q8_0;
        if (!supported || cw.op >= G_COUNT) {
            Note("unsupported GEMV type: " + cw.name + " type=" + std::to_string((uint32_t)type));
            return;
        }
        const uint32_t be = BlockElems(type), bb = BlockBytesOf(type);
        if (be == 0u || bb == 0u || (n % be) != 0u) {
            Note("GEMV block geometry invalid: " + cw.name); return;
        }
        const uint64_t needBytes = (uint64_t)rows * ((uint64_t)(n / be) * bb);
        if (needBytes > cw.bytes) {
            Note("GEMV weight bounds: " + cw.name); return;
        }
        if (isKQuant) {
            const bool didQuant = EnsureQ8Act(xOff, n, wGva, hGva, aGva, sGva, kVa, needBarrier);
            const GraphOp q8Op = GemvQ8kOp(type);
            if (q8Op >= G_COUNT) { Note("missing Q8K GEMV PSO"); return; }
            uint32_t par[16] = {};
            par[0] = rows;
            par[1] = n / be;
            par[2] = bb;
            par[4] = outOff;
            par[5] = 0u; // Q8Act word offset 0
            GrDispatch(q8Op, (rows + 3u) / 4u, par, cw.gva, graphQ8Act->GetGPUVirtualAddress(),
                       aGva, sGva, kVa, false, didQuant ? false : needBarrier);
        } else {
            const bool tinyF32 = (type == GgufType::F32);
            uint32_t par[16] = {};
            par[0] = rows;
            par[1] = tinyF32 ? n : (n / be);
            par[2] = tinyF32 ? 4u : bb;
            par[4] = outOff;
            par[5] = xOff;
            GrDispatch(tinyF32 ? G_F32_TINY : cw.op, rows, par,
                       cw.gva, hGva, aGva, sGva, kVa, false, needBarrier);
        }
        ++graphMatvecsToken;
    }

    // Dispatch a K-quant or Q8_0 MatVec against an explicit GPU VA (cached MoE expert slot).
    void GrGemvExpertQ8k(uint64_t weightGva, GgufType type, uint32_t xOff, uint32_t n,
                         uint32_t outOff, uint32_t rows, bool needBarrier,
                         uint64_t wGva, uint64_t hGva, uint64_t aGva,
                         uint64_t sGva, uint64_t kVa) {
        if (type == GgufType::Q8_0) {
            if ((n % 32u) != 0u) { Note("MoE Q8_0 expert geometry invalid"); return; }
            uint32_t par[16] = {};
            par[0] = rows;
            par[1] = n / 32u;
            par[2] = 34u;
            par[4] = outOff;
            par[5] = xOff;
            GrDispatch(G_Q8_0, rows, par, weightGva, hGva, aGva, sGva, kVa, false, needBarrier);
            ++graphMatvecsToken;
            return;
        }
        const GraphOp q8Op = GemvQ8kOp(type);
        const uint32_t be = BlockElems(type), bb = BlockBytesOf(type);
        if (q8Op >= G_COUNT || be != 256u || bb == 0u || (n % 256u) != 0u) {
            Note("unsupported MoE expert quant type"); return;
        }
        const bool didQuant = EnsureQ8Act(xOff, n, wGva, hGva, aGva, sGva, kVa, needBarrier);
        uint32_t par[16] = {};
        par[0] = rows;
        par[1] = n / 256u;
        par[2] = bb;
        par[4] = outOff;
        par[5] = 0u;
        GrDispatch(q8Op, (rows + 3u) / 4u, par, weightGva, graphQ8Act->GetGPUVirtualAddress(),
                   aGva, sGva, kVa, false, didQuant ? false : needBarrier);
        ++graphMatvecsToken;
    }

    void GrGemvCachedIndirectQ8k(uint64_t poolBaseGpu, GgufType type, uint32_t slotOffActIdx,
                                 uint32_t wInnerByteOff, uint32_t xOff, uint32_t n,
                                 uint32_t outOff, uint32_t rows, bool needBarrier,
                                 uint64_t wGva, uint64_t hGva, uint64_t aGva,
                                 uint64_t sGva, uint64_t kVa) {
        const GraphOp q8Op = GemvQ8kOp(type);
        const uint32_t be = BlockElems(type), bb = BlockBytesOf(type);
        if (q8Op >= G_COUNT || be != 256u || bb == 0u || (n % 256u) != 0u || !poolBaseGpu) {
            Note("unsupported indirect cached MoE expert type"); return;
        }
        const bool didQuant = EnsureQ8Act(xOff, n, wGva, hGva, aGva, sGva, kVa, needBarrier);
        uint32_t par[16] = {};
        par[0] = rows;
        par[1] = n / 256u;
        par[2] = bb;
        par[3] = wInnerByteOff;
        par[4] = outOff;
        par[5] = 0u;
        par[6] = slotOffActIdx;
        par[7] = 1u;
        GrDispatch(q8Op, (rows + 3u) / 4u, par, poolBaseGpu, graphQ8Act->GetGPUVirtualAddress(),
                   aGva, sGva, kVa, false, didQuant ? false : needBarrier);
        ++graphMatvecsToken;
    }
#endif

    ~Impl() {
        expertPool.Wipe();
        expertCache.Wipe();
#ifdef _WIN32
        WaitGpu();
        if (graphHelpersMapped && graphHelpers) {
            graphHelpers->Unmap(0, nullptr);
            graphHelpersMapped = nullptr;
        }
        if (graphEmbedUpMapped && graphEmbedUp) {
            graphEmbedUp->Unmap(0, nullptr);
            graphEmbedUpMapped = nullptr;
        }
        if (graphParamMapped && graphParam) {
            graphParam->Unmap(0, nullptr);
            graphParamMapped = nullptr;
        }
        if (event) CloseHandle(event);
#endif
    }
};

D3D12ComputeBackend::D3D12ComputeBackend() : impl_(new Impl) {}
D3D12ComputeBackend::~D3D12ComputeBackend() = default;

bool D3D12ComputeBackend::Initialize(const D3D12BackendConfig& cfg, std::string& err) {
    impl_->cfg = cfg;
#ifdef _WIN32
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) {
        impl_->err = "CreateDXGIFactory2 failed"; err = impl_->err; return false;
    }
    ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(factory->EnumAdapters1(0, &adapter))) {
        impl_->err = "EnumAdapters1 failed"; err = impl_->err; return false;
    }
    // Optional DXGI 1.4 budget telemetry; failure is non-fatal (locked ceiling).
    adapter->QueryInterface(IID_PPV_ARGS(&impl_->adapter3));
    // Higher feature levels fail on the target with 0x887A0004.
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&impl_->dev)))) {
        impl_->err = "D3D12CreateDevice(FL11_0) failed (0x887A0004?)"; err = impl_->err; return false;
    }
    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    if (FAILED(impl_->dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&impl_->queue))) ||
        FAILED(impl_->dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&impl_->alloc))) ||
        FAILED(impl_->dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&impl_->allocOverlap))) ||
        FAILED(impl_->dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                                             impl_->alloc.Get(), nullptr, IID_PPV_ARGS(&impl_->list))) ||
        FAILED(impl_->dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&impl_->fence)))) {
        impl_->err = "D3D12 queue/list/fence creation failed"; err = impl_->err; return false;
    }
    impl_->list->Close();
    impl_->event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!impl_->event) { impl_->err = "CreateEvent failed"; err = impl_->err; return false; }

    D3D12_ROOT_PARAMETER p[4]{};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[0].Descriptor.ShaderRegister = 0;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[1].Descriptor.ShaderRegister = 1;
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[2].Descriptor.ShaderRegister = 0;
    p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p[3].Descriptor.ShaderRegister = 0;
    D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 4; rsd.pParameters = p;
    ComPtr<ID3DBlob> blob, errBlob;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errBlob)) ||
        FAILED(impl_->dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                               IID_PPV_ARGS(&impl_->root)))) {
        impl_->err = "root signature failed"; err = impl_->err; return false;
    }
    impl_->gpu = true;
#else
    impl_->err = "D3D12 is unavailable on this platform; using portable CPU reference";
    err = impl_->err;
#endif
    impl_->initialized = true;
    return true;
}

bool D3D12ComputeBackend::BindModel(const GgufFile& gguf, const ArenaPlan& plan, std::string& err) {
    if (!impl_->initialized) { err = "not initialized"; return false; }
    auto tBind0 = std::chrono::steady_clock::now();
    impl_->ref.clear();
    impl_->weightCpuBase = nullptr;
    impl_->weightHeapBytes = plan.gpuBytes;

#ifdef _WIN32
    impl_->weights.clear();
    if (!impl_->gpu) { err = impl_->err; return false; }
    const bool useDefaultHeap =
        impl_->cfg.gpuAuthoritative &&
        (impl_->cfg.weightHeap == D3D12BackendConfig::WeightHeap::DefaultHeapL0);
    if (!impl_->cfg.gpuAuthoritative &&
        impl_->cfg.weightHeap == D3D12BackendConfig::WeightHeap::DefaultHeapL0) {
        impl_->err = "D3D12_HEAP_TYPE_DEFAULT rejected: CPU-authoritative reference "
                     "requires CPU-visible L0 WRITE_BACK (dead-end #16/#17); "
                     "no duplicate CPU mirror allowed";
        err = impl_->err; return false;
    }
    uint64_t heapBytes = Impl::Align(plan.gpuBytes);
    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = heapBytes;
    if (useDefaultHeap) {
        hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
        hd.Properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        hd.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    } else {
        hd.Properties.Type = D3D12_HEAP_TYPE_CUSTOM;
        hd.Properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        hd.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    }
    hd.Properties.CreationNodeMask = 1;
    hd.Properties.VisibleNodeMask = 1;
    hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
    if (FAILED(impl_->dev->CreateHeap(&hd, IID_PPV_ARGS(&impl_->weightHeap)))) {
        impl_->err = "CreateHeap(weight) failed for " + std::to_string(heapBytes) + " bytes";
        err = impl_->err; return false;
    }
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = heapBytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    const D3D12_RESOURCE_STATES initWeightState =
        useDefaultHeap ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON;
    if (FAILED(impl_->dev->CreatePlacedResource(impl_->weightHeap.Get(), 0, &rd,
                                                  initWeightState, nullptr,
                                                  IID_PPV_ARGS(&impl_->weightBuffer)))) {
        impl_->err = "CreatePlacedResource(weight heap) failed"; err = impl_->err; return false;
    }
    constexpr uint64_t kStageBytes = 16ull * 1024 * 1024;
    ComPtr<ID3D12Resource> uploadStage;
    uint8_t* stagePtr = nullptr;
    uint64_t stageUsed = 0;
    struct StageCopy { uint64_t dstOff; uint64_t srcOff; uint64_t bytes; };
    std::vector<StageCopy> stageCopies;
    auto flushStage = [&]() -> bool {
        if (stageCopies.empty()) return true;
        if (!impl_->BeginCmdList()) { impl_->err = "staging BeginCmdList failed"; return false; }
        for (const auto& sc : stageCopies) {
            impl_->list->CopyBufferRegion(impl_->weightBuffer.Get(), sc.dstOff,
                                          uploadStage.Get(), sc.srcOff, sc.bytes);
        }
        if (!impl_->SubmitCmdList(false)) { impl_->err = "staging SubmitCmdList failed"; return false; }
        stageCopies.clear();
        stageUsed = 0;
        return true;
    };
    if (useDefaultHeap) {
        uploadStage = impl_->MakeBuffer(kStageBytes, D3D12_HEAP_TYPE_UPLOAD,
                                        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        void* sp = nullptr;
        if (!uploadStage || FAILED(uploadStage->Map(0, nullptr, &sp)) || !sp) {
            impl_->err = "staging upload buffer failed"; err = impl_->err; return false;
        }
        stagePtr = (uint8_t*)sp;
    } else {
        void* mapped = nullptr;
        if (FAILED(impl_->weightBuffer->Map(0, nullptr, &mapped))) {
            impl_->err = "weight heap Map failed"; err = impl_->err; return false;
        }
        impl_->weightCpuBase = (uint8_t*)mapped;
    }
#else
    // Local portable fallback: keep a byte vector per tensor so tests can run
    // without D3D12. This path is never used on the console.
    impl_->localBlobs.clear();
    impl_->localBlobs.resize(plan.entries.size());
#endif

#ifdef _WIN32
    // Load verified CSOs once (no CreatePipelineLibrary / GetCachedBlob).
    for (auto t : { GgufType::Q3_K, GgufType::Q4_K, GgufType::Q5_K,
                    GgufType::Q6_K, GgufType::Q8_0, GgufType::F32 }) {
        const char* name = CsoForType(t, impl_->cfg.usePaddedQ3K);
        if (!name) continue;
        std::string path = impl_->cfg.shaderDir + "/" + name;
        std::vector<char> bytes = Impl::ReadCso(path);
        if (bytes.empty()) { impl_->err = "missing CSO: " + path; err = impl_->err; return false; }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = impl_->root.Get();
        pd.CS = { bytes.data(), bytes.size() };
        ComPtr<ID3D12PipelineState> pso;
        if (FAILED(impl_->dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) {
            impl_->err = "CreateComputePipelineState failed: " + path; err = impl_->err; return false;
        }
        impl_->psos[(int)t] = pso;
    }
    {
        std::string path = impl_->cfg.shaderDir + "/f32_tiny.cso";
        std::vector<char> bytes = Impl::ReadCso(path);
        if (bytes.empty()) { impl_->err = "missing CSO: " + path; err = impl_->err; return false; }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = impl_->root.Get();
        pd.CS = { bytes.data(), bytes.size() };
        if (FAILED(impl_->dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&impl_->f32TinyPso)))) {
            impl_->err = "CreateComputePipelineState failed: " + path; err = impl_->err; return false;
        }
    }

    if (!impl_->cfg.gpuAuthoritative) {
        // Exact compact scratch bounds from the GGUF plan (legacy path only).
        impl_->compactOutFloats = 0;
        impl_->compactXFloats = 0;
        for (const auto& e : plan.entries) {
            if (!IsProjectionWeight(e.name.c_str())) continue;
            uint64_t r = 1, c = 1;
            if (e.dims.size() == 1) c = e.dims[0];
            else if (e.dims.size() >= 2) { c = e.dims[0]; r = e.dims[1]; }
            impl_->compactOutFloats += r;
            impl_->compactXFloats += c;
        }
        impl_->compactOutFloats = std::max<uint64_t>(impl_->compactOutFloats, 12288);
        impl_->compactXFloats = std::max<uint64_t>(impl_->compactXFloats, 12288);

        impl_->xBuf = impl_->MakeBuffer(impl_->compactXFloats * sizeof(float),
                                         D3D12_HEAP_TYPE_UPLOAD,
                                         D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        impl_->paramBuf = impl_->MakeBuffer((uint64_t)impl_->cfg.maxGpuGemvsPerStep * PARAM_SLOT_STRIDE,
                                             D3D12_HEAP_TYPE_UPLOAD,
                                             D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        uint64_t outBytes = impl_->compactOutFloats * sizeof(float);
        impl_->outBuf = impl_->MakeBuffer(outBytes, D3D12_HEAP_TYPE_DEFAULT,
                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        impl_->rbBuf = impl_->MakeBuffer(outBytes, D3D12_HEAP_TYPE_READBACK,
                                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        if (!impl_->xBuf || !impl_->paramBuf || !impl_->outBuf || !impl_->rbBuf) {
            impl_->err = "scratch buffer creation failed"; err = impl_->err; return false;
        }
        impl_->dxgiLocalBytes = heapBytes + Impl::Align(outBytes);
    } else {
        impl_->compactOutFloats = 0;
        impl_->compactXFloats = 0;
        impl_->dxgiLocalBytes = heapBytes;
    }
#endif

    size_t blobIndex = 0;
    for (const auto& e : plan.entries) {
        // CPU_RAM (Q6_K output.weight) and legacy LM_HEAD_PLACEHOLDER entries
        // are consumed directly from the StaticArena CPU view; never duplicate
        // them into the GPU DEFAULT heap or the compact dispatch scratch.
        if (e.target != Placement::GPU_DEFAULT) continue;
        const GgufTensor* t = gguf.Find(e.name);
        if (!t || !e.size) continue;
        // Authoritative type from the live plan (live GGUF header), used by
        // the GPU step to reject an EMBED dispatch the shader cannot decode.
        if (e.name == "token_embd.weight") impl_->embedType = e.type;
        uint32_t rows = 1, cols = 1;
        if (t->dims.size() == 1) cols = (uint32_t)t->dims[0];
        else if (t->dims.size() >= 2) { cols = (uint32_t)t->dims[0]; rows = (uint32_t)t->dims[1]; }
        Impl::RefWeight w;
        w.type = t->type; w.rows = rows; w.cols = cols; w.bytes = e.size;
#ifdef _WIN32
        w.gva = impl_->weightBuffer->GetGPUVirtualAddress() + e.arenaOffset;
        if (useDefaultHeap) {
            w.cpu = nullptr;
            const uint8_t* mem = gguf.TensorData(*t);
            uint64_t rem = e.size, off = 0;
            while (rem > 0) {
                if (stageUsed == kStageBytes && !flushStage()) { err = impl_->err; return false; }
                const uint64_t avail = kStageBytes - stageUsed;
                const uint64_t chunk = std::min<uint64_t>(rem, avail);
                if (mem) {
                    memcpy(stagePtr + stageUsed, mem + off, (size_t)chunk);
                } else if (!gguf.ReadTensorAt(*t, off, stagePtr + stageUsed, (size_t)chunk)) {
                    impl_->err = "weight read failed: " + e.name +
                                 " (winerr=" + std::to_string(gguf.mapped().lastError()) +
                                 " off=" + std::to_string(gguf.dataStart() + t->offset + off) +
                                 " n=" + std::to_string(chunk) + ")";
                    err = impl_->err; return false;
                }
                stageCopies.push_back({ e.arenaOffset + off, stageUsed, chunk });
                stageUsed += chunk;
                off += chunk;
                rem -= chunk;
                if (stageUsed == kStageBytes && !flushStage()) { err = impl_->err; return false; }
            }
        } else {
            w.cpu = impl_->weightCpuBase + e.arenaOffset;
            if (!gguf.ReadTensor(*t, (uint8_t*)w.cpu, (size_t)e.size)) {
                impl_->err = "weight read failed: " + e.name +
                             " (winerr=" + std::to_string(gguf.mapped().lastError()) +
                             " off=" + std::to_string(gguf.dataStart() + t->offset) +
                             " n=" + std::to_string(e.size) + ")";
                err = impl_->err; return false;
            }
        }
        impl_->weights[e.name] = { w.gva, e.size, CsoForType(t->type, impl_->cfg.usePaddedQ3K) };
#else
        auto& blob = impl_->localBlobs[blobIndex++];
        blob.resize((size_t)e.size);
        if (!gguf.ReadTensor(*t, blob.data(), blob.size())) {
            impl_->err = "weight read failed: " + e.name; err = impl_->err; return false;
        }
        w.bytes = blob.size();
        // Stable storage owned by Impl for local tests.
        w.local = std::move(blob);
#endif
        impl_->ref[e.name] = std::move(w);
    }
#ifdef _WIN32
    if (useDefaultHeap) {
        if (!flushStage()) { err = impl_->err; return false; }
        uploadStage->Unmap(0, nullptr);
        uploadStage.Reset();
        if (!impl_->BeginCmdList()) { impl_->err = "weight barrier BeginCmdList failed"; err = impl_->err; return false; }
        D3D12_RESOURCE_BARRIER wb{};
        wb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        wb.Transition.pResource = impl_->weightBuffer.Get();
        wb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        wb.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        impl_->list->ResourceBarrier(1, &wb);
        if (!impl_->SubmitCmdList(false)) { impl_->err = "weight barrier SubmitCmdList failed"; err = impl_->err; return false; }
    }
#endif
    // GPU-authoritative graph (default OFF). Old path above is byte-identical
    // when the flag is false: no extra allocations, no helper build, no PSOs.
    if (impl_->cfg.gpuAuthoritative) {
        if (!impl_->graphModelSet) {
            impl_->err = "gpuAuthoritative requires SetModelConfig() before BindModel";
            err = impl_->err; return false;
        }
        impl_->ComputeGraphLayout();
        if (!impl_->BuildHelpers(gguf, err)) { impl_->Note(err); return false; }
#ifdef _WIN32
        if (!impl_->CreateGraphResources(err)) { impl_->Note(err); return false; }
#endif
    }

    impl_->bindMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tBind0).count();
    impl_->bound = true;
    return true;
}

void D3D12ComputeBackend::SetCpuEmbedSource(const uint8_t* ptr, uint64_t bytes, GgufType type) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->cpuEmbedPtr = ptr;
    impl_->cpuEmbedBytes = bytes;
    impl_->cpuEmbedType = type;
    impl_->embedType = type;
}

void D3D12ComputeBackend::ShutdownMoe() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->expertPool.Wipe();
    impl_->expertCache.Wipe();
    impl_->boundXmoe = nullptr;
    impl_->cpuEmbedPtr = nullptr;
    impl_->cpuEmbedBytes = 0;
    impl_->cpuEmbedType = GgufType::UNKNOWN;
    impl_->moeStepMissedBytes = 0;
    impl_->moeStepHits = 0;
    impl_->moeStepMisses = 0;
}

bool D3D12ComputeBackend::BindXmoeModel(const slotb::XmoeFile& xmoe, const ArenaPlan& plan,
                                        std::string& err, uint32_t smallCacheSlots,
                                        uint32_t largeCacheSlots) {
    if (!impl_->initialized) { err = "not initialized"; return false; }
    auto tBind0 = std::chrono::steady_clock::now();
    impl_->ref.clear();
    impl_->weightCpuBase = nullptr;
    impl_->weightHeapBytes = plan.gpuBytes;
    impl_->boundXmoe = &xmoe;
    impl_->hostMoeSource.owner = impl_.get();

    // Inspect .xmoe triple sizes to parameterize the three-size-class cache:
    //   Class 0 (Small): <= 1,507,328 B (32 layers)
    //   Class 1 (Med):   <= 1,769,472 B (7 layers)
    //   Class 2 (Large): >  1,769,472 B (1 layer @ 2.16 MB)
    const auto& xh = xmoe.header();
    constexpr uint32_t kSmallClassCap = 1507328u;
    constexpr uint32_t kMedClassCap   = 1769472u;
    uint32_t smallCount = 0, medCount = 0, largeCount = 0;
    uint32_t smallMax = 0, medMax = 0, largeMax = 0;
    for (uint32_t il = 0; il < xh.layers; ++il) {
        for (uint32_t ie = 0; ie < xh.experts; ++ie) {
            const uint32_t tb = xmoe.tripleBytes(il, ie);
            if (!tb) continue;
            if (tb <= kSmallClassCap) {
                ++smallCount;
                smallMax = std::max(smallMax, tb);
            } else if (tb <= kMedClassCap) {
                ++medCount;
                medMax = std::max(medMax, tb);
            } else {
                ++largeCount;
                largeMax = std::max(largeMax, tb);
            }
        }
    }
    uint32_t wantSmall = smallCacheSlots;
    uint32_t wantMed   = medCount ? largeCacheSlots : 0u;
    uint32_t wantLarge = largeCount ? 28u : 0u;
    if (medCount == 0 && largeCount > 0) {
        wantMed = 0;
        wantLarge = largeCacheSlots;
    }
    uint32_t useSmallMax = smallMax ? smallMax : (medMax ? medMax : largeMax);
    uint32_t useSmallSlots = smallCount ? std::min<uint32_t>(wantSmall, smallCount) : 0u;
    uint32_t useMedMax = medMax;
    uint32_t useMedSlots = medCount ? std::min<uint32_t>(wantMed, medCount) : 0u;
    uint32_t useLargeMax = largeMax;
    uint32_t useLargeSlots = largeCount ? std::min<uint32_t>(wantLarge, largeCount) : 0u;
    if (useSmallSlots == 0 && useMedSlots > 0) {
        useSmallMax = useMedMax; useSmallSlots = useMedSlots;
        useMedMax = 0; useMedSlots = 0;
    }
    if (useSmallSlots == 0 && useLargeSlots > 0) {
        useSmallMax = useLargeMax; useSmallSlots = useLargeSlots;
        useLargeMax = 0; useLargeSlots = 0;
    }
    const uint32_t maxAny = std::max({useSmallMax, useMedMax, useLargeMax});
    const uint32_t bounceBytes = std::max<uint32_t>(8u * 1024u * 1024u,
        8u * ((maxAny + 4095u) / 4096u * 4096u));
    impl_->layerPoolClass.assign(xh.layers, 0u);
    for (uint32_t il = 0; il < xh.layers; ++il) {
        const auto* e0 = xmoe.Entry(il, 0u);
        const uint32_t tb = e0 ? (e0->gate + e0->up + e0->down) : 0u;
        if (useSmallSlots > 0u && tb <= useSmallMax) impl_->layerPoolClass[il] = 0u;
        else if (useMedSlots > 0u && tb <= useMedMax) impl_->layerPoolClass[il] = 1u;
        else if (useLargeSlots > 0u) impl_->layerPoolClass[il] = 2u;
    }

#ifdef _WIN32
    impl_->weights.clear();
    if (!impl_->gpu) { err = impl_->err; return false; }
    if (!impl_->cfg.gpuAuthoritative) {
        impl_->err = "BindXmoeModel requires gpuAuthoritative=true (HEAP_TYPE_DEFAULT)";
        err = impl_->err; return false;
    }
    uint64_t heapBytes = Impl::Align(plan.gpuBytes ? plan.gpuBytes : 65536ull);
    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = heapBytes;
    hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    hd.Properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    hd.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    hd.Properties.CreationNodeMask = 1;
    hd.Properties.VisibleNodeMask = 1;
    hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
    if (FAILED(impl_->dev->CreateHeap(&hd, IID_PPV_ARGS(&impl_->weightHeap)))) {
        impl_->err = "CreateHeap(xmoe skeleton) failed for " + std::to_string(heapBytes) + " bytes";
        err = impl_->err; return false;
    }
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = heapBytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    if (FAILED(impl_->dev->CreatePlacedResource(impl_->weightHeap.Get(), 0, &rd,
                                                  D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                  IID_PPV_ARGS(&impl_->weightBuffer)))) {
        impl_->err = "CreatePlacedResource(xmoe skeleton) failed"; err = impl_->err; return false;
    }
    constexpr uint64_t kStageBytes = 16ull * 1024 * 1024;
    ComPtr<ID3D12Resource> uploadStage = impl_->MakeBuffer(kStageBytes, D3D12_HEAP_TYPE_UPLOAD,
                                                           D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    void* sp = nullptr;
    if (!uploadStage || FAILED(uploadStage->Map(0, nullptr, &sp)) || !sp) {
        impl_->err = "xmoe staging upload buffer failed"; err = impl_->err; return false;
    }
    uint8_t* stagePtr = (uint8_t*)sp;
    uint64_t stageUsed = 0;
    struct StageCopy { uint64_t dstOff; uint64_t srcOff; uint64_t bytes; };
    std::vector<StageCopy> stageCopies;
    auto flushStage = [&]() -> bool {
        if (stageCopies.empty()) return true;
        if (!impl_->BeginCmdList()) { impl_->err = "xmoe staging BeginCmdList failed"; return false; }
        for (const auto& sc : stageCopies) {
            impl_->list->CopyBufferRegion(impl_->weightBuffer.Get(), sc.dstOff,
                                          uploadStage.Get(), sc.srcOff, sc.bytes);
        }
        if (!impl_->SubmitCmdList(false)) { impl_->err = "xmoe staging SubmitCmdList failed"; return false; }
        stageCopies.clear();
        stageUsed = 0;
        return true;
    };

    for (auto t : { GgufType::Q3_K, GgufType::Q4_K, GgufType::Q5_K,
                    GgufType::Q6_K, GgufType::Q8_0, GgufType::F32 }) {
        const char* name = CsoForType(t, impl_->cfg.usePaddedQ3K);
        if (!name) continue;
        std::string path = impl_->cfg.shaderDir + "/" + name;
        std::vector<char> bytes = Impl::ReadCso(path);
        if (bytes.empty()) { impl_->err = "missing CSO: " + path; err = impl_->err; return false; }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = impl_->root.Get();
        pd.CS = { bytes.data(), bytes.size() };
        ComPtr<ID3D12PipelineState> pso;
        if (FAILED(impl_->dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) {
            impl_->err = "CreateComputePipelineState failed: " + path; err = impl_->err; return false;
        }
        impl_->psos[(int)t] = pso;
    }
    {
        std::string path = impl_->cfg.shaderDir + "/f32_tiny.cso";
        std::vector<char> bytes = Impl::ReadCso(path);
        if (bytes.empty()) { impl_->err = "missing CSO: " + path; err = impl_->err; return false; }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = impl_->root.Get();
        pd.CS = { bytes.data(), bytes.size() };
        if (FAILED(impl_->dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&impl_->f32TinyPso)))) {
            impl_->err = "CreateComputePipelineState failed: " + path; err = impl_->err; return false;
        }
    }
    impl_->compactOutFloats = 0;
    impl_->compactXFloats = 0;
    impl_->dxgiLocalBytes = heapBytes;
#else
    impl_->localBlobs.clear();
    impl_->localBlobs.resize(plan.entries.size());
#endif

    size_t blobIndex = 0;
    for (const auto& e : plan.entries) {
        if (e.target != Placement::GPU_DEFAULT) continue;
        const slotb::XmoeSkeletonTensor* st = xmoe.FindSkeleton(e.name);
        if (!st || !e.size) continue;
        if (e.name == "token_embd.weight") impl_->embedType = e.type;
        uint32_t rows = 1, cols = 1;
        if (st->dims.size() == 1) cols = (uint32_t)st->dims[0];
        else if (st->dims.size() >= 2) { cols = (uint32_t)st->dims[0]; rows = (uint32_t)st->dims[1]; }
        Impl::RefWeight w;
        w.type = st->type; w.rows = rows; w.cols = cols; w.bytes = e.size;
#ifdef _WIN32
        w.gva = impl_->weightBuffer->GetGPUVirtualAddress() + e.arenaOffset;
        w.cpu = nullptr;
        uint64_t rem = e.size, off = 0;
        while (rem > 0) {
            if (stageUsed == kStageBytes && !flushStage()) { err = impl_->err; return false; }
            const uint64_t avail = kStageBytes - stageUsed;
            const uint64_t chunk = std::min<uint64_t>(rem, avail);
            std::string rerr;
            if (!xmoe.ReadRange(st->fileOffset + off, stagePtr + stageUsed, (size_t)chunk, &rerr)) {
                impl_->err = "xmoe weight read failed: " + e.name + " (" + rerr + ")";
                err = impl_->err; return false;
            }
            stageCopies.push_back({ e.arenaOffset + off, stageUsed, chunk });
            stageUsed += chunk;
            off += chunk;
            rem -= chunk;
            if (stageUsed == kStageBytes && !flushStage()) { err = impl_->err; return false; }
        }
        impl_->weights[e.name] = { w.gva, e.size, CsoForType(st->type, impl_->cfg.usePaddedQ3K) };
#else
        auto& blob = impl_->localBlobs[blobIndex++];
        blob.resize((size_t)e.size);
        std::string rerr;
        if (!xmoe.ReadRange(st->fileOffset, blob.data(), blob.size(), &rerr)) {
            impl_->err = "xmoe weight read failed: " + e.name + " (" + rerr + ")";
            err = impl_->err; return false;
        }
        w.bytes = blob.size();
        w.local = std::move(blob);
#endif
        impl_->ref[e.name] = std::move(w);
    }

#ifdef _WIN32
    if (!flushStage()) { err = impl_->err; return false; }
    uploadStage->Unmap(0, nullptr);
    uploadStage.Reset();
    if (!impl_->BeginCmdList()) { impl_->err = "xmoe weight barrier BeginCmdList failed"; err = impl_->err; return false; }
    D3D12_RESOURCE_BARRIER wb{};
    wb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    wb.Transition.pResource = impl_->weightBuffer.Get();
    wb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    wb.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    impl_->list->ResourceBarrier(1, &wb);
    if (!impl_->SubmitCmdList(false)) { impl_->err = "xmoe weight barrier SubmitCmdList failed"; err = impl_->err; return false; }
#endif

    if (!impl_->expertPool.Start(xmoe, 8u, &err)) {
        impl_->Note(err);
        return false;
    }
#ifdef _WIN32
    if (useSmallSlots > 0 || useMedSlots > 0 || useLargeSlots > 0) {
        if (!impl_->expertCache.InitializeThreeClass(impl_->dev.Get(), impl_->queue.Get(),
                                                     useSmallMax, useSmallSlots,
                                                     useMedMax, useMedSlots,
                                                     useLargeMax, useLargeSlots,
                                                     bounceBytes, &err)) {
            impl_->Note(err);
            return false;
        }
    }
    if (!impl_->graphModelSet) {
        impl_->err = "BindXmoeModel requires SetModelConfig() before BindXmoeModel";
        err = impl_->err; return false;
    }
    impl_->ComputeGraphLayout();
    if (!impl_->BuildHelpersFromXmoe(xmoe, err)) { impl_->Note(err); return false; }
    if (!impl_->CreateGraphResources(err)) { impl_->Note(err); return false; }
#else
    if (useSmallSlots > 0 || useMedSlots > 0 || useLargeSlots > 0) {
        if (!impl_->expertCache.InitializeHostThreeClass(useSmallMax, useSmallSlots,
                                                         useMedMax, useMedSlots,
                                                         useLargeMax, useLargeSlots,
                                                         bounceBytes, &err)) {
            impl_->Note(err);
            return false;
        }
    }
#endif

    impl_->bindMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tBind0).count();
    impl_->bound = true;
    return true;
}

double D3D12ComputeBackend::nvmeMbs() const {
    return impl_->expertPool.stats().measuredMbs();
}
double D3D12ComputeBackend::expertCacheHitPct() const {
    auto st = impl_->expertCache.stats();
    uint64_t tot = st.hits + st.misses;
    return tot > 0 ? (double)st.hits * 100.0 / (double)tot : 0.0;
}
uint64_t D3D12ComputeBackend::expertCacheHits() const { return impl_->expertCache.stats().hits; }
uint64_t D3D12ComputeBackend::expertCacheMisses() const { return impl_->expertCache.stats().misses; }
uint64_t D3D12ComputeBackend::expertCacheEvictions() const { return impl_->expertCache.stats().evictions; }
uint64_t D3D12ComputeBackend::expertCacheMissedBytes() const { return impl_->moeStepMissedBytes; }
bool D3D12ComputeBackend::nvmeUnbuffered() const { return impl_->expertPool.stats().unbuffered; }
void D3D12ComputeBackend::ResetMoeStepTelemetry() {
    impl_->moeStepMissedBytes = 0;
    impl_->moeStepHits = 0;
    impl_->moeStepMisses = 0;
}
slotb::XmoeFile* D3D12ComputeBackend::boundXmoe() const { return const_cast<slotb::XmoeFile*>(impl_->boundXmoe); }
IMoeExpertSource* D3D12ComputeBackend::moeCpuSource() { return &impl_->hostMoeSource; }

bool D3D12ComputeBackend::GetWeightView(const char* name, WeightView& out) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->ref.find(name);
    if (it == impl_->ref.end()) return false;
    out.cpu = it->second.cpu;
    out.gva = it->second.gva;
    out.bytes = it->second.bytes;
    out.type = it->second.type;
    out.rows = it->second.rows;
    out.cols = it->second.cols;
    return out.cpu != nullptr;
}

bool D3D12ComputeBackend::gpuAvailable() const { return impl_->gpu; }
uint64_t D3D12ComputeBackend::residentWeightBytes() const { return impl_->weightHeapBytes; }
uint32_t D3D12ComputeBackend::residentWeightCount() const { return (uint32_t)impl_->ref.size(); }
uint32_t D3D12ComputeBackend::submissions() const { return impl_->submissions; }
uint32_t D3D12ComputeBackend::gpuGemvDispatches() const { return impl_->gemvDispatches; }
uint32_t D3D12ComputeBackend::parityMismatches() const { return impl_->parityMismatches; }
std::string D3D12ComputeBackend::lastError() const { return impl_->err; }

uint64_t D3D12ComputeBackend::fenceWaitsPerToken() const { return impl_->fenceWaitsToken; }
uint64_t D3D12ComputeBackend::commandListsPerToken() const { return impl_->commandListsToken; }
uint64_t D3D12ComputeBackend::dxgiLocalBytes() const { return impl_->dxgiLocalBytes; }
uint64_t D3D12ComputeBackend::gpuScratchBytes() const {
#ifdef _WIN32
    uint64_t legacy = impl_->outBuf
        ? (uint64_t)impl_->compactXFloats * sizeof(float) +
          2ull * impl_->compactOutFloats * sizeof(float) + 256ull
        : 0ull;
    if (!impl_->graphReady) return legacy;
    // Persisted GPU graph working set (Act/State/KV/Q8Act/Helpers/FinalRb/Params).
    return legacy + Impl::Align((uint64_t)impl_->act.total * sizeof(float)) +
           Impl::Align(impl_->stateBytes) + Impl::Align(impl_->kvBytes) +
           Impl::Align(Impl::kQ8ActBytes) +
           Impl::Align(impl_->hFloats * sizeof(float)) +
           Impl::Align((uint64_t)impl_->act.nEmb * sizeof(float)) +
           Impl::Align((uint64_t)Impl::kMaxGraphParams * PARAM_SLOT_STRIDE);
#else
    return 0;
#endif
}
uint64_t D3D12ComputeBackend::fenceWaitsTotal() const { return impl_->fenceWaitsTotal; }
uint64_t D3D12ComputeBackend::commandListsTotal() const { return impl_->commandListsTotal; }
uint32_t D3D12ComputeBackend::matVecsPerToken() const { return impl_->matVecsToken; }
uint32_t D3D12ComputeBackend::projectionFusionGroupsPerToken() const { return impl_->fusionGroupsToken; }
uint32_t D3D12ComputeBackend::gpuGemvDispatchesPerToken() const { return impl_->gemvDispatchesThisToken; }
double D3D12ComputeBackend::bindMs() const { return impl_->bindMs; }
const char* D3D12ComputeBackend::weightHeapName() const {
    return impl_->cfg.weightHeap == D3D12BackendConfig::WeightHeap::CustomL0WriteBack
         ? "CUSTOM_L0_WRITE_BACK" : "DEFAULT_L0_REJECTED";
}
bool D3D12ComputeBackend::canReserveGpuBytes(uint64_t extraBytes) const {
    return impl_->dxgiLocalBytes <= kDxgiLocalCeilingBytes &&
           extraBytes <= kDxgiLocalCeilingBytes - impl_->dxgiLocalBytes;
}

void D3D12ComputeBackend::BeginFrame() {
    impl_->began = true;
    impl_->fenceMarked = false;
    impl_->slotsUsed = 0;
    impl_->outFloatsUsed = 0;
    impl_->xFloatsUsed = 0;
    impl_->shadow.clear();
    impl_->slotRows.clear();
    impl_->gemvDispatchesThisToken = 0;
    impl_->matVecsToken = 0;
    impl_->fusionGroupsToken = 0;
    impl_->fenceWaitsToken = 0;
    impl_->commandListsToken = 0;
    impl_->fusionValid = false;
    impl_->fusionCount = 0;
    impl_->fusionXOff = 0;
#ifdef _WIN32
    if (impl_->gpu) impl_->BeginCmdList();
#endif
}

void D3D12ComputeBackend::Embed(uint32_t token, float* out, uint32_t n) { impl_->RefEmbed(token, out, n); }

void D3D12ComputeBackend::MatVec(const char* name, const float* x, float* y, uint32_t n, uint32_t m) {
    ++impl_->matVecsToken;
    // CPU reference is ALWAYS computed: qwen35_forward.cpp consumes y
    // immediately in host-side ops. This is the authoritative result.
    impl_->RefMatVec(name, x, y, n, m);
#ifdef _WIN32
    auto it = impl_->weights.find(name);
    auto ri = impl_->ref.find(name);
    const bool tinyF32Legacy = ri != impl_->ref.end() && ri->second.type == GgufType::F32;
    if (impl_->gpu && impl_->cfg.useGpuGemv && n &&
        (tinyF32Legacy || (n % 256u) == 0) && m &&
        impl_->slotsUsed < impl_->cfg.maxGpuGemvsPerStep) {
        if (it != impl_->weights.end() && ri != impl_->ref.end() && it->second.cso &&
            ri->second.type != GgufType::Q8_0) {
            GgufType type = ri->second.type;
            ComPtr<ID3D12PipelineState> chosen;
            if (type == GgufType::F32) chosen = impl_->f32TinyPso;
            else {
                auto ps = impl_->psos.find((int)type);
                if (ps != impl_->psos.end()) chosen = ps->second;
            }
            if (chosen) {
                const bool fused = impl_->cfg.fuseSmallProjections && IsFusedProjection(name) &&
                                   impl_->fusionValid;
                const uint64_t xNeed = fused ? 0 : n;
                if (impl_->outFloatsUsed + m > impl_->compactOutFloats ||
                    impl_->xFloatsUsed + xNeed > impl_->compactXFloats) {
                    impl_->Note("compact scratch overflow; GPU dispatch skipped");
                    impl_->fusionValid = false;
                    return; // CPU result already authoritative in y
                }
                uint32_t slot = impl_->slotsUsed++;
                const uint64_t outBase = impl_->outFloatsUsed;
                impl_->outFloatsUsed += m;
                uint64_t xoff = fused ? impl_->fusionXOff
                                      : impl_->xFloatsUsed * sizeof(float);
                if (!fused) impl_->xFloatsUsed += n;
                if (!fused) {
                    // UPLOAD heap: CPU writes only, so a NULL read range is
                    // correct and avoids a spurious GPU->CPU coherency query.
                    void* xp = nullptr;
                    if (SUCCEEDED(impl_->xBuf->Map(0, nullptr, &xp))) {
                        memcpy((uint8_t*)xp + xoff, x, (size_t)n * sizeof(float));
                        impl_->xBuf->Unmap(0, nullptr);
                    }
                    if (impl_->cfg.fuseSmallProjections && IsFusedProjection(name)) {
                        impl_->fusionValid = true;
                        impl_->fusionCount = 1;
                        impl_->fusionXOff = xoff;
                    } else {
                        impl_->fusionValid = false;
                        impl_->fusionCount = 0;
                    }
                } else {
                    if (++impl_->fusionCount >= 4) {
                        ++impl_->fusionGroupsToken;
                        impl_->fusionValid = false;
                        impl_->fusionCount = 0;
                    }
                }

                void* pp = nullptr;
                const uint64_t pPar = (uint64_t)slot * PARAM_SLOT_STRIDE; // root CBV alignment
                if (SUCCEEDED(impl_->paramBuf->Map(0, nullptr, &pp))) {
                    uint32_t* q = (uint32_t*)((uint8_t*)pp + (size_t)pPar);
                    // Correct block geometry: F32 tiny = n columns/4 B;
                    // K-quants = n/256 blocks of GgufBlockBytes(type).
                    q[0] = m;
                    q[1] = (type == GgufType::F32) ? n : (n / 256u);
                    q[2] = (type == GgufType::F32) ? 4u : GgufBlockBytes(type);
                    if (impl_->cfg.usePaddedQ3K && type == GgufType::Q3_K) q[2] += 2u;
                    q[3] = 0; // debug words off: keep one float per row only
                    q[4] = (uint32_t)outBase; // compact output base (Q.x in HLSL)
                    impl_->paramBuf->Unmap(0, nullptr);
                    impl_->list->SetPipelineState(chosen.Get());
                    impl_->list->SetComputeRootSignature(impl_->root.Get());
                    impl_->list->SetComputeRootShaderResourceView(0, it->second.gva);
                    impl_->list->SetComputeRootShaderResourceView(
                        1, impl_->xBuf->GetGPUVirtualAddress() + xoff);
                    impl_->list->SetComputeRootUnorderedAccessView(
                        2, impl_->outBuf->GetGPUVirtualAddress() + outBase * sizeof(float));
                    impl_->list->SetComputeRootConstantBufferView(
                        3, impl_->paramBuf->GetGPUVirtualAddress() + pPar);
                    // No barrier / copy / execute / wait here. All dispatches
                    // write disjoint outBuf slots, so there is no GPU data
                    // dependency between them and no UAV barrier is needed.
                    impl_->list->Dispatch((m + 63u) / 64u, 1, 1);
                }
                impl_->slotRows.push_back(m);
                impl_->shadow.insert(impl_->shadow.end(), y, y + m);
                ++impl_->gemvDispatches;
                ++impl_->gemvDispatchesThisToken;
            }
        }
    }
#endif
}

void D3D12ComputeBackend::RmsNorm(const char* name, const float* x, float* y, uint32_t n, float eps) {
    impl_->RefNorm(name, x, y, n, eps);
}
void D3D12ComputeBackend::Add(const float* a, const float* b, float* y, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) y[i] = a[i] + b[i];
}
void D3D12ComputeBackend::SiluMul(const float* g, const float* u, float* y, uint32_t n) {
    math::SiluMul(g, u, y, n);
}
void D3D12ComputeBackend::L2NormHeads(const float* x, float* y, uint32_t nh, uint32_t hd, float eps) {
    math::L2NormHeads(x, y, nh, hd, eps);
}
void D3D12ComputeBackend::RopePartialNeox(const float* x, float* y, uint32_t nh, uint32_t hd,
                                           uint32_t nr, uint32_t pos, float base, float scale) {
    math::RopePartialNeox(x, y, nh, hd, nr, pos, base, scale);
}
void D3D12ComputeBackend::GdnStep(const float* q, const float* k, const float* v, const float* z,
                                   const float* g, const float* b, const float* nw, float* S, float* out,
                                   uint32_t nkh, uint32_t nvh, uint32_t hd, float eps) {
    math::GdnStep(q, k, v, z, g, b, nw, S, out, nkh, nvh, hd, eps);
}
void D3D12ComputeBackend::AttentionStep(const float* q, const uint8_t* kc, const uint8_t* vc,
                                         uint32_t nqh, uint32_t nkvh, uint32_t hd, uint32_t seq,
                                         uint32_t cacheSeq, float scale, float* out) {
    math::AttentionStep(q, kc, vc, nqh, nkvh, hd, seq, cacheSeq, scale, out);
}
void D3D12ComputeBackend::SigmoidInPlace(float* x, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) x[i] = math::Sigmoid(x[i]);
}
void D3D12ComputeBackend::SoftplusBiasScale(float* x, const float* bias, const float* sc, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) x[i] = math::Softplus(x[i] + bias[i]) * sc[i];
}
void D3D12ComputeBackend::Conv1dDepthwise(const float* x, const float* w, float* state, float* out,
                                           uint32_t k, uint32_t dim) {
    // MIRRORED-S1 / llama.cpp b29c606: ssm_conv1d.weight [k, conv_dim] is
    // CHANNEL-MAJOR (c[i0+i1*nc] => w[d*k+t]). The conv window is
    // [state[0..k-2], x], so w[k-1] multiplies x. Compute output from the
    // PRE-update state, then advance state to [old state[1..k-2], x].
    if (k < 2u) {
        for (uint32_t d = 0; d < dim; ++d) out[d] = x[d] * w[d];
        return;
    }
    memset(out, 0, (size_t)dim * sizeof(float));
    for (uint32_t d = 0; d < dim; ++d) {
        const float* wd = w + (size_t)d * k;          // channel-major w[d*k+t]
        float* sd = state + (size_t)d * (k - 1u);     // channel-major state
        for (uint32_t t = 0u; t + 1u < k; ++t)
            out[d] += sd[t] * wd[t];                  // PRE-update state
        out[d] += x[d] * wd[k - 1u];
    }
    // Advance each channel's state to [old slots 1..k-2, x].
    for (uint32_t d = 0; d < dim; ++d) {
        float* sd = state + (size_t)d * (k - 1u);
        for (uint32_t t = 0u; t + 2u < k; ++t) sd[t] = sd[t + 1u];
        sd[k - 2u] = x[d];
    }
}
void D3D12ComputeBackend::QuantizeQ8_0(const float* x, uint8_t* blocks, uint32_t n) {
    math::QuantizeQ8_0(x, blocks, n);
}
void D3D12ComputeBackend::FenceBeforeLmHead() { impl_->fenceMarked = true; }

bool D3D12ComputeBackend::Submit() {
#ifdef _WIN32
    if (impl_->gpu) {
        if (impl_->slotsUsed) {
            uint64_t bytes = impl_->outFloatsUsed * sizeof(float);
            // ONE UAV -> COPY_SOURCE barrier for the whole step: the only real
            // GPU data dependency (every recorded dispatch wrote outBuf; the
            // single bulk copy reads it). No per-dispatch barriers.
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = impl_->outBuf.Get();
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            impl_->list->ResourceBarrier(1, &b);
            impl_->list->CopyBufferRegion(impl_->rbBuf.Get(), 0, impl_->outBuf.Get(), 0, bytes);
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            impl_->list->ResourceBarrier(1, &b);
        }
        impl_->SubmitCmdList(true);
        if (impl_->slotsUsed) {
            uint64_t bytes = impl_->outFloatsUsed * sizeof(float);
            D3D12_RANGE range{ 0, (SIZE_T)bytes };
            void* p = nullptr;
            if (SUCCEEDED(impl_->rbBuf->Map(0, &range, &p))) {
                const float* gpu = (const float*)p;
                size_t pos = 0;
                // Padded Q3_K is a probe: its GPU stride (112) does not match
                // the CPU dequant stride (110), so parity is not meaningful
                // while the probe is enabled.
                if (!impl_->cfg.usePaddedQ3K) {
                    for (uint32_t s = 0; s < impl_->slotsUsed; ++s) {
                        uint32_t rows = impl_->slotRows[s];
                        for (uint32_t r = 0; r < rows; ++r) {
                            float a = gpu[pos + r]; // compact packed base == shadow pos
                            float b = impl_->shadow[pos + r];
                            if (fabsf(a - b) > 2e-3f * (1.0f + fabsf(b))) ++impl_->parityMismatches;
                        }
                        pos += rows;
                    }
                }
                D3D12_RANGE empty{ (SIZE_T)bytes, 0 };
                impl_->rbBuf->Unmap(0, &empty);
            }
        }
    }
#endif
    ++impl_->submissions;
    if (!impl_->fenceMarked) impl_->Note("Submit without FenceBeforeLmHead");
    return true;
}

// ---------------------------------------------------------------------------
// GPU-authoritative graph API (M2/M5). Every method here is inert unless the
// D3D12BackendConfig::gpuAuthoritative flag was true at Initialize() time.
// ---------------------------------------------------------------------------
void D3D12ComputeBackend::SetModelConfig(const ModelConfig& c) {
    impl_->graphModel = c;
    impl_->graphModelSet = true;
    impl_->ComputeGraphLayout();
}

void D3D12ComputeBackend::ResetGraphState() {
#ifdef _WIN32
    if (kSkipGraphClear) {                     // diagnostic bisect: no clear
        BLog("ResetGraphState: SKIPPED by kSkipGraphClear");
        return;
    }
    Impl& I = *impl_;
    if (!I.cfg.gpuAuthoritative || !I.gpu || !I.graphReady ||
        !I.graphState || !I.graphKv) return;   // no-op (locked default OFF)
    // Compute clear through root UAVs: ClearUnorderedAccessViewUint requires
    // a D3D12_GPU_DESCRIPTOR_HANDLE, which a root UAV does not have, and a
    // descriptor heap is banned here. One dispatch, one submit, one wait.
    uint32_t par[16] = {};
    par[0] = (uint32_t)I.stateFloats;
    par[1] = (uint32_t)(I.kvBytes / sizeof(uint32_t));
    // D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION == 65535. The clear
    // shader strides by groups*64 over both resources.
    uint32_t groups = (std::max(par[0], par[1]) + 63u) / 64u;
    groups = std::min(groups, Impl::kMaxDispatchGroups);
    par[2] = groups;
    I.graphParamSlot = 0; // no frame is recording; slot 0 is exclusively ours
    if (!I.graphParamMapped) { I.Note("clear param not mapped"); return; }
    memcpy(I.graphParamMapped, par, 16u * sizeof(uint32_t));

    // Reset is safe here: BeginCmdList closes any stray open list and resets alloc.
    if (!I.BeginCmdList()) return;
    I.list->SetComputeRootSignature(I.graphRoot.Get());
    I.list->SetPipelineState(I.graphPso[Impl::G_CLEAR].Get());
    I.list->SetComputeRootConstantBufferView(0, I.graphParam->GetGPUVirtualAddress());
    I.list->SetComputeRootShaderResourceView(1, I.weightBuffer->GetGPUVirtualAddress());
    I.list->SetComputeRootShaderResourceView(2, I.graphHelpers->GetGPUVirtualAddress());
    I.list->SetComputeRootUnorderedAccessView(3, I.graphAct->GetGPUVirtualAddress());
    I.list->SetComputeRootUnorderedAccessView(4, I.graphState->GetGPUVirtualAddress());
    I.list->SetComputeRootUnorderedAccessView(5, I.graphKv->GetGPUVirtualAddress());
    if (GpuTraceEnabled())
        BLogF("CLEAR DISPATCH groups=%u stateFloats=%u kvWords=%u stride=%u stateVA=%llu kvVA=%llu",
              groups, par[0], par[1], par[2],
              (unsigned long long)I.graphState->GetGPUVirtualAddress(),
              (unsigned long long)I.graphKv->GetGPUVirtualAddress());
    I.list->Dispatch(groups, 1, 1);
    I.SubmitCmdList(false);
    HRESULT removed = I.dev->GetDeviceRemovedReason();
    BLogF("CLEAR WaitGpu done hr=0x%08X%s", (unsigned)removed,
          FAILED(removed) ? (removed == 0x887A0006u ? " DEVICE_HUNG" : " DEVICE_REMOVED") : "");
    if (FAILED(removed))
        BLogF("ResetGraphState: device removed hr=0x%08X", (unsigned)removed);
#else
    // Portable fallback has no graph resources: strict no-op.
    (void)this;
#endif
}

// ---------------------------------------------------------------------------
// P1-G4-CACHE: prompt-boundary state snapshot/restore (GPU-authoritative).
//
// RECURRENT-ONLY COMPACT STATE: graphState is [0,stateConvBase) GDN S for all
// n_layer layers, then [stateConvBase,stateFloats) conv taps (stride k slots
// per layer). Only layers where ModelConfig::isRecurrent(i) are ever read by
// gdn_step_main / conv_silu_main, so only those layers are copied out/in,
// packed in increasing original-layer order. Attention-layer slices are left
// untouched on restore. CPU and GPU conv strides differ (k-1 vs k), so the
// packed layout descriptor is validated on every restore.
//
// graphKv is stored as a COMPACT prefix only. Its verified layout is
// HEAD-INTERLEAVED per layer: head stride = 2*maxSeq*kvTokenBytes,
//   kOff = il*layerBytes + h*headStride
//   vOff = kOff + maxSeq*kvTokenBytes
// (see op_attn.hlsl attn_kv_main / attn_main). Each head's [0,tokenCount)
// tokens are one contiguous CopyBufferRegion. Positions >= tokenCount are
// left untouched (op_attn.hlsl reads t < seqLen and delta prefill overwrites
// them first). Transient READBACK/UPLOAD resources and an OWN fence wait are
// used; these methods never touch fenceWaitsToken / commandListsToken or
// dxgiLocalBytes.
// ---------------------------------------------------------------------------
bool D3D12ComputeBackend::SnapshotGraphState(GraphStateSnapshot& snap, uint32_t tokenCount) {
    snap.reset();
#ifdef _WIN32
    Impl& I = *impl_;
    if (!I.cfg.gpuAuthoritative || !I.gpu || !I.graphReady ||
        !I.graphState || !I.graphKv || I.stateBytes == 0 || I.kvBytes == 0) return false;
    const xllm::ModelConfig& cfg = I.graphModel;
    const xllm::RecurrentStateLayout R(cfg, cfg.conv_kernel);  // GPU: k conv slots
    const uint32_t layers = I.graphAttnLayers;
    const uint32_t heads = cfg.n_head_kv;
    const uint32_t maxSeq = I.graphMaxSeq;
    const uint32_t tokBytes = (uint32_t)I.kvTokenBytes;
    if (R.recurrent == 0 || R.gdnPerLayer == 0 || R.convPerLayer == 0 ||
        I.stateRecurrentLayers != R.recurrent ||
        I.stateConvBase != R.gdnFloats ||
        I.stateFloats - I.stateConvBase != R.convFloats ||
        I.stateBytes != I.stateFloats * sizeof(float)) return false;
    if (layers == 0 || heads == 0 || tokBytes == 0 || tokenCount == 0 ||
        tokenCount > maxSeq) return false;
    const uint64_t packedGdnFloats = R.gdnFloats;
    const uint64_t packedConvFloats = R.convFloats;
    const uint64_t statePackedBytes = (packedGdnFloats + packedConvFloats) * sizeof(float);
    const uint64_t run = (uint64_t)tokenCount * tokBytes;
    const uint64_t want = (uint64_t)layers * heads * run;
    const uint64_t headStride = 2ull * maxSeq * tokBytes;
    const uint64_t layerBytes = (uint64_t)heads * headStride;
    if (statePackedBytes == 0 || statePackedBytes != I.stateBytes ||
        layerBytes * layers != I.kvBytes || want == 0 || want > I.kvBytes / 2) return false;
    const uint64_t rkBytes = 2u * want;

    for (uint32_t il = 0; il < layers; ++il) {
        for (uint32_t h = 0; h < heads; ++h) {
            const uint64_t kSrc = (uint64_t)il * layerBytes + (uint64_t)h * headStride;
            const uint64_t vSrc = kSrc + (uint64_t)maxSeq * tokBytes;
            const uint64_t dst = ((uint64_t)il * heads + h) * run;
            if (kSrc + run > I.kvBytes || vSrc + run > I.kvBytes ||
                dst + run > want || want + dst + run > rkBytes) return false;
        }
    }

    auto rs = I.MakeBuffer(statePackedBytes, D3D12_HEAP_TYPE_READBACK,
                           D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    auto rk = I.MakeBuffer(rkBytes, D3D12_HEAP_TYPE_READBACK,
                           D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    if (!rs || !rk) { I.Note("snapshot readback allocation failed"); return false; }

    if (!I.BeginCmdList()) return false;
    D3D12_RESOURCE_BARRIER bar[2]{};
    bar[0].Type = bar[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    bar[0].Transition.pResource = I.graphState.Get();
    bar[0].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    bar[1].Transition.pResource = I.graphKv.Get();
    bar[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    I.list->ResourceBarrier(2, bar);
    // graphState is already packed to the 24 recurrent layers -> 1 single copy.
    I.list->CopyBufferRegion(rs.Get(), 0, I.graphState.Get(), 0, statePackedBytes);
    for (uint32_t il = 0; il < layers; ++il) {
        for (uint32_t h = 0; h < heads; ++h) {
            const UINT64 kSrc = (UINT64)il * layerBytes + (UINT64)h * headStride;
            const UINT64 vSrc = kSrc + (UINT64)maxSeq * tokBytes;
            const UINT64 dst = ((UINT64)il * heads + h) * run;
            I.list->CopyBufferRegion(rk.Get(), dst, I.graphKv.Get(), kSrc, run);
            I.list->CopyBufferRegion(rk.Get(), want + dst, I.graphKv.Get(), vSrc, run);
        }
    }
    bar[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    bar[0].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    bar[1].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    I.list->ResourceBarrier(2, bar);
    if (!I.SubmitCmdList(false)) return false;
    HRESULT removed = I.dev->GetDeviceRemovedReason();
    if (FAILED(removed)) {
        BLogF("snapshot: device removal hr=0x%08X%s", (unsigned)removed,
              removed == 0x887A0006u ? " DEVICE_HUNG" : "");
        I.Note("snapshot: device removed");
        return false;
    }
    void* ps = nullptr; void* pk = nullptr;
    if (FAILED(rs->Map(0, nullptr, &ps)) || FAILED(rk->Map(0, nullptr, &pk))) {
        if (ps) rs->Unmap(0, nullptr);
        if (pk) rk->Unmap(0, nullptr);
        I.Note("snapshot readback Map failed");
        return false;
    }
    const uint8_t* bs = static_cast<const uint8_t*>(ps);
    const uint8_t* bk = static_cast<const uint8_t*>(pk);
    snap.gdnState.resize((size_t)packedGdnFloats);
    snap.convState.resize((size_t)packedConvFloats);
    memcpy(snap.gdnState.data(), bs, (size_t)packedGdnFloats * sizeof(float));
    memcpy(snap.convState.data(), bs + (size_t)packedGdnFloats * sizeof(float),
           (size_t)packedConvFloats * sizeof(float));
    snap.kPrefix.assign(bk, bk + (size_t)want);
    snap.vPrefix.assign(bk + (size_t)want, bk + (size_t)(2u * want));
    rs->Unmap(0, nullptr);
    rk->Unmap(0, nullptr);
    snap.tokenCount = tokenCount;
    snap.kvHeads = heads;
    snap.kvTokenBytes = tokBytes;
    snap.attnLayers = layers;
    snap.kvFullBytes = I.kvBytes / 2u;   // one full K (or V) cache, all layers
    snap.totalLayers = R.layers;
    snap.recurrentLayers = R.recurrent;
    snap.gdnFloatsPerLayer = R.gdnPerLayer;
    snap.convFloatsPerLayer = R.convPerLayer;
    snap.valid = true;
    return true;
#else
    (void)snap; (void)tokenCount; (void)this;
    return false;
#endif
}

bool D3D12ComputeBackend::RestoreGraphState(const GraphStateSnapshot& snap) {
#ifdef _WIN32
    Impl& I = *impl_;
    if (!snap.valid || !I.cfg.gpuAuthoritative || !I.gpu || !I.graphReady ||
        !I.graphState || !I.graphKv || I.stateBytes == 0 || I.kvBytes == 0) return false;
    const xllm::ModelConfig& cfg = I.graphModel;
    const xllm::RecurrentStateLayout R(cfg, cfg.conv_kernel);  // GPU: k conv slots
    const uint32_t layers = I.graphAttnLayers;
    const uint32_t heads = cfg.n_head_kv;
    const uint32_t maxSeq = I.graphMaxSeq;
    const uint32_t tokBytes = (uint32_t)I.kvTokenBytes;
    if (R.recurrent == 0 || R.gdnPerLayer == 0 || R.convPerLayer == 0 ||
        I.stateRecurrentLayers != R.recurrent ||
        I.stateConvBase != R.gdnFloats ||
        I.stateFloats - I.stateConvBase != R.convFloats ||
        I.stateBytes != I.stateFloats * sizeof(float)) return false;
    if (layers == 0 || heads == 0 || tokBytes == 0 || snap.tokenCount == 0 ||
        snap.tokenCount > maxSeq) return false;
    const uint64_t packedGdnFloats = R.gdnFloats;
    const uint64_t packedConvFloats = R.convFloats;
    const uint64_t statePackedBytes = (packedGdnFloats + packedConvFloats) * sizeof(float);
    const uint64_t run = (uint64_t)snap.tokenCount * tokBytes;
    const uint64_t want = (uint64_t)layers * heads * run;
    const uint64_t headStride = 2ull * maxSeq * tokBytes;
    const uint64_t layerBytes = (uint64_t)heads * headStride;
    if (statePackedBytes == 0 || statePackedBytes != I.stateBytes ||
        layerBytes * layers != I.kvBytes || want == 0 || want > I.kvBytes / 2) return false;
    const uint64_t ukBytes = 2u * want;
    if (snap.attnLayers != layers || snap.kvHeads != heads ||
        snap.kvTokenBytes != tokBytes || snap.kvFullBytes != I.kvBytes / 2u ||
        snap.totalLayers != R.layers || snap.recurrentLayers != R.recurrent ||
        snap.gdnFloatsPerLayer != R.gdnPerLayer ||
        snap.convFloatsPerLayer != R.convPerLayer ||
        snap.gdnState.size() != (size_t)packedGdnFloats ||
        snap.convState.size() != (size_t)packedConvFloats ||
        snap.kPrefix.size() != (size_t)want || snap.vPrefix.size() != (size_t)want) return false;
    for (uint32_t il = 0; il < layers; ++il) {
        for (uint32_t h = 0; h < heads; ++h) {
            const uint64_t kDst = (uint64_t)il * layerBytes + (uint64_t)h * headStride;
            const uint64_t vDst = kDst + (uint64_t)maxSeq * tokBytes;
            const uint64_t src = ((uint64_t)il * heads + h) * run;
            if (kDst + run > I.kvBytes || vDst + run > I.kvBytes ||
                src + run > want || want + src + run > ukBytes) return false;
        }
    }

    auto us = I.MakeBuffer(statePackedBytes, D3D12_HEAP_TYPE_UPLOAD,
                           D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    auto uk = I.MakeBuffer(ukBytes, D3D12_HEAP_TYPE_UPLOAD,
                           D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    if (!us || !uk) { I.Note("restore upload allocation failed"); return false; }
    void* ps = nullptr; void* pk = nullptr;
    if (FAILED(us->Map(0, nullptr, &ps)) || FAILED(uk->Map(0, nullptr, &pk))) {
        if (ps) us->Unmap(0, nullptr);
        if (pk) uk->Unmap(0, nullptr);
        I.Note("restore upload Map failed");
        return false;
    }
    memcpy(ps, snap.gdnState.data(), (size_t)packedGdnFloats * sizeof(float));
    memcpy((uint8_t*)ps + (size_t)packedGdnFloats * sizeof(float), snap.convState.data(),
           (size_t)packedConvFloats * sizeof(float));
    memcpy(pk, snap.kPrefix.data(), (size_t)want);
    memcpy((uint8_t*)pk + (size_t)want, snap.vPrefix.data(), (size_t)want);
    us->Unmap(0, nullptr);
    uk->Unmap(0, nullptr);

    if (!I.BeginCmdList()) return false;
    D3D12_RESOURCE_BARRIER bar[2]{};
    bar[0].Type = bar[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    bar[0].Transition.pResource = I.graphState.Get();
    bar[0].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    bar[1].Transition.pResource = I.graphKv.Get();
    bar[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    I.list->ResourceBarrier(2, bar);
    I.list->CopyBufferRegion(I.graphState.Get(), 0, us.Get(), 0, statePackedBytes);
    for (uint32_t il = 0; il < layers; ++il) {
        for (uint32_t h = 0; h < heads; ++h) {
            const UINT64 kDst = (UINT64)il * layerBytes + (UINT64)h * headStride;
            const UINT64 vDst = kDst + (UINT64)maxSeq * tokBytes;
            const UINT64 src = ((UINT64)il * heads + h) * run;
            I.list->CopyBufferRegion(I.graphKv.Get(), kDst, uk.Get(), src, run);
            I.list->CopyBufferRegion(I.graphKv.Get(), vDst, uk.Get(), want + src, run);
        }
    }
    bar[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    bar[0].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    bar[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    bar[1].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    I.list->ResourceBarrier(2, bar);
    if (!I.SubmitCmdList(false)) return false;
    HRESULT removedRestore = I.dev->GetDeviceRemovedReason();
    if (FAILED(removedRestore)) {
        BLogF("restore: device removal hr=0x%08X%s", (unsigned)removedRestore,
              removedRestore == 0x887A0006u ? " DEVICE_HUNG" : "");
        I.Note("restore: device removed");
        return false;
    }
    return true;
#else
    (void)snap; (void)this;
    return false;
#endif
}

bool D3D12ComputeBackend::gpuAuthoritative() const { return impl_->cfg.gpuAuthoritative; }
const float* D3D12ComputeBackend::finalHidden() const {
    return impl_->finalHidden.empty() ? nullptr : impl_->finalHidden.data();
}
uint32_t D3D12ComputeBackend::gpuDispatchesPerToken() const { return impl_->graphDispatchesToken; }
uint32_t D3D12ComputeBackend::uavBarriersPerToken() const { return impl_->graphBarriersToken; }
uint64_t D3D12ComputeBackend::readbackBytesPerToken() const { return impl_->readbackBytesToken; }
uint64_t D3D12ComputeBackend::dxgiBudgetBytes() const {
#ifdef _WIN32
    uint64_t b = 0, u = 0;
    if (impl_->AdapterBudget(b, u)) return b;
#endif
    return kDxgiLocalCeilingBytes;
}
uint64_t D3D12ComputeBackend::dxgiCurrentUsageBytes() const {
#ifdef _WIN32
    uint64_t b = 0, u = 0;
    if (impl_->AdapterBudget(b, u)) return u;
#endif
    return impl_->dxgiLocalBytes;
}
std::string D3D12ComputeBackend::stepTimingJson() const {
    char buf[384];
    snprintf(buf, sizeof(buf),
             "{\"record_ms\":%.2f,\"gpu_wait_ms\":%.2f,\"map_ms\":%.2f,\"lmhead_ms\":%.2f,"
             "\"gpu_hw_ms\":%.2f,\"embed_us\":%.0f,\"gdn_gemv_us\":%.0f,\"gdn_op_us\":%.0f,"
             "\"attn_gemv_us\":%.0f,\"attn_op_us\":%.0f,\"ffn_gemv_us\":%.0f,\"ffn_op_us\":%.0f}",
             impl_->tsRecordMs, impl_->tsWaitMs, impl_->tsMapMs, impl_->tsLmHeadMs,
             impl_->tsGpuTotalMs, impl_->tsEmbedUs, impl_->tsGdnGemvUs, impl_->tsGdnOpUs,
             impl_->tsAttnGemvUs, impl_->tsAttnOpUs, impl_->tsFfnGemvUs, impl_->tsFfnOpUs);
    return std::string(buf);
}

bool D3D12ComputeBackend::DecodeStepGpu(uint32_t token, uint32_t pos, uint32_t seqLen,
                                         ILmHead* lmHead, float* logits, GpuStepResult* result) {
    GpuStepResult fallback;
    if (!result) result = &fallback;
    result->ok = false;
    result->dispatches = result->barriers = result->matvecs = 0;

#ifdef _WIN32
    Impl& I = *impl_;
    // C5/M2: errors and submission counters are strictly STEP-LOCAL. Lifetime
    // errors from bind/legacy ops must not decide this step's ok flag.
    I.err.clear();
    std::string stepErr;
    I.commandListsToken = 0;
    I.fenceWaitsToken = 0;
    bool overlapInFlight = false;
    auto failStep = [&](const std::string& msg) -> bool {
        I.EnsureListClosed();
        if (overlapInFlight) { I.WaitGpu(); overlapInFlight = false; }
        if (stepErr.empty()) stepErr = msg;
        result->ok = false;
        result->error = stepErr;
        result->dispatches = I.graphDispatchesToken;
        result->barriers = I.graphBarriersToken;
        result->matvecs = I.graphMatvecsToken;
        I.commandListsToken = 0;
        I.fenceWaitsToken = 0;
        return false;
    };
    if (!I.cfg.gpuAuthoritative) return failStep("gpuAuthoritative flag is off");
    if (!I.gpu || !I.bound || !I.graphReady)
        return failStep("GPU graph not ready (Initialize/BindModel/SetModelConfig)");
    const ModelConfig& c = I.graphModel;
    const GraphActLayout& A = I.act;
    const uint64_t wGva = I.weightBuffer->GetGPUVirtualAddress();
    const uint64_t aGva = I.graphAct->GetGPUVirtualAddress();
    const uint64_t sGva = I.graphState->GetGPUVirtualAddress();
    const uint64_t kVa = I.graphKv->GetGPUVirtualAddress();
    const uint64_t hGva = I.graphHelpers->GetGPUVirtualAddress();
    const uint32_t eps = FBits(c.norm_eps);
    const uint32_t nEmb = A.nEmb, nFf = A.nFf, hd = c.gdnHeadDim();
    const uint32_t nkh = c.gdnKHeads(), nvh = c.gdnVHeads();
    const uint32_t qhd = c.head_k_dim, nQ = c.n_head, nKV = c.n_head_kv;
    const uint32_t origCtx = c.rope_orig_ctx ? c.rope_orig_ctx : 262144u;
    const uint32_t tokenBytes = I.kvTokenBytes;
    const float attnScale = 1.0f / sqrtf((float)qhd);
    const bool trace = GpuTraceEnabled();

    // Preflight: catch address/index errors on the CPU with a readable error
    // instead of letting a shader OOB remove the device.
    if (c.vocab == 0u || token >= c.vocab)
        return failStep("embed token outside vocab");
    if (pos >= I.graphMaxSeq)
        return failStep("pos >= graphMaxSeq (KV bounds)");
    if ((A.final + nEmb) > A.total || (nEmb % 256u) != 0u || (qhd % 32u) != 0u)
        return failStep("Act layout / block alignment invalid");
    const RecurrentStateLayout R(c, c.conv_kernel);
    if (I.stateRecurrentLayers != R.recurrent ||
        R.gdnFloats > I.stateConvBase ||
        I.stateConvBase + R.convFloats > I.stateFloats)
        return failStep("State layout invalid for GDN/conv indices");
    // Shader loop/stride divisors: zero would produce division by zero or an
    // infinite/unbounded loop (op_norm::rope_main half=nRot/2, op_attn::attn_main
    // kh=h/(nQ/nKV), op_attn::attn_kv_main words=tokenBytes/4, op_gdn conv k).
    if (nEmb == 0u || nFf == 0u || hd == 0u || nkh == 0u || nvh == 0u ||
        qhd == 0u || nQ == 0u || nKV == 0u || A.convDim == 0u)
        return failStep("zero model dimension (shader divisor)");
    if (c.conv_kernel == 0u)
        return failStep("conv_kernel == 0");
    if (c.rope_dim == 0u || (c.rope_dim & 1u) != 0u || c.rope_dim > qhd)
        return failStep("rope_dim invalid (IMROPE half-pair divisor)");
    if (tokenBytes == 0u || (tokenBytes & 3u) != 0u || qhd % 32u != 0u)
        return failStep("Q8_0 KV token/word alignment invalid");
    if (nQ < nKV || nQ % nKV != 0u)
        return failStep("GQA head mapping invalid (nQ/nKV divisor)");
    if (seqLen > I.graphMaxSeq)
        return failStep("seqLen > graphMaxSeq (attn_main loop bound)");
    // Act windows used by the exact layer-0 path (GDN_SPLIT / GDN_PARAMS /
    // conv / gdn_step). All offsets are float indices; HLSL uses them directly.
    if (A.convOut + A.convDim > A.total || A.qh + A.kd > A.total ||
        A.kh + A.kd > A.total || A.vh + A.vd > A.total ||
        A.gdnOut + A.vd > A.total || A.beta + nvh > A.total ||
        A.alpha + nvh > A.total)
        return failStep("GDN Act window out of bounds");
    if (I.hConv + R.convFloats > I.hFloats ||
        I.hDt + (uint64_t)R.recurrent * nvh > I.hFloats ||
        I.hA + (uint64_t)R.recurrent * nvh > I.hFloats ||
        I.hNorm + (uint64_t)R.recurrent * hd > I.hFloats)
        return failStep("GDN helper window out of bounds");
    if (I.cachedLayers.size() != c.n_layer)
        return failStep("cachedLayers size mismatch");

    I.graphParamSlot = 0;
    I.graphDispatchesToken = 0;
    I.graphBarriersToken = 0;
    I.graphMatvecsToken = 0;
    I.moeStepMissedBytes = 0;
    I.moeStepHits = 0;
    I.moeStepMisses = 0;
    I.lastQ8ActOff = 0xFFFFFFFFu;
    I.readbackBytesToken = (uint64_t)nEmb * sizeof(float);

    auto DumpActWindow = [&](const char* label, uint32_t floatOff, uint32_t count) {
        if (!I.graphFinalRbAlt) { BLogF("%s: no fallback readback", label); return; }
        const uint32_t rbCap = (uint32_t)(I.graphFinalRbAlt->GetDesc().Width / sizeof(float));
        if (floatOff >= I.act.total || rbCap == 0u) {
            BLogF("%s: bad window off=%u cap=%u total=%u", label, floatOff, rbCap, I.act.total);
            return;
        }
        const uint32_t n = std::min<uint32_t>(count, std::min<uint32_t>(rbCap, I.act.total - floatOff));
        if (n == 0u) { BLogF("%s: zero-length window", label); return; }
        const UINT64 offBytes = (UINT64)floatOff * 4u;
        const UINT64 bytes = (UINT64)n * 4u;

        I.SubmitCmdList(false);
        if (!I.BeginCmdList()) return;

        D3D12_RESOURCE_BARRIER rb{};
        rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        rb.Transition.pResource = I.graphAct.Get();
        rb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        rb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        I.list->ResourceBarrier(1, &rb);
        I.list->CopyBufferRegion(I.graphFinalRbAlt.Get(), 0, I.graphAct.Get(), offBytes, bytes);
        rb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        rb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        I.list->ResourceBarrier(1, &rb);
        I.SubmitCmdList(false);

        void* hp = nullptr;
        if (SUCCEEDED(I.graphFinalRbAlt->Map(0, nullptr, &hp))) {
            const float* h = (const float*)hp;
            uint32_t bad = 0, nz = 0; double ss = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                if (!std::isfinite(h[i])) ++bad;
                if (h[i] != 0.0f) ++nz;
                ss += (double)h[i] * (double)h[i];
            }
            char f8[192] = { 0 };
            size_t at = 0;
            const uint32_t show = std::min<uint32_t>(n, 8u);
            for (uint32_t i = 0; i < show && at + 1u < sizeof(f8); ++i)
                at += (size_t)snprintf(f8 + at, sizeof(f8) - at,
                                       i ? ",%.9g" : "%.9g", (double)h[i]);
            BLogF("%s off=%u n=%u bad=%u nonzero=%u norm=%.9g first8=%s",
                  label, floatOff, n, bad, nz, sqrt(ss), f8);
            I.graphFinalRbAlt->Unmap(0, nullptr);
        } else {
            BLogF("%s: map failed", label);
        }

        I.BeginCmdList();
    };

    auto tStepStart = std::chrono::steady_clock::now();
    auto MarkTs = [&](UINT idx) {
        if (I.tsReady && I.tsHeap) I.list->EndQuery(I.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, idx);
    };
    MarkTs(0);

    uint32_t p[16];

    if (I.cachedEmbed.valid) {
        if (I.embedType != GgufType::Q3_K || I.cachedEmbed.type != GgufType::Q3_K)
            return failStep("token_embd.weight type != Q3_K (EMBED needs 110-byte Q3_K blocks)");
        if ((uint64_t)(token + 1u) * ((uint64_t)(nEmb / 256u) * 110u) > I.cachedEmbed.bytes)
            return failStep("embed token row outside token_embd.weight");
        memset(p, 0, sizeof(p));
        p[0] = nEmb; p[1] = 256u; p[2] = 110u; p[3] = token;
        p[8] = nEmb / 256u; p[9] = A.hidden;
        if (trace) BLogF("GPUSTEP token=%u pos=%u seq=%u embed rows=%u", token, pos, seqLen, p[8]);
        I.GrDispatch(Impl::G_EMBED, (nEmb + 63u) / 64u, p,
                     I.cachedEmbed.gva, hGva, aGva, sGva, kVa, false, false);
    } else if (I.cpuEmbedPtr && I.graphEmbedUp && I.graphEmbedUpMapped) {
        const uint32_t be = BlockElems(I.cpuEmbedType);
        const uint32_t bb = BlockBytesOf(I.cpuEmbedType);
        if (be == 0u || bb == 0u || (nEmb % be) != 0u)
            return failStep("CPU embed block geometry invalid");
        const uint64_t rowBytes = (uint64_t)(nEmb / be) * bb;
        if ((uint64_t)(token + 1u) * rowBytes > I.cpuEmbedBytes)
            return failStep("CPU embed token row outside bounds");
        const uint8_t* srcRow = I.cpuEmbedPtr + (uint64_t)token * rowBytes;
        float* dstRow = static_cast<float*>(I.graphEmbedUpMapped);
        float dq[256];
        for (uint32_t i = 0; i < nEmb; i += be) {
            if (!math::DequantBlock((uint32_t)I.cpuEmbedType, srcRow + (size_t)(i / be) * bb, dq))
                return failStep("CPU embed DequantBlock failed");
            memcpy(dstRow + i, dq, (size_t)std::min(be, nEmb - i) * sizeof(float));
        }
        D3D12_RESOURCE_BARRIER eb{};
        eb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        eb.Transition.pResource = I.graphAct.Get();
        eb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        eb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        I.list->ResourceBarrier(1, &eb); ++I.graphBarriersToken;
        I.list->CopyBufferRegion(I.graphAct.Get(), (UINT64)A.hidden * 4u,
                                 I.graphEmbedUp.Get(), 0, (UINT64)nEmb * 4u);
        eb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        eb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        I.list->ResourceBarrier(1, &eb); ++I.graphBarriersToken;
    } else {
        return failStep("no GPU or CPU token_embd source available");
    }
    MarkTs(1);
    if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
        DumpActWindow("EMBED/A.hidden", A.hidden, nEmb);
    if (kDebugOpLimit == 1u) {
        I.SubmitCmdList(false);
        if (I.BeginCmdList()) {
            D3D12_RESOURCE_BARRIER rb{};
            rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            rb.Transition.pResource = I.graphAct.Get();
            rb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            rb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            I.list->ResourceBarrier(1, &rb);
            I.list->CopyBufferRegion(I.graphFinalRbAlt.Get(), 0, I.graphAct.Get(), (UINT64)A.hidden * 4u, I.readbackBytesToken);
            rb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            rb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            I.list->ResourceBarrier(1, &rb);
            I.SubmitCmdList(false);
            void* hp = nullptr;
            if (SUCCEEDED(I.graphFinalRbAlt->Map(0, nullptr, &hp))) {
                const float* h = (const float*)hp;
                uint32_t bad = 0, nz = 0; float first = 0.0f;
                for (uint32_t i = 0; i < nEmb; ++i) {
                    if (!std::isfinite(h[i])) ++bad;
                    if (h[i] != 0.0f) { ++nz; if (!first) first = h[i]; }
                }
                BLogF("EMBED_DUMP bad=%u nonzero=%u first=%.6g", bad, nz, first);
                I.graphFinalRbAlt->Unmap(0, nullptr);
            } else BLog("EMBED_DUMP map failed");
        }
    }

    const uint32_t layerLimit = kDebugLayerLimit == 0u
        ? c.n_layer : std::min(kDebugLayerLimit, c.n_layer);
    if (kDebugLayerLimit != 0u)
        BLogF("DEBUG LAYER LIMIT=%u of %u layers (final readback still runs)",
              layerLimit, c.n_layer);

    uint32_t attn = 0;
    uint32_t recIdx = 0;
    for (uint32_t il = 0; il < layerLimit; ++il) {
        if (trace) BLogF("layer=%u type=%s", il, c.isRecurrent(il) ? "GDN" : "ATTN");
        const Impl::CachedLayer& L = I.cachedLayers[il];
        // Pre-attention RMSNorm: hidden -> normed.
        memset(p, 0, sizeof(p));
        p[0] = nEmb; p[4] = eps; p[8] = 1u;
        p[9] = A.hidden; p[10] = A.normed;
        p[11] = (uint32_t)(I.hPre + (uint64_t)il * nEmb);
        p[12] = nEmb; p[13] = nEmb;
        I.GrDispatch(Impl::G_RMS, p[8], p, wGva, hGva, aGva, sGva, kVa, false, true);
        I.lastQ8ActOff = 0xFFFFFFFFu;
        if (il == 0u) MarkTs(2);
        if (il == 3u) MarkTs(11);
        if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
            DumpActWindow("PRE_RMS/A.normed", A.normed, nEmb);

        if (c.isRecurrent(il)) {
            I.GrGemvCached(L.qkv, A.normed, nEmb, A.convIn, A.convDim, true, wGva, hGva, aGva, sGva, kVa);
            if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
                DumpActWindow("QKV/A.convIn", A.convIn, 4096u);
            I.GrGemvCached(L.gate, A.normed, nEmb, A.gate, A.vd, false, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.beta, A.normed, nEmb, A.beta, nvh, false, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.alpha, A.normed, nEmb, A.alpha, nvh, false, wGva, hGva, aGva, sGva, kVa);
            if (il == 0u) MarkTs(3);
            if (kDebugLayerLimit == 1u && pos + 1u == seqLen) {
                DumpActWindow("PRESTEP/A.gate", A.gate, 4096u);
                DumpActWindow("PRESTEP/A.beta", A.beta, 32u);
                DumpActWindow("PRESTEP/A.alpha", A.alpha, 32u);
            }

            memset(p, 0, sizeof(p));
            p[0] = A.convDim; p[1] = c.conv_kernel;
            p[4] = (uint32_t)I.hConv;
            p[8] = recIdx; p[9] = A.convIn; p[10] = A.convOut; p[11] = (uint32_t)I.stateConvBase;
            if (trace) BLogF("  GDN conv dim=%u k=%u st=%u", A.convDim, c.conv_kernel,
                             (uint32_t)I.stateConvBase);
            I.GrDispatch(Impl::G_CONV, (A.convDim + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
                DumpActWindow("GDN_CONV/A.convOut", A.convOut, 4096u);

            // GDN_PARAMS is independent of GDN_CONV (reads/writes beta & alpha).
            memset(p, 0, sizeof(p));
            p[0] = nvh; p[4] = (uint32_t)I.hDt; p[5] = (uint32_t)I.hA;
            p[8] = A.beta; p[9] = A.alpha; p[11] = recIdx;
            I.GrDispatch(Impl::G_GDN_PARAMS, (nvh + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, false);

            memset(p, 0, sizeof(p));
            p[0] = A.kd; p[1] = A.kd; p[2] = A.vd;
            p[8] = A.convOut; p[9] = A.qh; p[10] = A.kh; p[11] = A.vh;
            I.GrDispatch(Impl::G_SPLIT3, (A.convDim + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

            memset(p, 0, sizeof(p));
            p[0] = hd; p[1] = nkh; p[4] = eps; p[8] = A.qh;
            I.GrDispatch(Impl::G_L2, nkh, p, wGva, hGva, aGva, sGva, kVa, false, true);
            p[8] = A.kh;
            I.GrDispatch(Impl::G_L2, nkh, p, wGva, hGva, aGva, sGva, kVa, false, false);
            if (il == 0u) MarkTs(4);
            if (kDebugLayerLimit == 1u && pos + 1u == seqLen) {
                DumpActWindow("GDN_PARAMS/A.qh", A.qh, 4096u);
                DumpActWindow("GDN_PARAMS/A.kh", A.kh, 2048u);
                DumpActWindow("GDN_PARAMS/A.vh", A.vh, 4096u);
                DumpActWindow("GDN_PARAMS/A.gate", A.gate, 4096u);
                DumpActWindow("GDN_PARAMS/A.beta", A.beta, 32u);
                DumpActWindow("GDN_PARAMS/A.alpha", A.alpha, 32u);
            }

            memset(p, 0, sizeof(p));
            p[0] = nkh; p[1] = nvh; p[2] = hd; p[3] = recIdx;
            p[4] = (uint32_t)I.stateSBase; p[5] = eps;
            p[8] = A.qh; p[9] = A.kh; p[10] = A.vh; p[11] = A.gate;
            p[12] = A.alpha; p[13] = A.beta;
            p[14] = (uint32_t)I.hNorm; p[15] = A.gdnOut;
            if (trace) BLogF("  GDN step heads=%u hd=%u layer=%u rec=%u noop=%d",
                             nvh, hd, il, recIdx, (int)kGdnStepNoop);
            I.GrDispatch(kGdnStepNoop ? Impl::G_GDN_NOOP : Impl::G_GDN_STEP,
                         nvh, p, wGva, hGva, aGva, sGva, kVa, false, true);
            if (il == 0u) MarkTs(5);
            if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
                DumpActWindow("GDN_STEP/A.gdnOut", A.gdnOut, 4096u);

            I.GrGemvCached(L.ssmOut, A.gdnOut, A.vd, A.attnOut, nEmb, true, wGva, hGva, aGva, sGva, kVa);
            if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
                DumpActWindow("SSM_OUT/A.attnOut", A.attnOut, nEmb);
            memset(p, 0, sizeof(p));
            p[0] = nEmb; p[8] = A.attnOut; p[9] = A.hidden; p[10] = A.hidden;
            I.GrDispatch(Impl::G_ADD, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            if (il == 0u) MarkTs(6);
            ++recIdx;
        } else {
            I.GrGemvCached(L.attnQ, A.normed, nEmb, A.qkv, nQ * qhd * 2u, true, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.attnK, A.normed, nEmb, A.kh, nKV * qhd, false, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.attnV, A.normed, nEmb, A.vh, nKV * qhd, false, wGva, hGva, aGva, sGva, kVa);
            if (il == 3u) MarkTs(12);

            memset(p, 0, sizeof(p));
            p[0] = nQ; p[1] = qhd;
            p[8] = A.qkv; p[9] = A.qh; p[10] = A.gate;
            if (trace) BLogF("  ATTN deint elements=%u", nQ * qhd * 2u);
            I.GrDispatch(Impl::G_ATTN_DEINT, (nQ * qhd * 2u + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

            memset(p, 0, sizeof(p));
            p[0] = qhd; p[4] = eps; p[8] = nQ;
            p[9] = A.qh; p[10] = A.qh;
            p[11] = (uint32_t)(I.hAttnQ + (uint64_t)attn * qhd);
            p[12] = qhd; p[13] = qhd;
            I.GrDispatch(Impl::G_RMS, nQ, p, wGva, hGva, aGva, sGva, kVa, false, true);
            p[8] = nKV; p[9] = A.kh; p[10] = A.kh;
            p[11] = (uint32_t)(I.hAttnK + (uint64_t)attn * qhd);
            I.GrDispatch(Impl::G_RMS, nKV, p, wGva, hGva, aGva, sGva, kVa, false, false);

            memset(p, 0, sizeof(p));
            p[0] = nQ; p[1] = qhd; p[2] = c.rope_dim; p[3] = pos; p[8] = A.qh;
            p[4] = FBits(c.rope_freq_base); p[5] = FBits(c.rope_scale);
            p[6] = FBits((float)origCtx);
            p[12] = FBits(32.0f); p[13] = FBits(1.0f);
            I.GrDispatch(Impl::G_ROPE, (nQ * c.rope_dim / 2u + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            p[0] = nKV; p[8] = A.kh;
            I.GrDispatch(Impl::G_ROPE, (nKV * c.rope_dim / 2u + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, false);

            const uint64_t kvLayer = (uint64_t)attn * I.kvLayerBytes;
            memset(p, 0, sizeof(p));
            p[0] = nKV; p[1] = qhd; p[2] = pos;
            p[8] = A.kh; p[9] = A.vh; p[10] = (uint32_t)kvLayer; p[11] = I.graphMaxSeq;
            p[4] = tokenBytes;
            {
                const uint64_t kvEnd = kvLayer + (uint64_t)nKV * I.graphMaxSeq * tokenBytes * 2u;
                if (kvEnd > I.kvBytes) return failStep("KV cache word write out of bounds");
                if (trace) BLogF("  ATTN kv layerOff=%llu pos=%u end=%llu/%llu",
                                 (unsigned long long)kvLayer, pos,
                                 (unsigned long long)kvEnd, (unsigned long long)I.kvBytes);
            }
            I.GrDispatch(Impl::G_ATTN_KV, (nKV * (tokenBytes / 4u) + 63u) / 64u,
                         p, wGva, hGva, aGva, sGva, kVa, false, true);
            if (il == 3u) MarkTs(13);

            memset(p, 0, sizeof(p));
            p[0] = nQ; p[1] = nKV; p[2] = qhd; p[3] = seqLen;
            p[8] = A.qh; p[9] = A.attnOut; p[10] = (uint32_t)kvLayer; p[11] = I.graphMaxSeq;
            p[4] = tokenBytes; p[5] = FBits(attnScale);
            if (trace) BLogF("  ATTN score heads=%u seq=%u", nQ, seqLen);
            I.GrDispatch(Impl::G_ATTN, nQ, p, wGva, hGva, aGva, sGva, kVa, false, true);
            if (il == 3u) MarkTs(14);

            const uint32_t attnDim = c.attnInnerDim();
            memset(p, 0, sizeof(p));
            p[0] = attnDim; p[8] = A.attnOut; p[9] = A.gate;
            I.GrDispatch(Impl::G_ATTN_OUT, (attnDim + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

            I.GrGemvCached(L.attnOut, A.attnOut, attnDim, A.ffnGate, nEmb, true, wGva, hGva, aGva, sGva, kVa);
            memset(p, 0, sizeof(p));
            p[0] = nEmb; p[8] = A.ffnGate; p[9] = A.hidden; p[10] = A.hidden;
            I.GrDispatch(Impl::G_ADD, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            if (il == 3u) MarkTs(15);
            ++attn;
        }

        // Post-attention norm + FFN (dense for Slot A, MoE + shared expert for Slot B).
        memset(p, 0, sizeof(p));
        p[0] = nEmb; p[4] = eps; p[8] = 1u;
        p[9] = A.hidden; p[10] = A.normed;
        p[11] = (uint32_t)(I.hPost + (uint64_t)il * nEmb);
        p[12] = nEmb; p[13] = nEmb;
        I.GrDispatch(Impl::G_RMS, p[8], p, wGva, hGva, aGva, sGva, kVa, false, true);
        I.lastQ8ActOff = 0xFFFFFFFFu;
        if (il == 0u) MarkTs(7);
        if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
            DumpActWindow("POST_RMS/A.normed", A.normed, nEmb);

        if (!c.isMoe) {
            I.GrGemvCached(L.ffnGate, A.normed, nEmb, A.ffnGate, nFf, true, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.ffnUp, A.normed, nEmb, A.ffnUp, nFf, false, wGva, hGva, aGva, sGva, kVa);
            if (il == 0u) MarkTs(8);
            memset(p, 0, sizeof(p));
            p[0] = nFf; p[8] = A.ffnGate; p[9] = A.ffnUp; p[10] = A.ffnDown;
            I.GrDispatch(Impl::G_SILU_MUL, (nFf + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            if (il == 0u) MarkTs(9);
            I.GrGemvCached(L.ffnDown, A.ffnDown, nFf, A.ffnGate, nEmb, true, wGva, hGva, aGva, sGva, kVa);
            if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
                DumpActWindow("FFN_DOWN/A.ffnGate", A.ffnGate, nEmb);
            memset(p, 0, sizeof(p));
            p[0] = nEmb; p[8] = A.ffnGate; p[9] = A.hidden; p[10] = A.hidden;
            I.GrDispatch(Impl::G_ADD, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
        } else {
            if (!I.boundXmoe || !I.graphRouterRb)
                return failStep("MoE layer requires BindXmoeModel resources");
            const uint32_t nExp = c.n_expert;
            const uint32_t nUsed = c.n_expert_used;
            const uint32_t nFfExp = c.n_ff_exp;
            const uint32_t nSh = c.n_ff_shexp ? c.n_ff_shexp : nFf;
            if (nExp == 0u || nUsed == 0u || nUsed > 16u || nFfExp == 0u || nSh == 0u)
                return failStep("MoE dimensions out of bounds");

            // 1. Router GEMV + GPU softmax/top-K selection.
            I.GrGemvCached(L.router, A.normed, nEmb, A.moeLogits, nExp, true, wGva, hGva, aGva, sGva, kVa);
            memset(p, 0, sizeof(p));
            p[0] = nExp; p[1] = nUsed;
            p[4] = FBits(c.expert_weights_scale);
            p[5] = c.expert_weights_norm ? 1u : 0u;
            p[8] = A.moeLogits; p[9] = A.moeIds; p[10] = A.moeWeights;
            I.GrDispatch(Impl::G_MOE_ROUTER, 1u, p, wGva, hGva, aGva, sGva, kVa, false, true);

            // 2. Read back top-K expert IDs for this layer and stream misses into DEFAULT LRU cache.
            D3D12_RESOURCE_BARRIER rrb{};
            rrb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            rrb.Transition.pResource = I.graphAct.Get();
            rrb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            rrb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            I.list->ResourceBarrier(1, &rrb); ++I.graphBarriersToken;
            I.list->CopyBufferRegion(I.graphRouterRb.Get(), 0, I.graphAct.Get(),
                                     (UINT64)A.moeIds * 4u, (UINT64)nUsed * 4u);
            rrb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            rrb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            I.list->ResourceBarrier(1, &rrb); ++I.graphBarriersToken;
            if (!I.SubmitCmdList(false)) return failStep("MoE router readback SubmitCmdList failed");
            overlapInFlight = false;

            uint32_t expIds[16] = {};
            {
                D3D12_RANGE rr{ 0, (SIZE_T)nUsed * sizeof(uint32_t) };
                void* rptr = nullptr;
                if (FAILED(I.graphRouterRb->Map(0, &rr, &rptr)) || !rptr)
                    return failStep("MoE router readback Map failed");
                memcpy(expIds, rptr, (size_t)nUsed * sizeof(uint32_t));
                D3D12_RANGE emptyW{ 0, 0 };
                I.graphRouterRb->Unmap(0, &emptyW);
            }

            // Reset param cursor now that SubmitCmdList waited on all prior GPU lists,
            // then kick off shared expert asynchronously on allocOverlap while CPU
            // runs NVMe LoadBatch in parallel (FIFO queue guarantees ordering).
            I.graphParamSlot = 0;
            if (!I.BeginCmdListOverlap()) return failStep("MoE overlap BeginCmdListOverlap failed");
            I.GrGemvCached(L.shGate, A.normed, nEmb, A.shGate, nSh, false, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.shUp, A.normed, nEmb, A.shUp, nSh, false, wGva, hGva, aGva, sGva, kVa);
            if (L.shGateInp.valid)
                I.GrGemvCached(L.shGateInp, A.normed, nEmb, A.shScalar, 1u, false, wGva, hGva, aGva, sGva, kVa);
            memset(p, 0, sizeof(p));
            p[0] = nSh; p[8] = A.shGate; p[9] = A.shUp; p[10] = A.shDown;
            I.GrDispatch(Impl::G_SILU_MUL, (nSh + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            I.GrGemvCached(L.shDown, A.shDown, nSh, A.shOut, nEmb, true, wGva, hGva, aGva, sGva, kVa);
            if (!I.SubmitCmdListAsync()) return failStep("MoE overlap SubmitCmdListAsync failed");
            overlapInFlight = true;

            if (!I.BeginCmdList()) return failStep("MoE post-load BeginCmdList failed");
            // Keep graphParamSlot intact so allocOverlap CBVs are never overwritten.
            I.lastQ8ActOff = 0xFFFFFFFFu;

            uint32_t layerIds[16];
            slotb::ExpertCache::SlotInfo slotInfos[16];
            for (uint32_t k = 0; k < nUsed; ++k) layerIds[k] = il;
            const auto stBefore = I.expertCache.stats();
            std::string merr;
            if (!I.expertCache.LoadBatch(layerIds, expIds, nUsed, nExp, *I.boundXmoe,
                                         I.expertPool, slotInfos, &merr, I.list.Get()))
                return failStep("MoE expert cache LoadBatch failed: " + merr);
            const auto stAfter = I.expertCache.stats();
            I.moeStepHits += (stAfter.hits - stBefore.hits);
            I.moeStepMisses += (stAfter.misses - stBefore.misses);
            I.moeStepMissedBytes += (stAfter.bytes - stBefore.bytes);

            // 3. Routed gate+up projections (shared Q8_K activation for A.normed).
            for (uint32_t k = 0; k < nUsed; ++k) {
                const uint64_t gVa = slotInfos[k].gpu;
                const uint64_t uVa = gVa + slotInfos[k].gateBytes;
                I.GrGemvExpertQ8k(gVa, L.expTypes.gate, A.normed, nEmb,
                                  A.moeGate + k * nFfExp, nFfExp, false,
                                  wGva, hGva, aGva, sGva, kVa);
                I.GrGemvExpertQ8k(uVa, L.expTypes.up, A.normed, nEmb,
                                  A.moeUp + k * nFfExp, nFfExp, false,
                                  wGva, hGva, aGva, sGva, kVa);
            }
            if (il == 0u) MarkTs(8);

            // 4. SiLU*mul for all k experts.
            for (uint32_t k = 0; k < nUsed; ++k) {
                memset(p, 0, sizeof(p));
                p[0] = nFfExp;
                p[8] = A.moeGate + k * nFfExp;
                p[9] = A.moeUp + k * nFfExp;
                p[10] = A.moeDown + k * nFfExp;
                I.GrDispatch(Impl::G_SILU_MUL, (nFfExp + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, k == 0u);
            }
            if (il == 0u) MarkTs(9);

            // 5. Routed down projections: batch-quantize all k experts' A.moeDown into Q8Act once.
            const auto downQ8Op = Impl::GemvQ8kOp(L.expTypes.down);
            const uint32_t downBb = BlockBytesOf(L.expTypes.down);
            const bool batchDownQ8k =
                downQ8Op < Impl::G_COUNT && BlockElems(L.expTypes.down) == 256u && downBb > 0u &&
                (nFfExp % 256u) == 0u &&
                ((uint64_t)nUsed * (nFfExp / 256u)) <= Impl::kQ8ActMaxBlocks;
            if (batchDownQ8k) {
                I.EnsureQ8Act(A.moeDown, nUsed * nFfExp, wGva, hGva, aGva, sGva, kVa, true);
                const uint32_t q8BlocksPerExp = nFfExp / 256u;
                for (uint32_t k = 0; k < nUsed; ++k) {
                    const uint64_t dVa = slotInfos[k].gpu + slotInfos[k].gateBytes + slotInfos[k].upBytes;
                    uint32_t dpar[16] = {};
                    dpar[0] = nEmb;
                    dpar[1] = q8BlocksPerExp;
                    dpar[2] = downBb;
                    dpar[4] = A.moeOut + k * nEmb;
                    dpar[5] = k * q8BlocksPerExp * 80u;
                    I.GrDispatch(downQ8Op, (nEmb + 3u) / 4u, dpar, dVa,
                                 I.graphQ8Act->GetGPUVirtualAddress(), aGva, sGva, kVa, false, false);
                    ++I.graphMatvecsToken;
                }
                I.lastQ8ActOff = 0xFFFFFFFFu;
            } else {
                for (uint32_t k = 0; k < nUsed; ++k) {
                    const uint64_t dVa = slotInfos[k].gpu + slotInfos[k].gateBytes + slotInfos[k].upBytes;
                    I.GrGemvExpertQ8k(dVa, L.expTypes.down, A.moeDown + k * nFfExp, nFfExp,
                                      A.moeOut + k * nEmb, nEmb, k == 0u,
                                      wGva, hGva, aGva, sGva, kVa);
                }
            }

            // 6. Weighted expert accumulation + sigmoid-gated shared expert + residual in-place.
            memset(p, 0, sizeof(p));
            p[0] = nEmb; p[1] = nUsed; p[2] = nEmb;
            p[8] = A.moeOut; p[10] = A.moeWeights; p[11] = A.hidden;
            p[13] = 1u; p[14] = A.shScalar; p[15] = A.shOut;
            I.GrDispatch(Impl::G_MOE_ACCUM, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
        }
        if (il == 0u) MarkTs(10);
        if (il == 3u) MarkTs(16);
        if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
            DumpActWindow("RESIDUAL/A.hidden", A.hidden, nEmb);
    }

    if (layerLimit < c.n_layer)
        BLogF("DEBUG LAYER LIMIT stop after %u of %u layers (unrolled layers skipped)",
              layerLimit, c.n_layer);
    if (kDebugLayerLimit == 1u && pos + 1u == seqLen)
        DumpActWindow("PRE_FINAL_DUMP", A.hidden, nEmb);
    // Final output_norm.weight -> Act.final, then one bulk readback.
    memset(p, 0, sizeof(p));
    p[0] = nEmb; p[4] = eps; p[8] = 1u;
    p[9] = A.hidden; p[10] = A.final; p[11] = (uint32_t)I.hOut;
    p[12] = nEmb; p[13] = nEmb;
    I.GrDispatch(Impl::G_RMS, p[8], p, wGva, hGva, aGva, sGva, kVa, true, true); // one row

    const UINT64 srcOff = (UINT64)A.final * 4u;
    const UINT64 readBytes = (UINT64)nEmb * 4u;
    if (srcOff + readBytes > (UINT64)I.act.total * 4u)
        return failStep("final hidden readback outside Act bounds");
    D3D12_RESOURCE_BARRIER rb{};
    rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    rb.Transition.pResource = I.graphAct.Get();
    rb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    rb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    I.list->ResourceBarrier(1, &rb); ++I.graphBarriersToken;
    I.list->CopyBufferRegion(I.graphFinalRb.Get(), 0, I.graphAct.Get(), srcOff, readBytes);
    rb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    rb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    I.list->ResourceBarrier(1, &rb); ++I.graphBarriersToken;
    MarkTs(17);
    if (I.tsReady && I.tsHeap && I.tsRb) {
        I.list->ResolveQueryData(I.tsHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 18, I.tsRb.Get(), 0);
    }

    if (trace) BLogF("PRE SUBMIT: dispatches=%u barriers=%u slots=%u",
                     I.graphDispatchesToken, I.graphBarriersToken, I.graphParamSlot);
    auto tPreSubmit = std::chrono::steady_clock::now();
    if (!I.SubmitCmdList(true))
        return failStep("SubmitCmdList failed");
    auto tPostWait = std::chrono::steady_clock::now();
    I.tsRecordMs = std::chrono::duration<double, std::milli>(tPreSubmit - tStepStart).count();
    I.tsWaitMs = std::chrono::duration<double, std::milli>(tPostWait - tPreSubmit).count();
    if (I.tsReady && I.tsRb && I.tsFreq > 0) {
        void* tp = nullptr;
        if (SUCCEEDED(I.tsRb->Map(0, nullptr, &tp))) {
            const UINT64* ts = (const UINT64*)tp;
            auto us = [&](int a, int b) -> double {
                return ts[b] >= ts[a] ? (double)(ts[b] - ts[a]) * 1e6 / (double)I.tsFreq : 0.0;
            };
            I.tsGpuTotalMs = us(0, 17) / 1000.0;
            I.tsEmbedUs = us(0, 1);
            I.tsGdnGemvUs = us(2, 3) + us(5, 6);
            I.tsGdnOpUs = us(1, 2) + us(3, 4) + us(4, 5);
            I.tsAttnGemvUs = us(11, 12) + us(14, 15);
            I.tsAttnOpUs = us(12, 13) + us(13, 14);
            I.tsFfnGemvUs = us(7, 8) + us(9, 10);
            I.tsFfnOpUs = us(6, 7) + us(8, 9);
            I.tsRb->Unmap(0, nullptr);
        }
    }
    HRESULT removed = I.dev->GetDeviceRemovedReason();
    if (trace) BLogF("POST WaitGpu hr=0x%08X", (unsigned)removed);
    if (FAILED(removed)) {
        char msg[192];
        snprintf(msg, sizeof(msg), "DXGI_ERROR_DEVICE_REMOVED after wait hr=0x%08X",
                 (unsigned)removed);
        BLog(msg);
        return failStep(msg);
    }
    if (trace) BLogF("  readback begin srcOff=%llu bytes=%llu",
                     (unsigned long long)((UINT64)A.final * 4u),
                     (unsigned long long)I.readbackBytesToken);

    auto tPreMap = std::chrono::steady_clock::now();
    void* hp = nullptr;
    HRESULT hrMap = I.graphFinalRb->Map(0, nullptr, &hp);
    if (SUCCEEDED(hrMap)) {
        memcpy(I.finalHidden.data(), hp, I.readbackBytesToken);
        I.graphFinalRb->Unmap(0, nullptr);
    } else {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "final hidden readback Map failed hr=0x%08X (bytes=%llu)",
                 (unsigned)hrMap, (unsigned long long)I.readbackBytesToken);
        BLog(msg);
        if (!I.graphFinalRbAlt)
            return failStep(std::string(msg) + "; fallback readback absent");
        if (!I.BeginCmdList()) return failStep("fallback BeginCmdList failed");
        rb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        rb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        I.list->ResourceBarrier(1, &rb);
        I.list->CopyBufferRegion(I.graphFinalRbAlt.Get(), 0, I.graphAct.Get(), srcOff, readBytes);
        rb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        rb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        I.list->ResourceBarrier(1, &rb);
        if (!I.SubmitCmdList(false)) return failStep("fallback SubmitCmdList failed");
        HRESULT removedAlt = I.dev->GetDeviceRemovedReason();
        if (trace) BLogF("POST fallback WaitGpu hr=0x%08X", (unsigned)removedAlt);
        if (FAILED(removedAlt)) {
            snprintf(msg, sizeof(msg),
                     "DXGI_ERROR_DEVICE_REMOVED after fallback wait hr=0x%08X%s",
                     (unsigned)removedAlt,
                     removedAlt == 0x887A0006u ? " (DEVICE_HUNG)" : "");
            BLog(msg);
            return failStep(msg);
        }
        void* hpAlt = nullptr;
        HRESULT hrAlt = I.graphFinalRbAlt->Map(0, nullptr, &hpAlt);
        if (FAILED(hrAlt)) {
            snprintf(msg, sizeof(msg),
                     "final hidden readback Map failed hr=0x%08X; fallback hr=0x%08X",
                     (unsigned)hrMap, (unsigned)hrAlt);
            BLog(msg);
            return failStep(msg);
        }
        memcpy(I.finalHidden.data(), hpAlt, I.readbackBytesToken);
        I.graphFinalRbAlt->Unmap(0, nullptr);
    }
    auto tPostMap = std::chrono::steady_clock::now();
    I.tsMapMs = std::chrono::duration<double, std::milli>(tPostMap - tPreMap).count();
    if (lmHead && logits) {
        if (!lmHead->Dispatch(I.finalHidden.data(), logits, c.vocab))
            return failStep("lmHead->Dispatch failed");
        I.tsLmHeadMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tPostMap).count();
    } else {
        I.tsLmHeadMs = 0.0;
    }

    // C5: ok is decided ONLY by step-local errors (Note() wrote into the
    // cleared I.err during this step), never by a lifetime error string.
    if (stepErr.empty() && !I.err.empty()) stepErr = I.err;
    result->ok = stepErr.empty();
    if (!result->ok) {
        result->error = stepErr;
        I.commandListsToken = 0;
        I.fenceWaitsToken = 0;
    }
    result->dispatches = I.graphDispatchesToken;
    result->barriers = I.graphBarriersToken;
    result->matvecs = I.graphMatvecsToken;
    ++I.submissions;
    return result->ok;
#else
    result->error = "GPU-authoritative forward requires Windows/D3D12";
    return false;
#endif
}

uint32_t D3D12ComputeBackend::maxVerifyBatch() const {
    return impl_->specMaxBatch;
}

bool D3D12ComputeBackend::SnapshotSpecState(uint32_t slotIdx) {
#ifdef _WIN32
    Impl& I = *impl_;
    if (!I.cfg.gpuAuthoritative || !I.gpu || !I.graphReady || !I.graphState ||
        !I.graphSpecState || slotIdx >= I.specStateSlots || I.stateBytes == 0)
        return false;
    if (!I.BeginCmdList()) return false;
    D3D12_RESOURCE_BARRIER rb{};
    rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    rb.Transition.pResource = I.graphState.Get();
    rb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    rb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    I.list->ResourceBarrier(1, &rb);
    I.list->CopyBufferRegion(I.graphSpecState.Get(), (UINT64)slotIdx * I.specStateStrideBytes,
                             I.graphState.Get(), 0, I.stateBytes);
    rb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    rb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    I.list->ResourceBarrier(1, &rb);
    return I.SubmitCmdList(false);
#else
    (void)slotIdx;
    return false;
#endif
}

bool D3D12ComputeBackend::RestoreSpecState(uint32_t slotIdx) {
#ifdef _WIN32
    Impl& I = *impl_;
    if (!I.cfg.gpuAuthoritative || !I.gpu || !I.graphReady || !I.graphState ||
        !I.graphSpecState || slotIdx >= I.specStateSlots || I.stateBytes == 0)
        return false;
    if (!I.BeginCmdList()) return false;
    D3D12_RESOURCE_BARRIER b0[2]{};
    b0[0].Type = b0[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b0[0].Transition.pResource = I.graphSpecState.Get();
    b0[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    b0[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b0[1].Transition.pResource = I.graphState.Get();
    b0[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b0[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    I.list->ResourceBarrier(2, b0);
    I.list->CopyBufferRegion(I.graphState.Get(), 0, I.graphSpecState.Get(),
                             (UINT64)slotIdx * I.specStateStrideBytes, I.stateBytes);
    b0[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b0[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    b0[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    b0[1].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    I.list->ResourceBarrier(2, b0);
    return I.SubmitCmdList(false);
#else
    (void)slotIdx;
    return false;
#endif
}

bool D3D12ComputeBackend::PrepareDraftCacheMap() {
#ifdef _WIN32
    Impl& I = *impl_;
    if (!I.cfg.gpuAuthoritative || !I.gpu || !I.graphReady || !I.graphModel.isMoe ||
        !I.graphHelpersMapped || !I.boundXmoe)
        return false;
    const uint32_t nl = I.graphModel.n_layer;
    const uint32_t nExp = I.graphModel.n_expert;
    const size_t total = (size_t)nl * nExp;
    if (I.hCacheOff + total > I.hFloats) return false;
    if (I.hostCacheOff.size() != total) I.hostCacheOff.assign(total, 0xffffffffu);
    I.draftLayerPool.assign(nl, -1);
    for (uint32_t il = 0; il < nl; ++il) {
        int poolIdx = -1;
        I.expertCache.ExportLayerPoolOffsets(il, nExp, &poolIdx, I.hostCacheOff.data() + (size_t)il * nExp);
        if (poolIdx < 0 && il < I.layerPoolClass.size())
            poolIdx = (int)I.layerPoolClass[il];
        I.draftLayerPool[il] = poolIdx;
    }
    memcpy((uint8_t*)I.graphHelpersMapped + (size_t)I.hCacheOff * sizeof(float),
           I.hostCacheOff.data(), total * sizeof(uint32_t));
    return true;
#else
    return false;
#endif
}

bool D3D12ComputeBackend::DraftStepGpu(uint32_t token, uint32_t pos, uint32_t seqLen, float* outFinalHidden) {
#ifdef _WIN32
    Impl& I = *impl_;
    if (!I.cfg.gpuAuthoritative || !I.gpu || !I.graphReady || !I.graphModel.isMoe ||
        !outFinalHidden || !I.graphHelpersMapped || I.draftLayerPool.size() != I.graphModel.n_layer)
        return false;
    const ModelConfig& c = I.graphModel;
    const GraphActLayout& A = I.act;
    if (token >= c.vocab || pos >= I.graphMaxSeq || seqLen > I.graphMaxSeq) return false;
    const uint64_t wGva = I.weightBuffer ? I.weightBuffer->GetGPUVirtualAddress() : 0ull;
    const uint64_t aGva = I.graphAct->GetGPUVirtualAddress();
    const uint64_t sGva = I.graphState->GetGPUVirtualAddress();
    const uint64_t kVa = I.graphKv->GetGPUVirtualAddress();
    const uint64_t hGva = I.graphHelpers->GetGPUVirtualAddress();
    const uint32_t eps = FBits(c.norm_eps);
    const uint32_t nEmb = A.nEmb, nFf = A.nFf, hd = c.gdnHeadDim();
    const uint32_t nkh = c.gdnKHeads(), nvh = c.gdnVHeads();
    const uint32_t qhd = c.head_k_dim, nQ = c.n_head, nKV = c.n_head_kv;
    const uint32_t origCtx = c.rope_orig_ctx ? c.rope_orig_ctx : 262144u;
    const uint32_t tokenBytes = (uint32_t)I.kvTokenBytes;
    const float attnScale = 1.0f / sqrtf((float)qhd);

    I.err.clear();
    I.graphParamSlot = 0;
    I.lastQ8ActOff = 0xFFFFFFFFu;
    if (!I.BeginCmdList()) return false;
    uint32_t p[16];

    // CPU embed into Act.hidden
    if (!I.cpuEmbedPtr || !I.graphEmbedUp || !I.graphEmbedUpMapped) { I.EnsureListClosed(); return false; }
    {
        const uint32_t be = BlockElems(I.cpuEmbedType), bb = BlockBytesOf(I.cpuEmbedType);
        const uint64_t rowBytes = (uint64_t)(nEmb / be) * bb;
        const uint8_t* srcRow = I.cpuEmbedPtr + (uint64_t)token * rowBytes;
        float* dstRow = static_cast<float*>(I.graphEmbedUpMapped);
        float dq[256];
        for (uint32_t i = 0; i < nEmb; i += be) {
            if (!math::DequantBlock((uint32_t)I.cpuEmbedType, srcRow + (size_t)(i / be) * bb, dq)) {
                I.EnsureListClosed(); return false;
            }
            memcpy(dstRow + i, dq, (size_t)std::min(be, nEmb - i) * sizeof(float));
        }
        D3D12_RESOURCE_BARRIER eb{};
        eb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        eb.Transition.pResource = I.graphAct.Get();
        eb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        eb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        I.list->ResourceBarrier(1, &eb);
        I.list->CopyBufferRegion(I.graphAct.Get(), (UINT64)A.hidden * 4u,
                                 I.graphEmbedUp.Get(), 0, (UINT64)nEmb * 4u);
        eb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        eb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        I.list->ResourceBarrier(1, &eb);
    }

    uint32_t attn = 0, recIdx = 0;
    for (uint32_t il = 0; il < c.n_layer; ++il) {
        const Impl::CachedLayer& L = I.cachedLayers[il];
        memset(p, 0, sizeof(p));
        p[0] = nEmb; p[4] = eps; p[8] = 1u; p[9] = A.hidden; p[10] = A.normed;
        p[11] = (uint32_t)(I.hPre + (uint64_t)il * nEmb); p[12] = nEmb; p[13] = nEmb;
        I.GrDispatch(Impl::G_RMS, 1u, p, wGva, hGva, aGva, sGva, kVa, false, true);
        I.lastQ8ActOff = 0xFFFFFFFFu;

        if (c.isRecurrent(il)) {
            I.GrGemvCached(L.qkv, A.normed, nEmb, A.convIn, A.convDim, true, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.gate, A.normed, nEmb, A.gate, A.vd, false, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.beta, A.normed, nEmb, A.beta, nvh, false, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.alpha, A.normed, nEmb, A.alpha, nvh, false, wGva, hGva, aGva, sGva, kVa);

            memset(p, 0, sizeof(p));
            p[0] = A.convDim; p[1] = c.conv_kernel; p[4] = (uint32_t)I.hConv;
            p[8] = recIdx; p[9] = A.convIn; p[10] = A.convOut; p[11] = (uint32_t)I.stateConvBase;
            I.GrDispatch(Impl::G_CONV, (A.convDim + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

            memset(p, 0, sizeof(p));
            p[0] = nvh; p[4] = (uint32_t)I.hDt; p[5] = (uint32_t)I.hA;
            p[8] = A.beta; p[9] = A.alpha; p[11] = recIdx;
            I.GrDispatch(Impl::G_GDN_PARAMS, (nvh + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, false);

            memset(p, 0, sizeof(p));
            p[0] = A.kd; p[1] = A.kd; p[2] = A.vd;
            p[8] = A.convOut; p[9] = A.qh; p[10] = A.kh; p[11] = A.vh;
            I.GrDispatch(Impl::G_SPLIT3, (A.convDim + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

            memset(p, 0, sizeof(p));
            p[0] = hd; p[1] = nkh; p[4] = eps; p[8] = A.qh;
            I.GrDispatch(Impl::G_L2, nkh, p, wGva, hGva, aGva, sGva, kVa, false, true);
            p[8] = A.kh;
            I.GrDispatch(Impl::G_L2, nkh, p, wGva, hGva, aGva, sGva, kVa, false, false);

            memset(p, 0, sizeof(p));
            p[0] = nkh; p[1] = nvh; p[2] = hd; p[3] = recIdx; p[4] = (uint32_t)I.stateSBase; p[5] = eps;
            p[8] = A.qh; p[9] = A.kh; p[10] = A.vh; p[11] = A.gate;
            p[12] = A.alpha; p[13] = A.beta; p[14] = (uint32_t)I.hNorm; p[15] = A.gdnOut;
            I.GrDispatch(Impl::G_GDN_STEP, nvh, p, wGva, hGva, aGva, sGva, kVa, false, true);

            I.GrGemvCached(L.ssmOut, A.gdnOut, A.vd, A.attnOut, nEmb, true, wGva, hGva, aGva, sGva, kVa);
            memset(p, 0, sizeof(p));
            p[0] = nEmb; p[8] = A.attnOut; p[9] = A.hidden; p[10] = A.hidden;
            I.GrDispatch(Impl::G_ADD, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            ++recIdx;
        } else {
            I.GrGemvCached(L.attnQ, A.normed, nEmb, A.qkv, nQ * qhd * 2u, true, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.attnK, A.normed, nEmb, A.kh, nKV * qhd, false, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.attnV, A.normed, nEmb, A.vh, nKV * qhd, false, wGva, hGva, aGva, sGva, kVa);

            memset(p, 0, sizeof(p));
            p[0] = nQ; p[1] = qhd; p[8] = A.qkv; p[9] = A.qh; p[10] = A.gate;
            I.GrDispatch(Impl::G_ATTN_DEINT, (nQ * qhd * 2u + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

            memset(p, 0, sizeof(p));
            p[0] = qhd; p[4] = eps; p[8] = nQ; p[9] = A.qh; p[10] = A.qh;
            p[11] = (uint32_t)(I.hAttnQ + (uint64_t)attn * qhd); p[12] = qhd; p[13] = qhd;
            I.GrDispatch(Impl::G_RMS, nQ, p, wGva, hGva, aGva, sGva, kVa, false, true);
            p[8] = nKV; p[9] = A.kh; p[10] = A.kh; p[11] = (uint32_t)(I.hAttnK + (uint64_t)attn * qhd);
            I.GrDispatch(Impl::G_RMS, nKV, p, wGva, hGva, aGva, sGva, kVa, false, false);

            memset(p, 0, sizeof(p));
            p[0] = nQ; p[1] = qhd; p[2] = c.rope_dim; p[3] = pos; p[8] = A.qh;
            p[4] = FBits(c.rope_freq_base); p[5] = FBits(c.rope_scale); p[6] = FBits((float)origCtx);
            p[12] = FBits(32.0f); p[13] = FBits(1.0f);
            I.GrDispatch(Impl::G_ROPE, (nQ * c.rope_dim / 2u + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            p[0] = nKV; p[8] = A.kh;
            I.GrDispatch(Impl::G_ROPE, (nKV * c.rope_dim / 2u + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, false);

            const uint64_t kvLayer = (uint64_t)attn * I.kvLayerBytes;
            memset(p, 0, sizeof(p));
            p[0] = nKV; p[1] = qhd; p[2] = pos; p[8] = A.kh; p[9] = A.vh;
            p[10] = (uint32_t)kvLayer; p[11] = I.graphMaxSeq; p[4] = tokenBytes;
            I.GrDispatch(Impl::G_ATTN_KV, (nKV * (tokenBytes / 4u) + 63u) / 64u,
                         p, wGva, hGva, aGva, sGva, kVa, false, true);

            memset(p, 0, sizeof(p));
            p[0] = nQ; p[1] = nKV; p[2] = qhd; p[3] = seqLen; p[8] = A.qh; p[9] = A.attnOut;
            p[10] = (uint32_t)kvLayer; p[11] = I.graphMaxSeq; p[4] = tokenBytes; p[5] = FBits(attnScale);
            I.GrDispatch(Impl::G_ATTN, nQ, p, wGva, hGva, aGva, sGva, kVa, false, true);

            const uint32_t attnDim = c.attnInnerDim();
            memset(p, 0, sizeof(p));
            p[0] = attnDim; p[8] = A.attnOut; p[9] = A.gate;
            I.GrDispatch(Impl::G_ATTN_OUT, (attnDim + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

            I.GrGemvCached(L.attnOut, A.attnOut, attnDim, A.ffnGate, nEmb, true, wGva, hGva, aGva, sGva, kVa);
            memset(p, 0, sizeof(p));
            p[0] = nEmb; p[8] = A.ffnGate; p[9] = A.hidden; p[10] = A.hidden;
            I.GrDispatch(Impl::G_ADD, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            ++attn;
        }

        // Post-attention RMSNorm -> A.normed
        memset(p, 0, sizeof(p));
        p[0] = nEmb; p[4] = eps; p[8] = 1u; p[9] = A.hidden; p[10] = A.normed;
        p[11] = (uint32_t)(I.hPost + (uint64_t)il * nEmb); p[12] = nEmb; p[13] = nEmb;
        I.GrDispatch(Impl::G_RMS, 1u, p, wGva, hGva, aGva, sGva, kVa, false, true);
        I.lastQ8ActOff = 0xFFFFFFFFu;

        // Shared expert runs unconditionally (always VRAM-resident); must barrier after G_RMS -> A.normed.
        const uint32_t nSh = c.n_ff_shexp ? c.n_ff_shexp : nFf;
        const uint32_t nExp = c.n_expert, nUsed = c.n_expert_used, nFfExp = c.n_ff_exp;
        I.GrGemvCached(L.shGate, A.normed, nEmb, A.shGate, nSh, true, wGva, hGva, aGva, sGva, kVa);
        I.GrGemvCached(L.shUp, A.normed, nEmb, A.shUp, nSh, false, wGva, hGva, aGva, sGva, kVa);
        if (L.shGateInp.valid)
            I.GrGemvCached(L.shGateInp, A.normed, nEmb, A.shScalar, 1u, false, wGva, hGva, aGva, sGva, kVa);
        memset(p, 0, sizeof(p));
        p[0] = nSh; p[8] = A.shGate; p[9] = A.shUp; p[10] = A.shDown;
        I.GrDispatch(Impl::G_SILU_MUL, (nSh + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
        I.GrGemvCached(L.shDown, A.shDown, nSh, A.shOut, nEmb, true, wGva, hGva, aGva, sGva, kVa);

        // Zero-NVMe GPU-side cached-only routed MoE!
        const int layerPool = I.draftLayerPool[il];
        const uint64_t poolBaseGpu = (layerPool >= 0) ? I.expertCache.PoolBufferGpuAddress((uint32_t)layerPool) : 0ull;
        bool useRouted = false;
        if (poolBaseGpu && Impl::GemvQ8kOp(L.expTypes.gate) < Impl::G_COUNT &&
            Impl::GemvQ8kOp(L.expTypes.up) < Impl::G_COUNT &&
            Impl::GemvQ8kOp(L.expTypes.down) < Impl::G_COUNT) {
            bool anyCached = false;
            const uint32_t* lOffs = I.hostCacheOff.data() + (size_t)il * nExp;
            for (uint32_t e = 0; e < nExp; ++e) {
                if (lOffs[e] != 0xffffffffu) { anyCached = true; break; }
            }
            if (anyCached) {
                useRouted = true;
                I.GrGemvCached(L.router, A.normed, nEmb, A.moeLogits, nExp, true, wGva, hGva, aGva, sGva, kVa);
                memset(p, 0, sizeof(p));
                p[0] = nExp; p[1] = nUsed; p[2] = (uint32_t)(I.hCacheOff + (uint64_t)il * nExp);
                p[4] = FBits(c.expert_weights_scale); p[5] = c.expert_weights_norm ? 1u : 0u;
                p[8] = A.moeLogits; p[9] = A.moeIds; p[10] = A.moeWeights; p[11] = A.moeCachedOff;
                I.GrDispatch(Impl::G_MOE_ROUTER_CACHED, 1u, p, wGva, hGva, aGva, sGva, kVa, false, true);

                // Gate + Up indirect from poolBaseGpu (barrier once on k==0 for G_MOE_ROUTER_CACHED).
                for (uint32_t k = 0; k < nUsed; ++k) {
                    I.GrGemvCachedIndirectQ8k(poolBaseGpu, L.expTypes.gate, A.moeCachedOff + k, 0u,
                                              A.normed, nEmb, A.moeGate + k * nFfExp, nFfExp, k == 0u,
                                              wGva, hGva, aGva, sGva, kVa);
                    I.GrGemvCachedIndirectQ8k(poolBaseGpu, L.expTypes.up, A.moeCachedOff + k, L.expGateBytes,
                                              A.normed, nEmb, A.moeUp + k * nFfExp, nFfExp, false,
                                              wGva, hGva, aGva, sGva, kVa);
                }
                for (uint32_t k = 0; k < nUsed; ++k) {
                    memset(p, 0, sizeof(p));
                    p[0] = nFfExp; p[8] = A.moeGate + k * nFfExp; p[9] = A.moeUp + k * nFfExp; p[10] = A.moeDown + k * nFfExp;
                    I.GrDispatch(Impl::G_SILU_MUL, (nFfExp + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, k == 0u);
                }
                I.EnsureQ8Act(A.moeDown, nUsed * nFfExp, wGva, hGva, aGva, sGva, kVa, true);
                const uint32_t q8BlocksPerExp = nFfExp / 256u;
                const auto downQ8Op = Impl::GemvQ8kOp(L.expTypes.down);
                const uint32_t downBb = BlockBytesOf(L.expTypes.down);
                for (uint32_t k = 0; k < nUsed; ++k) {
                    uint32_t dpar[16] = {};
                    dpar[0] = nEmb;
                    dpar[1] = q8BlocksPerExp;
                    dpar[2] = downBb;
                    dpar[3] = L.expGateBytes + L.expUpBytes;
                    dpar[4] = A.moeOut + k * nEmb;
                    dpar[5] = k * q8BlocksPerExp * 80u;
                    dpar[6] = A.moeCachedOff + k;
                    dpar[7] = 1u;
                    I.GrDispatch(downQ8Op, (nEmb + 3u) / 4u, dpar, poolBaseGpu,
                                 I.graphQ8Act->GetGPUVirtualAddress(), aGva, sGva, kVa, false, false);
                }
                I.lastQ8ActOff = 0xFFFFFFFFu;
            }
        }
        memset(p, 0, sizeof(p));
        p[0] = nEmb; p[1] = useRouted ? nUsed : 0u; p[2] = nEmb;
        p[8] = A.moeOut; p[10] = A.moeWeights; p[11] = A.hidden;
        p[13] = 1u; p[14] = A.shScalar; p[15] = A.shOut;
        I.GrDispatch(Impl::G_MOE_ACCUM, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
    }

    // Final output norm + readback
    memset(p, 0, sizeof(p));
    p[0] = nEmb; p[4] = eps; p[8] = 1u; p[9] = A.hidden; p[10] = A.final;
    p[11] = (uint32_t)I.hOut; p[12] = nEmb; p[13] = nEmb;
    I.GrDispatch(Impl::G_RMS, 1u, p, wGva, hGva, aGva, sGva, kVa, true, true);

    D3D12_RESOURCE_BARRIER rb{};
    rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    rb.Transition.pResource = I.graphAct.Get();
    rb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    rb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    I.list->ResourceBarrier(1, &rb);
    I.list->CopyBufferRegion(I.graphFinalRb.Get(), 0, I.graphAct.Get(), (UINT64)A.final * 4u, (UINT64)nEmb * 4u);
    rb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    rb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    I.list->ResourceBarrier(1, &rb);
    if (!I.SubmitCmdList(false)) return false;
    void* hp = nullptr;
    D3D12_RANGE rr{ 0, (SIZE_T)nEmb * sizeof(float) };
    if (FAILED(I.graphFinalRb->Map(0, &rr, &hp)) || !hp) return false;
    memcpy(outFinalHidden, hp, (size_t)nEmb * sizeof(float));
    D3D12_RANGE emptyW{ 0, 0 };
    I.graphFinalRb->Unmap(0, &emptyW);
    return I.err.empty();
#else
    (void)token; (void)pos; (void)seqLen; (void)outFinalHidden;
    return false;
#endif
}

bool D3D12ComputeBackend::VerifyBatchGpu(const uint32_t* tokens, uint32_t count, uint32_t startPos,
                                         std::vector<float>& outFinalHiddens, GpuStepResult* result) {
    GpuStepResult fallback;
    if (!result) result = &fallback;
    result->ok = false;
#ifdef _WIN32
    Impl& I = *impl_;
    if (!I.cfg.gpuAuthoritative || !I.gpu || !I.graphReady || !I.graphModel.isMoe ||
        !tokens || count == 0u || count > I.specMaxBatch || !I.boundXmoe || !I.graphRouterRb)
        return false;
    const ModelConfig& c = I.graphModel;
    const GraphActLayout& A = I.act;
    if (startPos + count > I.graphMaxSeq) return false;
    const uint64_t wGva = I.weightBuffer->GetGPUVirtualAddress();
    const uint64_t aGva = I.graphAct->GetGPUVirtualAddress();
    const uint64_t sGva = I.graphState->GetGPUVirtualAddress();
    const uint64_t kVa = I.graphKv->GetGPUVirtualAddress();
    const uint64_t hGva = I.graphHelpers->GetGPUVirtualAddress();
    const uint32_t eps = FBits(c.norm_eps);
    const uint32_t nEmb = A.nEmb, nFf = A.nFf, hd = c.gdnHeadDim();
    const uint32_t nkh = c.gdnKHeads(), nvh = c.gdnVHeads();
    const uint32_t qhd = c.head_k_dim, nQ = c.n_head, nKV = c.n_head_kv;
    const uint32_t origCtx = c.rope_orig_ctx ? c.rope_orig_ctx : 262144u;
    const uint32_t tokenBytes = (uint32_t)I.kvTokenBytes;
    const float attnScale = 1.0f / sqrtf((float)qhd);
    const uint32_t nExp = c.n_expert, nUsed = c.n_expert_used;
    const uint32_t nFfExp = c.n_ff_exp, nSh = c.n_ff_shexp ? c.n_ff_shexp : nFf;
    const RecurrentStateLayout R(c, c.conv_kernel);

    I.err.clear();
    I.graphParamSlot = 0;
    I.graphDispatchesToken = 0;
    I.graphBarriersToken = 0;
    I.graphMatvecsToken = 0;
    I.moeStepMissedBytes = 0;
    I.moeStepHits = 0;
    I.moeStepMisses = 0;
    I.lastQ8ActOff = 0xFFFFFFFFu;
    bool overlapInFlight = false;
    auto failBatch = [&](const std::string& msg) -> bool {
        I.EnsureListClosed();
        if (overlapInFlight) { I.WaitGpu(); overlapInFlight = false; }
        result->error = msg;
        result->ok = false;
        return false;
    };

    if (!I.BeginCmdList()) return failBatch("VerifyBatch BeginCmdList failed");
    uint32_t p[16];

    // CPU embeds all `count` tokens into graphEmbedUp -> bulk copy into Act.specHidden.
    if (!I.cpuEmbedPtr || !I.graphEmbedUp || !I.graphEmbedUpMapped)
        return failBatch("VerifyBatch missing CPU embed");
    {
        const uint32_t be = BlockElems(I.cpuEmbedType), bb = BlockBytesOf(I.cpuEmbedType);
        const uint64_t rowBytes = (uint64_t)(nEmb / be) * bb;
        float* dstBase = static_cast<float*>(I.graphEmbedUpMapped);
        float dq[256];
        for (uint32_t j = 0; j < count; ++j) {
            if (tokens[j] >= c.vocab) return failBatch("VerifyBatch token out of vocab");
            const uint8_t* srcRow = I.cpuEmbedPtr + (uint64_t)tokens[j] * rowBytes;
            float* dstRow = dstBase + (size_t)j * nEmb;
            for (uint32_t i = 0; i < nEmb; i += be) {
                if (!math::DequantBlock((uint32_t)I.cpuEmbedType, srcRow + (size_t)(i / be) * bb, dq))
                    return failBatch("VerifyBatch embed dequant failed");
                memcpy(dstRow + i, dq, (size_t)std::min(be, nEmb - i) * sizeof(float));
            }
        }
        D3D12_RESOURCE_BARRIER eb{};
        eb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        eb.Transition.pResource = I.graphAct.Get();
        eb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        eb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        I.list->ResourceBarrier(1, &eb); ++I.graphBarriersToken;
        I.list->CopyBufferRegion(I.graphAct.Get(), (UINT64)A.specHidden * 4u,
                                 I.graphEmbedUp.Get(), 0, (UINT64)count * nEmb * 4u);
        eb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        eb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        I.list->ResourceBarrier(1, &eb); ++I.graphBarriersToken;
    }

    uint32_t attn = 0, recIdx = 0;
    for (uint32_t il = 0; il < c.n_layer; ++il) {
        const Impl::CachedLayer& L = I.cachedLayers[il];
        // 1. Sequential GDN/Attn + checkpoint + Post-Attn RMS + Router for j = 0..count-1.
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t hidOff = A.specHidden + j * nEmb;
            const uint32_t normOff = A.specNormed + j * nEmb;
            const uint32_t tokPos = startPos + j;
            const uint32_t tokSeq = tokPos + 1u;

            memset(p, 0, sizeof(p));
            p[0] = nEmb; p[4] = eps; p[8] = 1u; p[9] = hidOff; p[10] = A.normed;
            p[11] = (uint32_t)(I.hPre + (uint64_t)il * nEmb); p[12] = nEmb; p[13] = nEmb;
            I.GrDispatch(Impl::G_RMS, 1u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            I.lastQ8ActOff = 0xFFFFFFFFu;

            if (c.isRecurrent(il)) {
                I.GrGemvCached(L.qkv, A.normed, nEmb, A.convIn, A.convDim, true, wGva, hGva, aGva, sGva, kVa);
                I.GrGemvCached(L.gate, A.normed, nEmb, A.gate, A.vd, false, wGva, hGva, aGva, sGva, kVa);
                I.GrGemvCached(L.beta, A.normed, nEmb, A.beta, nvh, false, wGva, hGva, aGva, sGva, kVa);
                I.GrGemvCached(L.alpha, A.normed, nEmb, A.alpha, nvh, false, wGva, hGva, aGva, sGva, kVa);

                memset(p, 0, sizeof(p));
                p[0] = A.convDim; p[1] = c.conv_kernel; p[4] = (uint32_t)I.hConv;
                p[8] = recIdx; p[9] = A.convIn; p[10] = A.convOut; p[11] = (uint32_t)I.stateConvBase;
                I.GrDispatch(Impl::G_CONV, (A.convDim + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

                memset(p, 0, sizeof(p));
                p[0] = nvh; p[4] = (uint32_t)I.hDt; p[5] = (uint32_t)I.hA;
                p[8] = A.beta; p[9] = A.alpha; p[11] = recIdx;
                I.GrDispatch(Impl::G_GDN_PARAMS, (nvh + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, false);

                memset(p, 0, sizeof(p));
                p[0] = A.kd; p[1] = A.kd; p[2] = A.vd;
                p[8] = A.convOut; p[9] = A.qh; p[10] = A.kh; p[11] = A.vh;
                I.GrDispatch(Impl::G_SPLIT3, (A.convDim + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

                memset(p, 0, sizeof(p));
                p[0] = hd; p[1] = nkh; p[4] = eps; p[8] = A.qh;
                I.GrDispatch(Impl::G_L2, nkh, p, wGva, hGva, aGva, sGva, kVa, false, true);
                p[8] = A.kh;
                I.GrDispatch(Impl::G_L2, nkh, p, wGva, hGva, aGva, sGva, kVa, false, false);

                memset(p, 0, sizeof(p));
                p[0] = nkh; p[1] = nvh; p[2] = hd; p[3] = recIdx; p[4] = (uint32_t)I.stateSBase; p[5] = eps;
                p[8] = A.qh; p[9] = A.kh; p[10] = A.vh; p[11] = A.gate;
                p[12] = A.alpha; p[13] = A.beta; p[14] = (uint32_t)I.hNorm; p[15] = A.gdnOut;
                I.GrDispatch(Impl::G_GDN_STEP, nvh, p, wGva, hGva, aGva, sGva, kVa, false, true);

                // Checkpoint post-token-j recurrent GDN+conv slice directly on GPU (0 CPU wait).
                if (j + 1u < count && j < I.specStateSlots && I.graphSpecState) {
                    const UINT64 slotOff = (UINT64)j * I.specStateStrideBytes;
                    const UINT64 gdnBytes = (UINT64)R.gdnPerLayer * sizeof(float);
                    const UINT64 gdnOff = (UINT64)recIdx * gdnBytes;
                    const UINT64 convBytes = (UINT64)R.convPerLayer * sizeof(float);
                    const UINT64 convOff = (UINT64)I.stateConvBase * sizeof(float) + (UINT64)recIdx * convBytes;
                    D3D12_RESOURCE_BARRIER sb{};
                    sb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    sb.Transition.pResource = I.graphState.Get();
                    sb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                    sb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
                    I.list->ResourceBarrier(1, &sb); ++I.graphBarriersToken;
                    I.list->CopyBufferRegion(I.graphSpecState.Get(), slotOff + gdnOff,
                                             I.graphState.Get(), gdnOff, gdnBytes);
                    I.list->CopyBufferRegion(I.graphSpecState.Get(), slotOff + convOff,
                                             I.graphState.Get(), convOff, convBytes);
                    sb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
                    sb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                    I.list->ResourceBarrier(1, &sb); ++I.graphBarriersToken;
                }

                I.GrGemvCached(L.ssmOut, A.gdnOut, A.vd, A.attnOut, nEmb, true, wGva, hGva, aGva, sGva, kVa);
                memset(p, 0, sizeof(p));
                p[0] = nEmb; p[8] = A.attnOut; p[9] = hidOff; p[10] = hidOff;
                I.GrDispatch(Impl::G_ADD, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            } else {
                I.GrGemvCached(L.attnQ, A.normed, nEmb, A.qkv, nQ * qhd * 2u, true, wGva, hGva, aGva, sGva, kVa);
                I.GrGemvCached(L.attnK, A.normed, nEmb, A.kh, nKV * qhd, false, wGva, hGva, aGva, sGva, kVa);
                I.GrGemvCached(L.attnV, A.normed, nEmb, A.vh, nKV * qhd, false, wGva, hGva, aGva, sGva, kVa);

                memset(p, 0, sizeof(p));
                p[0] = nQ; p[1] = qhd; p[8] = A.qkv; p[9] = A.qh; p[10] = A.gate;
                I.GrDispatch(Impl::G_ATTN_DEINT, (nQ * qhd * 2u + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

                memset(p, 0, sizeof(p));
                p[0] = qhd; p[4] = eps; p[8] = nQ; p[9] = A.qh; p[10] = A.qh;
                p[11] = (uint32_t)(I.hAttnQ + (uint64_t)attn * qhd); p[12] = qhd; p[13] = qhd;
                I.GrDispatch(Impl::G_RMS, nQ, p, wGva, hGva, aGva, sGva, kVa, false, true);
                p[8] = nKV; p[9] = A.kh; p[10] = A.kh; p[11] = (uint32_t)(I.hAttnK + (uint64_t)attn * qhd);
                I.GrDispatch(Impl::G_RMS, nKV, p, wGva, hGva, aGva, sGva, kVa, false, false);

                memset(p, 0, sizeof(p));
                p[0] = nQ; p[1] = qhd; p[2] = c.rope_dim; p[3] = tokPos; p[8] = A.qh;
                p[4] = FBits(c.rope_freq_base); p[5] = FBits(c.rope_scale); p[6] = FBits((float)origCtx);
                p[12] = FBits(32.0f); p[13] = FBits(1.0f);
                I.GrDispatch(Impl::G_ROPE, (nQ * c.rope_dim / 2u + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
                p[0] = nKV; p[8] = A.kh;
                I.GrDispatch(Impl::G_ROPE, (nKV * c.rope_dim / 2u + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, false);

                const uint64_t kvLayer = (uint64_t)attn * I.kvLayerBytes;
                memset(p, 0, sizeof(p));
                p[0] = nKV; p[1] = qhd; p[2] = tokPos; p[8] = A.kh; p[9] = A.vh;
                p[10] = (uint32_t)kvLayer; p[11] = I.graphMaxSeq; p[4] = tokenBytes;
                I.GrDispatch(Impl::G_ATTN_KV, (nKV * (tokenBytes / 4u) + 63u) / 64u,
                             p, wGva, hGva, aGva, sGva, kVa, false, true);

                memset(p, 0, sizeof(p));
                p[0] = nQ; p[1] = nKV; p[2] = qhd; p[3] = tokSeq; p[8] = A.qh; p[9] = A.attnOut;
                p[10] = (uint32_t)kvLayer; p[11] = I.graphMaxSeq; p[4] = tokenBytes; p[5] = FBits(attnScale);
                I.GrDispatch(Impl::G_ATTN, nQ, p, wGva, hGva, aGva, sGva, kVa, false, true);

                const uint32_t attnDim = c.attnInnerDim();
                memset(p, 0, sizeof(p));
                p[0] = attnDim; p[8] = A.attnOut; p[9] = A.gate;
                I.GrDispatch(Impl::G_ATTN_OUT, (attnDim + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);

                I.GrGemvCached(L.attnOut, A.attnOut, attnDim, A.ffnGate, nEmb, true, wGva, hGva, aGva, sGva, kVa);
                memset(p, 0, sizeof(p));
                p[0] = nEmb; p[8] = A.ffnGate; p[9] = hidOff; p[10] = hidOff;
                I.GrDispatch(Impl::G_ADD, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            }

            // Post-attention RMSNorm -> A.specNormed[j]
            memset(p, 0, sizeof(p));
            p[0] = nEmb; p[4] = eps; p[8] = 1u; p[9] = hidOff; p[10] = normOff;
            p[11] = (uint32_t)(I.hPost + (uint64_t)il * nEmb); p[12] = nEmb; p[13] = nEmb;
            I.GrDispatch(Impl::G_RMS, 1u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            I.lastQ8ActOff = 0xFFFFFFFFu;

            // Router logits -> specMoeIds[j], specMoeWeights[j]
            I.GrGemvCached(L.router, normOff, nEmb, A.moeLogits, nExp, true, wGva, hGva, aGva, sGva, kVa);
            memset(p, 0, sizeof(p));
            p[0] = nExp; p[1] = nUsed;
            p[4] = FBits(c.expert_weights_scale); p[5] = c.expert_weights_norm ? 1u : 0u;
            p[8] = A.moeLogits;
            p[9] = A.specMoeIds + j * nUsed;
            p[10] = A.specMoeWeights + j * nUsed;
            I.GrDispatch(Impl::G_MOE_ROUTER, 1u, p, wGva, hGva, aGva, sGva, kVa, false, true);
        }
        if (c.isRecurrent(il)) ++recIdx;
        else ++attn;

        // 2. Bulk router readback of all `count * nUsed` IDs in ONE sync.
        D3D12_RESOURCE_BARRIER rrb{};
        rrb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        rrb.Transition.pResource = I.graphAct.Get();
        rrb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        rrb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        I.list->ResourceBarrier(1, &rrb); ++I.graphBarriersToken;
        I.list->CopyBufferRegion(I.graphRouterRb.Get(), 0, I.graphAct.Get(),
                                 (UINT64)A.specMoeIds * 4u, (UINT64)count * nUsed * 4u);
        rrb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        rrb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        I.list->ResourceBarrier(1, &rrb); ++I.graphBarriersToken;
        if (!I.SubmitCmdList(false)) return failBatch("VerifyBatch router sync failed");

        uint32_t expIds[kSpecMaxBatch * 16u] = {};
        {
            D3D12_RANGE rr{ 0, (SIZE_T)count * nUsed * sizeof(uint32_t) };
            void* rptr = nullptr;
            if (FAILED(I.graphRouterRb->Map(0, &rr, &rptr)) || !rptr)
                return failBatch("VerifyBatch router Map failed");
            memcpy(expIds, rptr, (size_t)count * nUsed * sizeof(uint32_t));
            D3D12_RANGE emptyW{ 0, 0 };
            I.graphRouterRb->Unmap(0, &emptyW);
        }

        // 3. Kick shared experts for all `count` tokens async while CPU runs deduplicated NVMe LoadBatch.
        I.graphParamSlot = 0;
        if (!I.BeginCmdListOverlap()) return failBatch("VerifyBatch BeginCmdListOverlap failed");
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t normOff = A.specNormed + j * nEmb;
            const uint32_t shOutOff = A.specShOut + j * nEmb;
            const uint32_t shScalarOff = A.specShScalar + j * 4u;
            I.lastQ8ActOff = 0xFFFFFFFFu;
            I.GrGemvCached(L.shGate, normOff, nEmb, A.shGate, nSh, j > 0u, wGva, hGva, aGva, sGva, kVa);
            I.GrGemvCached(L.shUp, normOff, nEmb, A.shUp, nSh, false, wGva, hGva, aGva, sGva, kVa);
            if (L.shGateInp.valid)
                I.GrGemvCached(L.shGateInp, normOff, nEmb, shScalarOff, 1u, false, wGva, hGva, aGva, sGva, kVa);
            memset(p, 0, sizeof(p));
            p[0] = nSh; p[8] = A.shGate; p[9] = A.shUp; p[10] = A.shDown;
            I.GrDispatch(Impl::G_SILU_MUL, (nSh + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
            I.GrGemvCached(L.shDown, A.shDown, nSh, shOutOff, nEmb, true, wGva, hGva, aGva, sGva, kVa);
        }
        if (!I.SubmitCmdListAsync()) return failBatch("VerifyBatch overlap Submit failed");
        overlapInFlight = true;

        if (!I.BeginCmdList()) return failBatch("VerifyBatch post-load BeginCmdList failed");
        I.lastQ8ActOff = 0xFFFFFFFFu;

        uint32_t layerIds[kSpecMaxBatch * 16u];
        slotb::ExpertCache::SlotInfo slotInfos[kSpecMaxBatch * 16u];
        const uint32_t totalSlots = count * nUsed;
        for (uint32_t idx = 0; idx < totalSlots; ++idx) layerIds[idx] = il;
        const auto stBefore = I.expertCache.stats();
        std::string merr;
        if (!I.expertCache.LoadBatch(layerIds, expIds, totalSlots, nExp, *I.boundXmoe,
                                     I.expertPool, slotInfos, &merr, I.list.Get()))
            return failBatch("VerifyBatch LoadBatch failed: " + merr);
        const auto stAfter = I.expertCache.stats();
        I.moeStepHits += (stAfter.hits - stBefore.hits);
        I.moeStepMisses += (stAfter.misses - stBefore.misses);
        I.moeStepMissedBytes += (stAfter.bytes - stBefore.bytes);

        // 4. Routed experts + accum for j = 0..count-1.
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t hidOff = A.specHidden + j * nEmb;
            const uint32_t normOff = A.specNormed + j * nEmb;
            const slotb::ExpertCache::SlotInfo* js = slotInfos + (size_t)j * nUsed;
            I.lastQ8ActOff = 0xFFFFFFFFu;
            for (uint32_t k = 0; k < nUsed; ++k) {
                const uint64_t gVa = js[k].gpu;
                const uint64_t uVa = gVa + js[k].gateBytes;
                I.GrGemvExpertQ8k(gVa, L.expTypes.gate, normOff, nEmb,
                                  A.moeGate + k * nFfExp, nFfExp, false,
                                  wGva, hGva, aGva, sGva, kVa);
                I.GrGemvExpertQ8k(uVa, L.expTypes.up, normOff, nEmb,
                                  A.moeUp + k * nFfExp, nFfExp, false,
                                  wGva, hGva, aGva, sGva, kVa);
            }
            for (uint32_t k = 0; k < nUsed; ++k) {
                memset(p, 0, sizeof(p));
                p[0] = nFfExp; p[8] = A.moeGate + k * nFfExp; p[9] = A.moeUp + k * nFfExp; p[10] = A.moeDown + k * nFfExp;
                I.GrDispatch(Impl::G_SILU_MUL, (nFfExp + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, k == 0u);
            }
            const auto downQ8Op = Impl::GemvQ8kOp(L.expTypes.down);
            const uint32_t downBb = BlockBytesOf(L.expTypes.down);
            const bool batchDownQ8k =
                downQ8Op < Impl::G_COUNT && BlockElems(L.expTypes.down) == 256u && downBb > 0u &&
                (nFfExp % 256u) == 0u &&
                ((uint64_t)nUsed * (nFfExp / 256u)) <= Impl::kQ8ActMaxBlocks;
            if (batchDownQ8k) {
                I.EnsureQ8Act(A.moeDown, nUsed * nFfExp, wGva, hGva, aGva, sGva, kVa, true);
                const uint32_t q8BlocksPerExp = nFfExp / 256u;
                for (uint32_t k = 0; k < nUsed; ++k) {
                    const uint64_t dVa = js[k].gpu + js[k].gateBytes + js[k].upBytes;
                    uint32_t dpar[16] = {};
                    dpar[0] = nEmb; dpar[1] = q8BlocksPerExp; dpar[2] = downBb;
                    dpar[4] = A.moeOut + k * nEmb; dpar[5] = k * q8BlocksPerExp * 80u;
                    I.GrDispatch(downQ8Op, (nEmb + 3u) / 4u, dpar, dVa,
                                 I.graphQ8Act->GetGPUVirtualAddress(), aGva, sGva, kVa, false, false);
                    ++I.graphMatvecsToken;
                }
                I.lastQ8ActOff = 0xFFFFFFFFu;
            } else {
                for (uint32_t k = 0; k < nUsed; ++k) {
                    const uint64_t dVa = js[k].gpu + js[k].gateBytes + js[k].upBytes;
                    I.GrGemvExpertQ8k(dVa, L.expTypes.down, A.moeDown + k * nFfExp, nFfExp,
                                      A.moeOut + k * nEmb, nEmb, k == 0u,
                                      wGva, hGva, aGva, sGva, kVa);
                }
            }
            memset(p, 0, sizeof(p));
            p[0] = nEmb; p[1] = nUsed; p[2] = nEmb;
            p[8] = A.moeOut; p[10] = A.specMoeWeights + j * nUsed; p[11] = hidOff;
            p[13] = 1u; p[14] = A.specShScalar + j * 4u; p[15] = A.specShOut + j * nEmb;
            I.GrDispatch(Impl::G_MOE_ACCUM, (nEmb + 63u) / 64u, p, wGva, hGva, aGva, sGva, kVa, false, true);
        }
        overlapInFlight = false;
    }

    // Final output norm for all `count` tokens -> specFinal -> ONE bulk readback.
    for (uint32_t j = 0; j < count; ++j) {
        memset(p, 0, sizeof(p));
        p[0] = nEmb; p[4] = eps; p[8] = 1u;
        p[9] = A.specHidden + j * nEmb; p[10] = A.specFinal + j * nEmb;
        p[11] = (uint32_t)I.hOut; p[12] = nEmb; p[13] = nEmb;
        I.GrDispatch(Impl::G_RMS, 1u, p, wGva, hGva, aGva, sGva, kVa, true, j == 0u);
    }
    const UINT64 readBytes = (UINT64)count * nEmb * 4u;
    D3D12_RESOURCE_BARRIER rb{};
    rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    rb.Transition.pResource = I.graphAct.Get();
    rb.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    rb.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    I.list->ResourceBarrier(1, &rb); ++I.graphBarriersToken;
    I.list->CopyBufferRegion(I.graphFinalRb.Get(), 0, I.graphAct.Get(), (UINT64)A.specFinal * 4u, readBytes);
    rb.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    rb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    I.list->ResourceBarrier(1, &rb); ++I.graphBarriersToken;

    if (!I.SubmitCmdList(true)) return failBatch("VerifyBatch final SubmitCmdList failed");
    outFinalHiddens.resize((size_t)count * nEmb);
    void* hp = nullptr;
    D3D12_RANGE rr{ 0, (SIZE_T)readBytes };
    if (FAILED(I.graphFinalRb->Map(0, &rr, &hp)) || !hp)
        return failBatch("VerifyBatch final readback Map failed");
    memcpy(outFinalHiddens.data(), hp, (size_t)readBytes);
    D3D12_RANGE emptyW{ 0, 0 };
    I.graphFinalRb->Unmap(0, &emptyW);

    result->ok = I.err.empty();
    result->error = I.err;
    result->dispatches = I.graphDispatchesToken;
    result->barriers = I.graphBarriersToken;
    result->matvecs = I.graphMatvecsToken;
    return result->ok;
#else
    (void)tokens; (void)count; (void)startPos; (void)outFinalHiddens;
    result->error = "VerifyBatchGpu requires Windows/D3D12";
    return false;
#endif
}

} // namespace xllm
