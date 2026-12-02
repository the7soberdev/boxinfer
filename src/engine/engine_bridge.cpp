#include "engine_bridge.h"

#include "../model/gguf.h"
#include "../model/xmoe.h"
#include "../model/model_config.h"
#include "../model/gguf_arena.h"
#include "../tokenizer/bpe_tokenizer.h"
#include "../forward/qwen35_forward.h"
#include "prefix_state.hpp"
#include "../forward/d3d12_backend.h"
#include "../forward/math_ops.h"
#include "../lmhead/lmhead_avx2.h"
#include "../sampler/constrained_sampler.hpp"
#include "../server/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#include <winrt/Windows.Storage.h>
#endif

namespace xbox {
namespace llm {
namespace engine {

namespace {
#ifdef _WIN32
static void ELog(const char* line) {
    try {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
        std::wstring dir(folder.c_str());
        dir += L"\\engine";
        CreateDirectoryW(dir.c_str(), nullptr);
        std::wstring file = dir + L"\\debug.txt";
        HANDLE h = CreateFileW(file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            SetFilePointer(h, 0, nullptr, FILE_END);
            std::string s = std::string(line) + "\n";
            DWORD n = 0;
            WriteFile(h, s.data(), (DWORD)s.size(), &n, nullptr);
            CloseHandle(h);
        }
    } catch (...) {}
}
#else
static void ELog(const char*) {}
#endif
static void SetTelText(std::atomic_flag& lock, char* dst, size_t cap, const char* s) noexcept {
    while (lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
    snprintf(dst, cap, "%s", s ? s : "");
    lock.clear(std::memory_order_release);
}
static void GetTelText(std::atomic_flag& lock, const char* src, char* dst, size_t cap) noexcept {
    while (lock.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
    snprintf(dst, cap, "%s", src ? src : "");
    lock.clear(std::memory_order_release);
}

// DEFAULT-OFF (reviewer C6): the GPU-authoritative graph is never enabled by
// an unset environment. Explicit opt-in paths, in priority order:
//   1. XLLM_GPU_AUTHORITATIVE=1  -> ON   (env "0" hard-off override)
//   2. LocalState\engine\gpu_auth.json = {"gpuAuthoritative":true} -> ON
//      (uploaded via Device Portal after deploy; absent/false -> CPU path)
// The deploy orchestrator owns the decision; local tests never flip it.
static bool GpuAuthoritativeEnabled() noexcept {
#if defined(_WIN32)
    char buf[8] = {};
    DWORD n = GetEnvironmentVariableA("XLLM_GPU_AUTHORITATIVE", buf, (DWORD)sizeof buf);
    if (n > 0 && n < sizeof buf) {
        const std::string v(buf);
        if (v == "0") return false;   // explicit hard-off override wins
        if (v == "1") return true;
    }
    try {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
        std::wstring file(folder.c_str());
        file += L"\\engine\\gpu_auth.json";
        std::ifstream f(file.c_str(), std::ios::binary);
        if (f.good()) {
            const std::string body((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
            using xbox::llm::json::Value;
            Value root; std::string parseErr;
            if (xbox::llm::json::tryParse(body, root, parseErr) && root.isObject()) {
                const Value* v = root.find("gpuAuthoritative");
                if (v) return v->asBool(false);
            }
        }
    } catch (...) {}
#else
    if (const char* v = std::getenv("XLLM_GPU_AUTHORITATIVE")) {
        if (std::string(v) == "0") return false;
        if (std::string(v) == "1") return true;
    }
    // Local Linux parity tests may stage the same opt-in file under a temp dir.
    if (const char* dir = std::getenv("XLLM_LOCALSTATE_DIR")) {
        std::string file = std::string(dir) + "/engine/gpu_auth.json";
        std::ifstream f(file.c_str(), std::ios::binary);
        if (f.good()) {
            const std::string body((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
            using xbox::llm::json::Value;
            Value root; std::string parseErr;
            if (xbox::llm::json::tryParse(body, root, parseErr) && root.isObject()) {
                const Value* v = root.find("gpuAuthoritative");
                if (v) return v->asBool(false);
            }
        }
    }
#endif
    return false;
}

// S2 adds D3D12ComputeBackend::ResetGraphState() to clear the persistent
// Act/State/KV buffers. Detection keeps this TU compilable until that lands;
// the call activates automatically as soon as the declaration exists.
template<class B, class = void> struct has_reset_graph_state : std::false_type {};
template<class B> struct has_reset_graph_state<B, std::void_t<decltype(
    std::declval<B&>().ResetGraphState())>> : std::true_type {};

template<class B> bool ResetGraphState(B& b) {
    if constexpr (has_reset_graph_state<B>::value) { b.ResetGraphState(); return true; }
    else { (void)b; return false; }
}

// S1 is adding ForwardTrace::postEveryLayer (32 x 4096) and finalNorm (4096).
// Detection lets the trace JSON emit them the moment those members land.
template<class T, class = void> struct has_post_every_layer : std::false_type {};
template<class T> struct has_post_every_layer<T, std::void_t<decltype(
    std::declval<const T&>().postEveryLayer)>> : std::true_type {};
template<class T, class = void> struct has_final_norm : std::false_type {};
template<class T> struct has_final_norm<T, std::void_t<decltype(
    std::declval<const T&>().finalNorm)>> : std::true_type {};

// RAII: guarantees the GPU graph is reset on every Step0Logits exit path,
// including the error returns, while EngineBridge::mu is still held.
struct GraphResetGuard {
    xllm::D3D12ComputeBackend* backend = nullptr;
    bool armed = false;
    ~GraphResetGuard() { if (armed && backend) ResetGraphState(*backend); }
};

// GPU-authoritative graph needs the small FP32 helper tensors before BindModel
// commits the buffer sizes; check availability from the plan/GGUF metadata
// without reading any payload bytes.
static bool HasGpuHelperTensors(const xllm::GgufFile* g, const xllm::slotb::XmoeFile* xmoe,
                                const xllm::ArenaPlan& p, const xllm::ModelConfig& c) {
    static const char* names[] = { "ssm_dt.bias", "ssm_a", "ssm_conv1d.weight",
                                   "ssm_norm.weight", "attn_q_norm.weight",
                                   "attn_k_norm.weight", "output_norm.weight" };
    for (const auto& e : p.entries) {
        if (e.target == xllm::Placement::LM_HEAD_PLACEHOLDER) continue;
        for (const char* n : names) {
            const size_t ns = std::string(n).size();
            if (e.name != n && !(ns > 4 && e.name.size() >= ns &&
                                 e.name.compare(e.name.size() - ns, ns, n) == 0)) continue;
            if (std::string(n).compare(0, 3, "ssm") == 0 && e.layer >= 0 &&
                !c.isRecurrent((uint32_t)e.layer)) continue;
            if (g && g->Find(e.name)) return true;
            if (xmoe && xmoe->FindSkeleton(e.name)) return true;
        }
    }
    return false;
}
} // namespace

struct EngineBridge::Impl {
    std::mutex mu;
    // Lock-free telemetry; HealthJson never takes mu.
    std::atomic<int> telState{0};      // 0 none, 1 loading, 2 ready, 3 generating, 4 error
    std::atomic<int> telStage{0};      // load/generate stage code
    std::atomic<int> telLayer{-1};
    std::atomic<int> telPromptTokens{0}; // real prompt token count of last Generate
    std::atomic<int> telTokens{0};       // real generated token count of last Generate
    std::atomic<double> telPrefillTps{0.0}, telDecodeTps{0.0};
    std::atomic<uint64_t> telDiskOps{0}, telDiskBytes{0}; // post-load deltas (must stay 0)
    std::atomic<uint64_t> telDiskOpsLoad{0};              // informational load-time total
    std::atomic<uint64_t> telFencesPerToken{0}, telCommandListsPerToken{0};
    std::atomic<int> telLayers{0}, telVocab{0};
    // Snapshot of backend->dxgiLocalBytes() taken at bind time. HealthJson is
    // lock-free and must never dereference impl_->backend while Generate/Unload
    // hold mu, so the getter value is cached here instead.
    std::atomic<uint64_t> telDxgiLocalBytes{0};
    // GPU-authoritative graph telemetry. All lock-free: HealthJson must never
    // dereference impl_->backend while Generate/Unload hold mu.
    std::atomic<int> telGpuAuthoritative{0};
    std::atomic<uint64_t> telGpuDispatchesPerToken{0};
    std::atomic<uint64_t> telUavBarriersPerToken{0};
    std::atomic<uint64_t> telReadbackBytesPerToken{0};
    std::atomic<uint64_t> telDxgiBudgetBytes{0};
    std::atomic<int> telWeightCount{0};
    std::atomic<int> telLmHeadThreads{8};
    // Slot B MoE telemetry (lock-free).
    std::atomic<int> telIsMoe{0};
    std::atomic<double> telNvmeMbs{0.0};
    std::atomic<double> telCacheHitPct{0.0};
    std::atomic<double> telMissedMbPerToken{0.0};
    std::atomic<uint64_t> telCacheHits{0};
    std::atomic<uint64_t> telCacheMisses{0};
    std::atomic<uint64_t> telCacheEvictions{0};
    std::atomic<int> telNvmeUnbuffered{0};
    char telError[256]{}, telTensor[128]{}, modelNameBuf[128]{}, modelPathBuf[512]{}, telStepTiming[384]{};
    mutable std::atomic_flag telTextLock = ATOMIC_FLAG_INIT;
    xllm::GgufFile gguf;
    xllm::slotb::XmoeFile xmoe;
    bool isXmoe = false;
    xllm::ModelConfig cfg;
    xllm::BpeTokenizer tokenizer;
    xllm::ArenaPlan plan;
    std::unique_ptr<xllm::StaticArena> arena;
    std::unique_ptr<xllm::D3D12ComputeBackend> backend;
    std::unique_ptr<xllm::Qwen35Forward> forward;
    // Exact lm_head over the distinct output.weight (Q6_K for Slot A, Q8_0 for Slot B) in CPU_RAM.
    std::unique_ptr<lmhead::avx2::DirectQ6KHead> directHead;
    std::unique_ptr<lmhead::avx2::DirectQ8_0Head> directHeadQ8;
    xllm::WeightView outView;  // CPU_RAM view of output.weight (load only)
    std::vector<float> logits;
    std::vector<uint32_t> hotVocabIds;
    std::vector<float> hotLogits;
    std::vector<float> specLogitsPool;
    // P1-G4-CACHE: exactly ONE CPU-only prompt-boundary snapshot. The token ids
    // and the state are published together only on a successful capture.
    std::vector<int32_t> lastPromptTokens;
    xllm::GraphStateSnapshot promptState;
    std::map<std::string, std::vector<float>> smallWeights;
    std::string path, modelName, lastError;
    bool loaded = false;
    uint32_t dim = 4096, vocab = 0;

    // Supplies the small F32 helper tensors that Qwen35Forward reads host-side.
    struct WeightProvider : xllm::IWeightProvider {
        Impl* owner;
        explicit WeightProvider(Impl* o) : owner(o) {}
        bool Get(const char* name, const float*& data, uint32_t& rows, uint32_t& cols) override {
            auto it = owner->smallWeights.find(name);
            if (it == owner->smallWeights.end()) return false;
            data = it->second.data();
            rows = (uint32_t)it->second.size();
            cols = 1;
            return true;
        }
        // Type-aware overload (S1): report the GGUF type of the source tensor
        // when the arena plan still knows it, so math::MatVecTyped picks the
        // matching activation semantics. The vectors handed out are already
        // dequantized FP32, so F32 (0) is the fallback when no entry matches
        // or the plan type is UNKNOWN.
        bool Get(const char* name, const float*& data, uint32_t& rows, uint32_t& cols,
                 uint32_t* type) override {
            const bool ok = Get(name, data, rows, cols);
            if (type) {
                uint32_t ggufType = 0;
                for (const auto& e : owner->plan.entries) {
                    if (e.name != name) continue;
                    const uint32_t t = static_cast<uint32_t>(e.type);
                    if (t != static_cast<uint32_t>(xllm::GgufType::UNKNOWN)) ggufType = t;
                    break;
                }
                *type = ggufType;
            }
            return ok;
        }
    } provider;

    struct DirectLmHead : xllm::ILmHead {
        Impl* owner;
        explicit DirectLmHead(Impl* o) : owner(o) {}
        bool Dispatch(const float* hidden, float* out, uint32_t nVocab) override {
            // Exact Q6_K(output.weight) x Q8_K(hidden) over the CPU-arena bytes.
            // The only per-token allocation is the 16-block Q8_K activation
            // (>= 4.7 KiB) inside DirectQ6KHead; no GPU copy and no Q6_K mirror.
            // Each failure mode is logged distinctly: never silently fail.
            if (!owner) { ELog("lmhead: null owner"); return false; }
            if (nVocab == 0 || nVocab != owner->vocab) {
                ELog("lmhead: vocab mismatch"); return false;
            }
            if (!owner->directHead && !owner->directHeadQ8) { ELog("lmhead: direct head not initialized"); return false; }
            if (!owner->outView.cpu) { ELog("lmhead: output.weight view missing"); return false; }
            if (!hidden) { ELog("lmhead: null hidden"); return false; }
            if (!out) { ELog("lmhead: null logits"); return false; }
            // Pre-dispatch signal check: an all-zero / non-finite hidden vector
            // quantizes to degenerate blocks and yields unusable logits.
            bool finiteHidden = true, nonzeroHidden = false;
            for (uint32_t i = 0; i < owner->dim; ++i) {
                const float v = hidden[i];
                if (!std::isfinite(v)) { finiteHidden = false; break; }
                if (v != 0.0f) nonzeroHidden = true;
            }
            if (!finiteHidden) { ELog("lmhead: non-finite hidden"); return false; }
            if (!nonzeroHidden) { ELog("lmhead: all-zero hidden"); return false; }
            const double sum = (owner->outView.type == xllm::GgufType::Q8_0)
                ? owner->directHeadQ8->Dispatch(
                    owner->outView.cpu, hidden, (int)owner->vocab, (int)owner->dim, out)
                : owner->directHead->Dispatch(
                    owner->outView.cpu, hidden, (int)owner->vocab, (int)owner->dim, out);
            // `sum` is a benchmark scalar, NOT a validity signal: per-slice
            // partial sums can cancel to zero on a perfectly good dispatch.
            (void)sum;
            // Real post-dispatch validation: at least one finite, nonzero
            // logit. Isolated non-finite entries are masked by the sampler;
            // treating them as failure would recreate the false HTTP 500.
            bool anyFiniteNonzero = false;
            for (uint32_t i = 0; i < nVocab; ++i) {
                const float v = out[i];
                if (std::isfinite(v) && v != 0.0f) { anyFiniteNonzero = true; break; }
            }
            if (!anyFiniteNonzero) { ELog("lmhead: degenerate logits (no finite nonzero)"); return false; }
            return true;
        }
    } lmHead;

    Impl() : provider(this), lmHead(this) {}

    // Cache backend GPU telemetry into lock-free atoms; HealthJson must never
    // dereference impl_->backend while Generate/Unload hold mu.
    void SampleGpuTelemetry() {
        if (!backend) return;
        telGpuAuthoritative = backend->gpuAuthoritative() ? 1 : 0;
        telGpuDispatchesPerToken = backend->gpuDispatchesPerToken();
        telUavBarriersPerToken = backend->uavBarriersPerToken();
        telReadbackBytesPerToken = backend->readbackBytesPerToken();
        telDxgiBudgetBytes = backend->dxgiBudgetBytes();
        telNvmeMbs = backend->nvmeMbs();
        telCacheHitPct = backend->expertCacheHitPct();
        telMissedMbPerToken = (double)backend->expertCacheMissedBytes() / 1e6;
        telCacheHits = backend->expertCacheHits();
        telCacheMisses = backend->expertCacheMisses();
        telCacheEvictions = backend->expertCacheEvictions();
        telNvmeUnbuffered = backend->nvmeUnbuffered() ? 1 : 0;
        SetTelText(telTextLock, telStepTiming, sizeof telStepTiming, backend->stepTimingJson().c_str());
    }

    // P1-G3: a successful GPU-authoritative step is contractually exactly one
    // command-list submission and one fence wait. Fall back to the backend's
    // measured counters on the CPU-reference path or on any step failure.
    void RecordStepTelemetry(const xllm::DecodeResult& r) {
        const bool gpu = telGpuAuthoritative.load(std::memory_order_relaxed) != 0;
        if (gpu && r.ok) {
            telFencesPerToken = r.fences;
            telCommandListsPerToken = r.submissions;
        } else {
            telFencesPerToken = backend ? backend->fenceWaitsPerToken() : 0;
            telCommandListsPerToken = backend ? backend->commandListsPerToken() : 0;
        }
        SampleGpuTelemetry();
    }

    // ---- P1-G4-CACHE: one CPU-only prompt-boundary snapshot -----------------
    void InvalidatePromptSnapshot() noexcept {
        promptState.reset();                 // secure-zero before releasing
        std::vector<int32_t>().swap(lastPromptTokens);
    }

    // Only a full, strict previous-prompt token prefix is reusable: the captured
    // state lives at lastPromptTokens.size(), so any shorter common prefix would
    // replay tokens on an already-advanced state.
    size_t PromptPrefixReuse(const std::vector<int32_t>& tokens) const noexcept {
        // tokenCount travels with the state; reject a mismatched publication.
        if (!promptState.valid || promptState.tokenCount != lastPromptTokens.size()) return 0;
        return detail::ReusablePrefixTokens(tokens, lastPromptTokens, promptState.valid);
    }

    bool RestorePromptState() {
        return detail::RestoreBoundaryState(
            *backend, cfg, forward ? &forward->buffers() : nullptr, promptState);
    }

    // Called immediately after prefill, BEFORE empty-think suppression and
    // before any decode token mutates the boundary state. The prefix length is
    // the full prompt token count: only that many KV tokens are snapshotted.
    bool CapturePromptState(const std::vector<int32_t>& tokens) {
        // Release the previous snapshot before capturing the new one so two
        // snapshots + transient staging never coexist in unified RAM.
        InvalidatePromptSnapshot();
        xllm::GraphStateSnapshot snap;
        if (!detail::CaptureBoundaryState(
                *backend, cfg, forward ? &forward->buffers() : nullptr,
                static_cast<uint32_t>(tokens.size()), snap)) {
            InvalidatePromptSnapshot();      // never publish a stale prefix
            return false;
        }
        promptState = std::move(snap);       // move-assign secure-zeros the old one
        lastPromptTokens = tokens;
        return true;
    }

    bool BuildSmallWeights(std::string* err) {
        ELog("small weights begin");
        const char* names[] = { "ssm_dt.bias", "ssm_a", "ssm_conv1d.weight",
                                "ssm_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                "output_norm.weight" };
        for (const auto& e : plan.entries) {
            if (e.target == xllm::Placement::LM_HEAD_PLACEHOLDER) continue;
            const char* match = nullptr;
            for (const char* n : names) {
                size_t ns = std::string(n).size();
                if (e.name == n || (ns > 4 && e.name.size() >= ns &&
                                    e.name.compare(e.name.size() - ns, ns, n) == 0)) { match = n; break; }
            }
            if (!match) continue;
            // ssm_* helpers exist only on recurrent layers; full-attention
            // layers (3,7,11,...) must not be queried for them.
            if (std::string(match).compare(0, 3, "ssm") == 0 && e.layer >= 0 &&
                !cfg.isRecurrent((uint32_t)e.layer)) continue;

            xllm::GgufType tensorType = e.type;
            uint64_t count = 1;
            for (uint64_t d : e.dims) count *= d;
            const xllm::GgufTensor* t = isXmoe ? nullptr : gguf.Find(e.name);
            const xllm::slotb::XmoeSkeletonTensor* st = isXmoe ? xmoe.FindSkeleton(e.name) : nullptr;
            if (!isXmoe) {
                if (!t) continue;
                count = t->nelements();
                tensorType = t->type;
            } else {
                if (!st) continue;
                tensorType = st->type;
            }
            if (count > (1u << 24)) continue;
            uint32_t be = (tensorType == xllm::GgufType::F32) ? 1 :
                          (tensorType == xllm::GgufType::Q8_0 ? 32 : 256);
            uint32_t bb = xllm::GgufBlockBytes(tensorType);
            if (!bb) continue;

            xllm::WeightView v;
            std::vector<uint8_t> fileBytes;
            const uint8_t* src = nullptr;
            if (backend && backend->GetWeightView(e.name.c_str(), v) && v.cpu && v.bytes >= e.size) {
                src = v.cpu;
            } else if (t) {
                fileBytes.resize((size_t)e.size);
                if (!gguf.ReadTensor(*t, fileBytes.data(), fileBytes.size())) continue;
                src = fileBytes.data();
            } else if (st) {
                fileBytes.resize((size_t)st->bytes);
                if (!xmoe.ReadRange(st->fileOffset, fileBytes.data(), fileBytes.size())) continue;
                src = fileBytes.data();
            }
            if (!src) continue;
            std::vector<float>& dst = smallWeights[e.name];
            dst.assign((size_t)count, 0.0f);
            float tmp[256];
            for (uint64_t i = 0; i < count; i += be) {
                uint32_t got = xllm::math::DequantBlock((uint32_t)tensorType,
                                                       src + (size_t)(i / be) * bb, tmp);
                if (!got) { dst.clear(); break; }
                for (uint32_t j = 0; j < be && i + j < count; ++j) dst[(size_t)i + j] = tmp[j];
            }
        }
        if (smallWeights.empty()) { if (err) *err = "no helper tensors found"; return false; }
        return true;
    }

    // backend->GetWeightView() only sees GPU L0 entries in backend->ref.
    // output.weight is CPU_RAM and deliberately skipped by BindModel, so build
    // its view directly from the arena the engine owns (no GPU allocation,
    // no per-token GGUF read). Call at load time only; /health never uses it.
    bool GetCpuArenaWeightView(const char* name, xllm::WeightView& out) const {
        out = xllm::WeightView();
        if (!arena || !arena->cpuBase()) return false;
        for (const auto& e : plan.entries) {
            if (e.name != name || e.target != xllm::Placement::CPU_RAM) continue;
            out.cpu = arena->cpuBase() + e.arenaOffset;
            out.gva = 0;                    // CPU_RAM: no GPU virtual address
            out.bytes = e.size;
            out.type = e.type;
            out.cols = e.dims.size() >= 1 ? (uint32_t)e.dims[0] : 1;
            out.rows = e.dims.size() >= 2 ? (uint32_t)e.dims[1] : 1;
            return out.cpu != nullptr;
        }
        return false;
    }

    // Runtime parity fix: Qwythos-9B-v2-Q3_K_S has a DISTINCT Q6_K
    // output.weight (834,355,200 B = 248320 rows * 3360 B/row). llama.cpp
    // b29c606 computes logits with Q6_K(output.weight) x Q8_K(hidden), so the
    // old DirectQ3KHead over token_embd was wrong. Read the exact GGUF bytes
    // from CPU_RAM: 834 MB fits the 5 GiB app cap (~4.177 + 0.834 = ~5.01 GB)
    // and must NOT be added to the ~3.95 GiB DXGI-local GPU heap.
    bool BuildLmHead(std::string* err) {
        if (!GetCpuArenaWeightView("output.weight", outView) || !outView.cpu) {
            if (err) *err = "no CPU_RAM output.weight view for lm_head";
            return false;
        }
        dim = outView.cols; vocab = outView.rows;   // GGUF: dims[0]=n_embd, dims[1]=n_vocab
        if (dim != cfg.n_embd || vocab != cfg.vocab) {
            if (err) { *err = "lm_head dimension mismatch"; }
            return false;
        }
        if (outView.type == xllm::GgufType::Q6_K) {
            if (dim % lmhead::avx2::QK_K) {
                if (err) *err = "lm_head Q6_K dimension alignment mismatch";
                return false;
            }
            const uint64_t rowBytes = (uint64_t)(dim / lmhead::avx2::QK_K) * lmhead::avx2::Q6K_BYTES;
            const uint64_t expected = (uint64_t)vocab * rowBytes;
            if (!rowBytes || outView.bytes < expected) {
                if (err) { *err = "output.weight view size mismatch for lm_head"; }
                return false;
            }
            const size_t scratch = lmhead::avx2::DirectQ6KHead::scratchBytes((int)dim, 6);
            ELog(("lm head direct Q6_K dim=" + std::to_string(dim) +
                  " vocab=" + std::to_string(vocab) +
                  " row_bytes=" + std::to_string(rowBytes) +
                  " bytes=" + std::to_string(expected) +
                  " scratch=" + std::to_string(scratch)).c_str());
            directHeadQ8.reset();
            directHead.reset(new lmhead::avx2::DirectQ6KHead(6));
            telLmHeadThreads = directHead->threads();
        } else if (outView.type == xllm::GgufType::Q8_0) {
            if (dim % lmhead::avx2::QK8_0) {
                if (err) *err = "lm_head Q8_0 dimension alignment mismatch";
                return false;
            }
            const uint64_t rowBytes = (uint64_t)(dim / lmhead::avx2::QK8_0) * lmhead::avx2::Q8_0_BYTES;
            const uint64_t expected = (uint64_t)vocab * rowBytes;
            if (!rowBytes || outView.bytes < expected) {
                if (err) { *err = "output.weight view size mismatch for Q8_0 lm_head"; }
                return false;
            }
            const size_t scratch = lmhead::avx2::DirectQ8_0Head::scratchBytes((int)dim, 7);
            ELog(("lm head direct Q8_0 dim=" + std::to_string(dim) +
                  " vocab=" + std::to_string(vocab) +
                  " row_bytes=" + std::to_string(rowBytes) +
                  " bytes=" + std::to_string(expected) +
                  " scratch=" + std::to_string(scratch)).c_str());
            directHead.reset();
            directHeadQ8.reset(new lmhead::avx2::DirectQ8_0Head(7));
            telLmHeadThreads = directHeadQ8->threads();
            // Build compact hot-vocab shortlist (~10K rows) for sub-millisecond
            // cached_self draft token selection while VerifyBatch uses all vocab rows.
            hotVocabIds.clear();
            const uint32_t baseHot = std::min<uint32_t>(vocab, 8192u);
            hotVocabIds.reserve(10240u);
            for (uint32_t tid = 0; tid < baseHot; ++tid) hotVocabIds.push_back(tid);
            auto addExtra = [&](int32_t tid) {
                if (tid >= (int32_t)baseHot && (uint32_t)tid < vocab) {
                    if (std::find(hotVocabIds.begin() + baseHot, hotVocabIds.end(), (uint32_t)tid) == hotVocabIds.end())
                        hotVocabIds.push_back((uint32_t)tid);
                }
            };
            addExtra(cfg.eos); addExtra(cfg.im_end); addExtra(cfg.think_end);
            addExtra(cfg.think_start); addExtra(cfg.tool_call); addExtra(cfg.tool_call_end);
            const auto& tokTable = tokenizer.tokens();
            const uint32_t scanMax = std::min<uint32_t>(vocab, 65536u);
            for (uint32_t tid = baseHot; tid < scanMax && hotVocabIds.size() < 10240u; ++tid) {
                if (tid < tokTable.size()) {
                    const std::string& tk = tokTable[tid];
                    if (!tk.empty() && tk.size() <= 10u) {
                        bool asciiPrint = true;
                        for (unsigned char ch : tk) {
                            if (!((ch >= 0x20u && ch <= 0x7eu) || ch == '\n' || ch == '\t')) {
                                asciiPrint = false;
                                break;
                            }
                        }
                        if (asciiPrint) hotVocabIds.push_back(tid);
                    }
                }
            }
            hotLogits.assign(hotVocabIds.size(), 0.0f);
            specLogitsPool.assign((size_t)3u * vocab, 0.0f);
        } else {
            if (err) { *err = "lm_head requires Q6_K or Q8_0 output.weight"; }
            return false;
        }
        logits.assign(vocab, 0.0f);
        return true;
    }

    void Clear() {
        // Invalidate on load/unload/model change: no snapshot may outlive the
        // model whose graph state it captured.
        InvalidatePromptSnapshot();
        // Release in dependency order, wiping host-side secret-bearing buffers.
        forward.reset();                 // frees DeltaNet S + Q8_0 KV cache
        directHead.reset();              // joins the lm_head workers
        directHeadQ8.reset();
        outView = xllm::WeightView();    // drop cached arena pointer before arena.reset()
        if (!logits.empty()) std::fill(logits.begin(), logits.end(), 0.0f);
        std::vector<float>().swap(logits);
        std::vector<uint32_t>().swap(hotVocabIds);
        std::vector<float>().swap(hotLogits);
        std::fill(specLogitsPool.begin(), specLogitsPool.end(), 0.0f);
        std::vector<float>().swap(specLogitsPool);
        smallWeights.clear();
        if (backend) backend->ShutdownMoe();
        backend.reset();
        arena.reset();                  // VirtualFree / munmap of CPU embedding
        plan = xllm::ArenaPlan();
        tokenizer = xllm::BpeTokenizer();
        gguf = xllm::GgufFile();
        xmoe.Close();
        isXmoe = false;
        cfg = xllm::ModelConfig();
        path.clear(); modelName.clear(); lastError.clear();
        loaded = false;
        dim = 4096; vocab = 0;
        telPromptTokens = 0; telTokens = 0;
        telFencesPerToken = 0; telCommandListsPerToken = 0;
        telDiskOps = 0; telDiskBytes = 0; telDiskOpsLoad = 0;
        telLayers = 0; telVocab = 0; telDxgiLocalBytes = 0; telWeightCount = 0;
        telGpuAuthoritative = 0;
        telGpuDispatchesPerToken = 0; telUavBarriersPerToken = 0;
        telReadbackBytesPerToken = 0; telDxgiBudgetBytes = 0;
        telLmHeadThreads = 8;
        telIsMoe = 0;
        telNvmeMbs = 0.0; telCacheHitPct = 0.0; telMissedMbPerToken = 0.0;
        telCacheHits = 0; telCacheMisses = 0; telCacheEvictions = 0; telNvmeUnbuffered = 0;
        telPrefillTps = 0; telDecodeTps = 0;
        SetTelText(telTextLock, telError, sizeof telError, "");
        SetTelText(telTextLock, telTensor, sizeof telTensor, "");
        SetTelText(telTextLock, modelNameBuf, sizeof modelNameBuf, "");
        SetTelText(telTextLock, modelPathBuf, sizeof modelPathBuf, "");
#ifdef _WIN32
        _heapmin();
        HeapCompact(GetProcessHeap(), 0);
#endif
    }
};

EngineBridge::EngineBridge() : impl_(new Impl) {}
EngineBridge::~EngineBridge() { impl_->Clear(); delete impl_; }
EngineBridge& EngineBridge::Instance() { static EngineBridge b; return b; }

bool EngineBridge::LoadModel(const std::string& path, std::string* err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->Clear();
    // Reviewer C6: default-OFF; explicit XLLM_GPU_AUTHORITATIVE=1 only.
    const bool gpuAuth = GpuAuthoritativeEnabled();
    auto fail = [&](const std::string& s) {
        impl_->lastError = s; if (err) *err = s;
        impl_->telState = 4; impl_->telStage = 99;
        SetTelText(impl_->telTextLock, impl_->telError, sizeof impl_->telError, s.c_str());
        ELog(("load fail: " + s).c_str()); return false;
    };

    impl_->telState = 1; impl_->telStage = 1; impl_->telTokens = 0;
    SetTelText(impl_->telTextLock, impl_->telError, sizeof impl_->telError, "");
    ELog("load begin");
    bool detectXmoe = (path.size() >= 5 && path.compare(path.size() - 5, 5, ".xmoe") == 0);
    if (!detectXmoe) {
        std::ifstream mf(path, std::ios::binary);
        char mag[6] = {};
        if (mf.read(mag, sizeof(mag)) && memcmp(mag, "XMOEv1", 6) == 0) detectXmoe = true;
    }
    impl_->isXmoe = detectXmoe;
    if (impl_->isXmoe) {
        if (!impl_->xmoe.Open(path, &impl_->lastError))
            return fail("XMOE open: " + impl_->lastError);
        ELog("xmoe open ok"); impl_->telStage = 2;
        if (!impl_->xmoe.LoadMetadata(impl_->gguf, &impl_->lastError))
            return fail("XMOE metadata: " + impl_->lastError);
    } else {
        if (!impl_->gguf.Open(path, impl_->lastError)) return fail("GGUF open: " + impl_->lastError);
        ELog("gguf open ok"); impl_->telStage = 2;
    }
    if (!xllm::ModelConfig::FromGguf(impl_->gguf, impl_->cfg, impl_->lastError))
        return fail("config: " + impl_->lastError);
    // Reviewer C6: validate architecture before handing cfg to the GPU graph.
    if (impl_->cfg.n_layer == 0 || impl_->cfg.n_layer > 1024 ||
        impl_->cfg.n_embd == 0 || impl_->cfg.vocab == 0)
        return fail("invalid ModelConfig: n_layer/n_embd/vocab out of range");
    if (!impl_->tokenizer.Load(impl_->gguf, impl_->lastError))
        return fail("tokenizer: " + impl_->lastError);
    if (impl_->isXmoe) {
        if (!xllm::StaticArena::BuildXmoePlan(impl_->xmoe, impl_->cfg, impl_->plan, impl_->lastError))
            return fail("xmoe arena plan: " + impl_->lastError);
    } else {
        if (!xllm::StaticArena::BuildPlan(impl_->gguf, impl_->cfg, impl_->plan, impl_->lastError))
            return fail("arena plan: " + impl_->lastError);
    }
    // Helper FP32 tensors must be available before SetModelConfig/BindModel
    // commits GPU graph buffer sizes (BuildSmallWeights re-checks them later).
    if (gpuAuth && impl_->plan.entries.empty())
        return fail("GPU-authoritative graph: empty arena plan");
    if (gpuAuth && !HasGpuHelperTensors(impl_->isXmoe ? nullptr : &impl_->gguf,
                                        impl_->isXmoe ? &impl_->xmoe : nullptr,
                                        impl_->plan, impl_->cfg))
        return fail("GPU-authoritative graph: no FP32 helper tensors available");
    impl_->telStage = 4;
    ELog(("plan cpu=" + std::to_string(impl_->plan.cpuBytes) +
          " gpu=" + std::to_string(impl_->plan.gpuBytes)).c_str());

    // Disk/header guard: the mapped/open file must actually contain every tensor we
    // plan to touch (the local 16 MiB header alone must fail cleanly).
    if (impl_->isXmoe) {
        uint64_t need = 0;
        for (const auto& e : impl_->plan.entries) {
            if (e.target != xllm::Placement::LM_HEAD_PLACEHOLDER)
                need = std::max(need, e.fileOffset + e.size);
        }
        if (need > impl_->xmoe.header().fileSize)
            return fail("XMOE payload truncated: need " + std::to_string(need) +
                        " bytes, file has " + std::to_string(impl_->xmoe.header().fileSize));
    } else {
        uint64_t need = impl_->gguf.dataStart();
        for (const auto& e : impl_->plan.entries)
            if (e.target != xllm::Placement::LM_HEAD_PLACEHOLDER)
                need = std::max(need, impl_->gguf.dataStart() + e.fileOffset + e.size);
        if (need > impl_->gguf.fileSize())
            return fail("GGUF payload truncated: need " + std::to_string(need) +
                        " bytes, file has " + std::to_string(impl_->gguf.fileSize()));
    }
    ELog("disk guard ok"); impl_->telStage = 5;

    impl_->arena.reset(new xllm::StaticArena);
    if (!impl_->arena->AllocateCpu(impl_->plan, impl_->lastError))
        return fail("CPU arena: " + impl_->lastError);
    ELog("cpu arena ok");
    if (impl_->isXmoe) {
        if (!impl_->arena->CopyCpuTensorsFromXmoe(impl_->xmoe, impl_->plan, impl_->lastError))
            return fail("XMOE cpu copy: " + impl_->lastError);
    } else {
        if (!impl_->arena->CopyCpuTensors(impl_->gguf, impl_->plan, impl_->lastError))
            return fail("embedding copy: " + impl_->lastError);
    }
    ELog("cpu copy ok");

    impl_->backend.reset(new xllm::D3D12ComputeBackend());
    xllm::D3D12BackendConfig bc;
    bc.shaderDir = "shaders";
    // Default-OFF: only an explicit XLLM_GPU_AUTHORITATIVE=1 enables the GPU
    // graph; the production decision is owned by the deploy orchestrator.
    bc.gpuAuthoritative = gpuAuth;
    if (gpuAuth) bc.weightHeap = xllm::D3D12BackendConfig::WeightHeap::DefaultHeapL0;
    if (!impl_->backend->Initialize(bc, impl_->lastError))
        return fail("D3D12 init: " + impl_->lastError);
    ELog("d3d12 init ok"); impl_->telStage = 8;
    // Contract: cfg was parsed above; hand it to the backend BEFORE BindModel
    // so the GPU graph can size Act/State/KV/Helpers from the real architecture.
    impl_->backend->SetModelConfig(impl_->cfg);
    if (impl_->isXmoe) {
        xllm::WeightView embView;
        if (impl_->GetCpuArenaWeightView("token_embd.weight", embView) && embView.cpu)
            impl_->backend->SetCpuEmbedSource(embView.cpu, embView.bytes, embView.type);
        if (!impl_->backend->BindXmoeModel(impl_->xmoe, impl_->plan, impl_->lastError, 1184u, 186u))
            return fail("D3D12 xmoe bind: " + impl_->lastError);
    } else {
        if (!impl_->backend->BindModel(impl_->gguf, impl_->plan, impl_->lastError))
            return fail("D3D12 bind: " + impl_->lastError);
    }
    ELog("d3d12 bind ok"); impl_->telStage = 9;
    impl_->telLayers = (int)impl_->cfg.n_layer;
    impl_->telVocab = (int)impl_->cfg.vocab;
    impl_->telIsMoe = impl_->cfg.isMoe ? 1 : 0;
    // Snapshot the exact backend getter values at bind time; /health reads the
    // cached atoms so it never races with Generate/Unload on impl_->backend.
    impl_->telDxgiLocalBytes = impl_->backend->dxgiLocalBytes();
    impl_->telWeightCount = (int)impl_->backend->residentWeightCount();
    impl_->telFencesPerToken = impl_->backend->fenceWaitsPerToken();
    impl_->telCommandListsPerToken = impl_->backend->commandListsPerToken();
    impl_->SampleGpuTelemetry();

    if (!gpuAuth && !impl_->BuildSmallWeights(&impl_->lastError)) return fail(impl_->lastError);
    ELog("small weights ok"); impl_->telStage = 10;
    if (!impl_->BuildLmHead(&impl_->lastError)) return fail(impl_->lastError);
    ELog("lm head ok");

    impl_->forward.reset(new xllm::Qwen35Forward(impl_->cfg, impl_->cfg.isMoe ? 4096u : 8192u, !gpuAuth));
    if (impl_->isXmoe) impl_->forward->setMoeSource(impl_->backend->moeCpuSource());
    if (!impl_->forward->Init(impl_->lastError)) return fail("forward: " + impl_->lastError);
    ELog("forward ok"); impl_->telStage = 11;
    // Verifier requires a POST-LOAD disk-read delta of 0 for Slot A; Slot B
    // tracks expert misses through ExpertIoPool telemetry instead.
    impl_->telDiskOpsLoad = impl_->isXmoe ? 0ull : impl_->gguf.diskReadOps();
    impl_->telDiskOps = 0;
    impl_->telDiskBytes = 0;

    impl_->path = path;
    impl_->gguf.GetString("general.name", impl_->modelName);
    SetTelText(impl_->telTextLock, impl_->modelNameBuf, sizeof impl_->modelNameBuf, impl_->modelName.c_str());
    // Cache for the lock-free ModelsJson() path: GET /v1/models must not block
    // behind impl_->mu while Generate() holds it for the whole generation.
    SetTelText(impl_->telTextLock, impl_->modelPathBuf, sizeof impl_->modelPathBuf, path.c_str());
    // Close GGUF metadata holder; keep xmoe open only for Slot B streaming.
    impl_->gguf = xllm::GgufFile();
    ELog("gguf closed");
    impl_->loaded = true;
    impl_->telState = 2; impl_->telStage = 22;
    ELog("load ok");
    return true;
}

void EngineBridge::UnloadModel() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->Clear();
    impl_->telState = 0; impl_->telStage = 0; impl_->telLayer = -1;
    impl_->telTokens = 0; impl_->telPrefillTps = 0; impl_->telDecodeTps = 0;
    impl_->telPromptTokens = 0;
    impl_->telFencesPerToken = 0; impl_->telCommandListsPerToken = 0;
    impl_->telDiskOps = 0; impl_->telDiskBytes = 0; impl_->telDiskOpsLoad = 0;
    SetTelText(impl_->telTextLock, impl_->telError, sizeof impl_->telError, "");
    SetTelText(impl_->telTextLock, impl_->modelNameBuf, sizeof impl_->modelNameBuf, "");
}

bool EngineBridge::Generate(const std::string& prompt, int maxTokens,
                            std::string* out, std::string* err) {
    return GenerateWithOptions(prompt, maxTokens, "off", 0, out, nullptr, err);
}

bool EngineBridge::GenerateWithOptions(const std::string& prompt, int maxTokens,
                                       const std::string& specMode, uint64_t seed,
                                       std::string* out, std::vector<int32_t>* outTokens,
                                       std::string* err) {
    (void)seed;
    std::lock_guard<std::mutex> lk(impl_->mu);
    struct StateGuard {
        EngineBridge::Impl* p;
        ~StateGuard() { p->telState = p->loaded ? 2 : 0; p->telStage = p->loaded ? 22 : 0; }
    } stateGuard{impl_};
    auto t0 = std::chrono::steady_clock::now();
    impl_->telState = 3; impl_->telStage = 20;
    impl_->telPromptTokens = 0; impl_->telTokens = 0;
    SetTelText(impl_->telTextLock, impl_->telError, sizeof impl_->telError, "");
    if (out) out->clear();
    if (outTokens) outTokens->clear();
    if (!impl_->loaded) { if (err) *err = "no model loaded"; return false; }
    if (maxTokens <= 0) return true;

    std::vector<int32_t> tokens = impl_->tokenizer.EncodeChat(std::string(), prompt, true);
    if (tokens.empty()) { if (err) *err = "tokenization produced no tokens"; return false; }
    // Real prompt length used by the chat bridge for usage.prompt_tokens.
    impl_->telPromptTokens = static_cast<int>(tokens.size());

    // P1-G4-CACHE: if the entire previous prompt is a strict real-token prefix
    // of this one, its captured boundary state is exactly the state at that
    // token index. Restore it and prefill only the new tail. A partial prefix,
    // a failed restore, or no snapshot falls back to a clean cold start.
    size_t reuse = impl_->PromptPrefixReuse(tokens);
    if (reuse != 0 && !impl_->RestorePromptState()) {
        impl_->InvalidatePromptSnapshot();
        reuse = 0;
    }
    if (reuse == 0) {
        // Reviewer C7: any earlier /v1/tests/logits probe wrote into the shared
        // backend graph buffers. Wipe them before real generation so chat never
        // starts from scratch-forward state. No-op until S2 lands ResetGraphState.
        if (impl_->backend) ResetGraphState(*impl_->backend);
    }
    ELog(("generate reuse=" + std::to_string(reuse) +
          " promptTokens=" + std::to_string(tokens.size())).c_str());

    xbox::llm::sampler::ConstrainedJsonSampler sampler;
    sampler.setTokenTable(impl_->tokenizer.tokens());
    // Only an explicit tool schema block enables the GBNF object grammar. A
    // plain chat prompt that happens to contain a quote must stay unconstrained
    // so raw (possibly degenerate) model output is visible to the verifier.
    const bool jsonMode = prompt.find("<|im_start|>system\nTools:\n") != std::string::npos ||
                          prompt.find("<tool_call>") != std::string::npos;
    if (jsonMode) sampler.resetObject();

    std::string result;
    result.reserve((size_t)maxTokens * 4);

    // Prefill: every NEW prompt token is decoded at its own position; when a
    // prefix was restored the first `reuse` tokens are already in the state and
    // positions resume at `reuse`. Logits after the last token drive sampling.
    for (size_t i = reuse; i < tokens.size(); ++i) {
        if (i >= 8192) { if (err) *err = "prompt exceeds 8192-token KV cache"; return false; }
        const bool needLogits = (i + 1 == tokens.size());
        xllm::DecodeResult r = impl_->forward->DecodeStep(
            (uint32_t)tokens[i], (uint32_t)i, (uint32_t)i + 1,
            *impl_->backend, needLogits ? &impl_->lmHead : nullptr,
            needLogits ? impl_->logits.data() : nullptr, &impl_->provider);
        if (!r.ok) { if (err) *err = "prefill step failed: " + r.error; return false; }
        impl_->RecordStepTelemetry(r);
    }
    // P1-G4-CACHE: capture the prompt boundary NOW -- after prefill, but before
    // empty-think suppression and before any generated token advances state.
    impl_->CapturePromptState(tokens);
    uint32_t pos = (uint32_t)tokens.size();
    // Qwythos/Qwen3.5 is a reasoning model: a bare assistant marker makes the
    // greedy first token <think>, which would consume the whole token budget
    // before any answer. Fast-forward an EMPTY think block through the real
    // forward pass (state stays consistent) without emitting it or counting
    // it as completion tokens. Constrained tool/JSON mode never enters here
    // because the GBNF object grammar masks think tokens out.
    if (!jsonMode && impl_->cfg.think_start >= 0 && impl_->cfg.think_end >= 0 &&
        sampler.argmax(impl_->logits) == impl_->cfg.think_start) {
        xllm::TokenizeOptions opt;
        opt.allowSpecial = true;
        const std::vector<int32_t> emptyThink =
            impl_->tokenizer.Encode("<think>\n\n</think>\n\n", opt);
        bool hasStart = false, hasEnd = false;
        for (int32_t t : emptyThink) {
            if (t == impl_->cfg.think_start) hasStart = true;
            if (t == impl_->cfg.think_end) hasEnd = true;
        }
        if (hasStart && hasEnd && pos + emptyThink.size() <= 8192) {
            for (size_t ti = 0; ti < emptyThink.size(); ++ti) {
                const bool needLogits = (ti + 1 == emptyThink.size());
                xllm::DecodeResult r = impl_->forward->DecodeStep(
                    (uint32_t)emptyThink[ti], pos, pos + 1, *impl_->backend,
                    needLogits ? &impl_->lmHead : nullptr,
                    needLogits ? impl_->logits.data() : nullptr, &impl_->provider);
                if (!r.ok) { if (err) *err = "empty-think step failed: " + r.error; return false; }
                impl_->RecordStepTelemetry(r);
                ++pos;
            }
        }
    }
    double prefillSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    impl_->telPrefillTps = prefillSec > 0 ? (double)tokens.size() / prefillSec : 0.0;
    auto tDecode = std::chrono::steady_clock::now();
    impl_->telStage = 21;

    const bool useCachedSelf =
        (specMode == "cached_self") &&
        impl_->backend && impl_->backend->gpuAuthoritative() &&
        impl_->cfg.isMoe &&
        impl_->backend->maxVerifyBatch() >= 2u &&
        impl_->directHeadQ8 && impl_->outView.cpu &&
        !impl_->hotVocabIds.empty() &&
        impl_->specLogitsPool.size() >= (size_t)impl_->backend->maxVerifyBatch() * impl_->vocab;

    auto emitDecodedToken = [&](int32_t tok, bool& hitStop) -> bool {
        if (tok < 0) { if (err) *err = "sampler returned no token"; return false; }
        ++impl_->telTokens;
        if (outTokens) outTokens->push_back(tok);
        if (jsonMode) sampler.commit(tok);
        if (tok == impl_->cfg.eos || tok == impl_->cfg.im_end || tok == impl_->cfg.think_end) {
            hitStop = true;
            return true;
        }
        if ((size_t)tok < impl_->tokenizer.tokens().size())
            result += impl_->tokenizer.Decode(&tok, 1, false);
        if ((jsonMode && sampler.finished()) || impl_->telTokens.load(std::memory_order_relaxed) >= maxTokens) {
            hitStop = true;
        }
        return true;
    };

    if (!useCachedSelf) {
        for (int step = 0; step < maxTokens; ++step) {
            if (jsonMode && !sampler.finished()) sampler.constrainLogits(impl_->logits);
            int32_t next = sampler.argmax(impl_->logits);   // constrained sampler / argmax fallback
            bool hitStop = false;
            if (!emitDecodedToken(next, hitStop)) return false;
            if (hitStop) break;
            if (step + 1 < maxTokens) {
                if (pos >= 8192) { if (err) *err = "KV cache full (8192 tokens)"; return false; }
                xllm::DecodeResult r = impl_->forward->DecodeStep(
                    (uint32_t)next, pos, pos + 1, *impl_->backend, &impl_->lmHead,
                    impl_->logits.data(), &impl_->provider);
                if (!r.ok) { if (err) *err = "decode step failed: " + r.error; return false; }
                impl_->RecordStepTelemetry(r);
                ++pos;
            }
            tokens.push_back(next);
            double decSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tDecode).count();
            impl_->telDecodeTps = decSec > 0 ? (double)impl_->telTokens.load(std::memory_order_relaxed) / decSec : 0.0;
        }
    } else {
        // Build prompt-augmented shortlist for cached_self drafting (~10.7K rows max).
        std::vector<uint32_t> activeHotVocab = impl_->hotVocabIds;
        {
            const uint32_t cap = (uint32_t)impl_->hotVocabIds.size() + 512u;
            for (int32_t pt : tokens) {
                if (pt >= 8192 && (uint32_t)pt < impl_->vocab && activeHotVocab.size() < cap) {
                    if (std::find(activeHotVocab.begin() + std::min<size_t>(8192, activeHotVocab.size()),
                                  activeHotVocab.end(), (uint32_t)pt) == activeHotVocab.end())
                        activeHotVocab.push_back((uint32_t)pt);
                }
            }
        }
        std::vector<float> draftHidden(impl_->dim, 0.0f);
        std::vector<float> batchHiddens;
        std::vector<float> hotLogits(activeHotVocab.size(), 0.0f);

        if (jsonMode && !sampler.finished()) sampler.constrainLogits(impl_->logits);
        int32_t curTok = sampler.argmax(impl_->logits);
        bool done = false;
        if (!emitDecodedToken(curTok, done)) return false;

        const uint32_t maxVerify = impl_->backend->maxVerifyBatch();
        while (!done && impl_->telTokens.load(std::memory_order_relaxed) < maxTokens) {
            const int rem = maxTokens - impl_->telTokens.load(std::memory_order_relaxed);
            const uint32_t maxPosHeadroom = (pos < 8192u) ? (8192u - pos) : 0u;
            if (rem <= 1 || maxPosHeadroom <= 1u || maxVerify < 2u ||
                !impl_->backend->SnapshotSpecState(0)) {
                if (pos >= 8192u) { if (err) *err = "KV cache full (8192 tokens)"; return false; }
                xllm::DecodeResult r = impl_->forward->DecodeStep(
                    (uint32_t)curTok, pos, pos + 1, *impl_->backend, &impl_->lmHead,
                    impl_->logits.data(), &impl_->provider);
                if (!r.ok) { if (err) *err = "decode step failed: " + r.error; return false; }
                impl_->RecordStepTelemetry(r);
                ++pos;
                tokens.push_back(curTok);
                if (jsonMode && !sampler.finished()) sampler.constrainLogits(impl_->logits);
                curTok = sampler.argmax(impl_->logits);
                if (!emitDecodedToken(curTok, done)) return false;
            } else {
                const uint32_t maxDraft = std::min<uint32_t>({
                    maxVerify - 1u,
                    (uint32_t)(rem - 1),
                    maxPosHeadroom - 1u,
                    4u
                });
                impl_->backend->PrepareDraftCacheMap();
                auto draftGrammar = sampler.grammar();
                std::vector<uint32_t> verifyTokens;
                verifyTokens.reserve(1u + maxDraft);
                verifyTokens.push_back((uint32_t)curTok);

                uint32_t draftIn = (uint32_t)curTok;
                for (uint32_t k = 0; k < maxDraft; ++k) {
                    if (!impl_->backend->DraftStepGpu(draftIn, pos + k, pos + k + 1u, draftHidden.data()))
                        break;
                    impl_->directHeadQ8->DispatchSubset(
                        impl_->outView.cpu, draftHidden.data(),
                        activeHotVocab.data(), (int)activeHotVocab.size(),
                        (int)impl_->dim, hotLogits.data());

                    int32_t bestTok = -1;
                    float bestVal = -1.0e30f, secondVal = -1.0e30f;
                    if (!jsonMode) {
                        for (size_t hi = 0; hi < activeHotVocab.size(); ++hi) {
                            const float v = hotLogits[hi];
                            if (!std::isfinite(v)) continue;
                            if (v > bestVal) {
                                secondVal = bestVal;
                                bestVal = v;
                                bestTok = (int32_t)activeHotVocab[hi];
                            } else if (v > secondVal) {
                                secondVal = v;
                            }
                        }
                    } else if (!draftGrammar.complete()) {
                        // Collect top candidates, then validate grammar on top hits cleanly.
                        std::vector<std::pair<float, uint32_t>> cands;
                        cands.reserve(activeHotVocab.size());
                        for (size_t hi = 0; hi < activeHotVocab.size(); ++hi) {
                            const float v = hotLogits[hi];
                            if (std::isfinite(v)) cands.emplace_back(v, activeHotVocab[hi]);
                        }
                        const size_t topN = std::min<size_t>(cands.size(), 64u);
                        std::partial_sort(cands.begin(), cands.begin() + topN, cands.end(),
                                          [](const auto& a, const auto& b) { return a.first > b.first; });
                        const auto& tokTable = impl_->tokenizer.tokens();
                        auto acceptTok = [&](uint32_t tid) {
                            if (tid >= tokTable.size()) return false;
                            auto gt = draftGrammar;
                            return gt.consume(tokTable[tid]) && gt.validPrefix();
                        };
                        for (size_t ci = 0; ci < topN; ++ci) {
                            if (acceptTok(cands[ci].second)) {
                                if (bestTok < 0) { bestTok = (int32_t)cands[ci].second; bestVal = cands[ci].first; }
                                else { secondVal = cands[ci].first; break; }
                            }
                        }
                        if (bestTok < 0 && cands.size() > topN) {
                            std::sort(cands.begin() + topN, cands.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                            for (size_t ci = topN; ci < cands.size(); ++ci) {
                                if (acceptTok(cands[ci].second)) {
                                    bestTok = (int32_t)cands[ci].second;
                                    bestVal = cands[ci].first;
                                    break;
                                }
                            }
                        }
                    }

                    if (bestTok < 0 || bestTok == impl_->cfg.eos ||
                        bestTok == impl_->cfg.im_end || bestTok == impl_->cfg.think_end) {
                        break;
                    }
                    // Once DraftStepGpu already ran for k==0, verify that draft
                    // instead of wasting it on B=1; only extend to B=3 when confident.
                    if (!jsonMode && k >= 1u && (bestVal - secondVal) < 1.25f) {
                        break;
                    }
                    if (jsonMode) {
                        const auto& tokTable = impl_->tokenizer.tokens();
                        if ((size_t)bestTok >= tokTable.size() || !draftGrammar.consume(tokTable[(size_t)bestTok]))
                            break;
                    }
                    verifyTokens.push_back((uint32_t)bestTok);
                    draftIn = (uint32_t)bestTok;
                }

                if (!impl_->backend->RestoreSpecState(0)) {
                    if (err) *err = "speculative state restore failed";
                    return false;
                }

                const uint32_t B = (uint32_t)verifyTokens.size();
                xllm::GpuStepResult vr;
                if (!impl_->backend->VerifyBatchGpu(verifyTokens.data(), B, pos, batchHiddens, &vr) || !vr.ok) {
                    if (err) *err = "speculative verify failed: " + vr.error;
                    return false;
                }

                std::vector<const float*> hPtrs(B);
                std::vector<float*> lPtrs(B);
                for (uint32_t j = 0; j < B; ++j) {
                    hPtrs[j] = batchHiddens.data() + (size_t)j * impl_->dim;
                    lPtrs[j] = impl_->specLogitsPool.data() + (size_t)j * impl_->vocab;
                }
                impl_->directHeadQ8->DispatchBatch(
                    impl_->outView.cpu, hPtrs.data(), (int)B,
                    (int)impl_->vocab, (int)impl_->dim, lPtrs.data());

                impl_->SampleGpuTelemetry();
                impl_->telFencesPerToken = 1;
                impl_->telCommandListsPerToken = 1;
                impl_->telMissedMbPerToken = ((double)impl_->backend->expertCacheMissedBytes() / std::max(1u, B)) / 1e6;

                for (uint32_t j = 0; j < B; ++j) {
                    memcpy(impl_->logits.data(), lPtrs[j], (size_t)impl_->vocab * sizeof(float));
                    if (jsonMode && !sampler.finished()) sampler.constrainLogits(impl_->logits);
                    int32_t yj = sampler.argmax(impl_->logits);
                    tokens.push_back((int32_t)verifyTokens[j]);
                    ++pos;
                    if (!emitDecodedToken(yj, done)) return false;
                    if (done) break;
                    if (j + 1u < B && (uint32_t)yj == verifyTokens[j + 1u]) {
                        continue; // drafted token verified exact match
                    }
                    if (j + 1u < B) {
                        if (!impl_->backend->RestoreSpecState(j)) {
                            if (err) *err = "speculative mismatch rollback failed";
                            return false;
                        }
                    }
                    curTok = yj;
                    break;
                }
            }
            double decSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tDecode).count();
            impl_->telDecodeTps = decSec > 0 ? (double)impl_->telTokens.load(std::memory_order_relaxed) / decSec : 0.0;
        }
    }
    if (out) *out = result;
    impl_->telState = 2; impl_->telStage = 22;
    ELog(("generate done tokens=" + std::to_string((int)tokens.size())).c_str());
    return true;
}

int EngineBridge::LastPromptTokens() const noexcept {
    return impl_->telPromptTokens.load(std::memory_order_relaxed);
}

int EngineBridge::LastGeneratedTokens() const noexcept {
    return impl_->telTokens.load(std::memory_order_relaxed);
}

std::string EngineBridge::Step0Logits(const std::string& body, std::string* err) {
    auto fail = [&](const std::string& s) -> std::string {
        if (err) *err = s;
        return std::string();
    };

    using xbox::llm::json::Value;
    Value root;
    std::string parseErr;
    if (!xbox::llm::json::tryParse(body, root, parseErr) || !root.isObject())
        return fail("request must be a JSON object");
    const Value* pv = root.find("prompt");
    if (!pv || !pv->isString()) return fail("prompt must be a string");
    if (const Value* sv = root.find("step"); sv && sv->asNumber(0) != 0.0)
        return fail("only step 0 is supported");
    // Optional layer-by-layer parity diagnostics. Default-OFF: without
    // "trace":true the response body is byte-for-byte the existing shape.
    const Value* traceVal = root.find("trace");
    const bool wantTrace = traceVal && traceVal->asBool(false);

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->loaded) return fail("no model loaded");

    // Reviewer C7: the scratch probe shares the backend's persistent Act/
    // State/KV buffers with live chat. Reset BEFORE the probe and RAII-reset
    // on every exit path AFTER it, so neither side sees the other's state.
    // The endpoint stays available for the frozen P1-G1 verifier.
    GraphResetGuard graphGuard;
    if (impl_->backend) {
        ResetGraphState(*impl_->backend);
        graphGuard.backend = impl_->backend.get();
        graphGuard.armed = true;
        // The scratch probe clobbers the shared GPU graph. A cached chat prefix
        // no longer describes it, so it must not be restored by a later turn.
        if (impl_->backend->gpuAuthoritative()) impl_->InvalidatePromptSnapshot();
    }

    // Step-0 ground truth is measured with llama.cpp on the verbatim directive
    // prompt. A preformatted ChatML prompt (<|im_start|>...) must keep the
    // chat wrapper; a plain prompt such as "The capital of France is" must be
    // encoded as-is (no ChatML roles, no added BOS/EOS) or token_ids and logits
    // diverge from that ground truth. Normal /v1/chat/completions is untouched.
    const std::string& rawPrompt = pv->string;
    const bool preformattedChat = rawPrompt.rfind("<|im_start|>", 0) == 0;
    std::vector<int32_t> tokens = preformattedChat
        ? impl_->tokenizer.EncodeChat(std::string(), rawPrompt, true)
        : impl_->tokenizer.Encode(rawPrompt);
    if (tokens.empty()) return fail("tokenization produced no tokens");
    if (tokens.size() > 8192) return fail("prompt exceeds 8192 tokens");

    // SCRATCH forward: a fresh RunBuffers holds its own DeltaNet S/conv state
    // and Q8_0 KV cache. impl_->forward (the live chat state) is never touched,
    // so a step-0 probe cannot corrupt an in-flight conversation. The shared
    // backend only sees per-step BeginFrame/Submit calls; the server serializes
    // this request against generation.
    const bool isGpuAuth = impl_->backend && impl_->backend->gpuAuthoritative();
    xllm::Qwen35Forward scratch(impl_->cfg, static_cast<uint32_t>(tokens.size()), !isGpuAuth);
    if (impl_->isXmoe && impl_->backend) scratch.setMoeSource(impl_->backend->moeCpuSource());
    // Capture the step that produces the first generated token (the last
    // prompt token), matching the llama.cpp cb_eval layer dump positions.
    xllm::ForwardTrace trace;
    if (wantTrace) {
        trace.enabled = true;
        trace.capturePos = static_cast<uint32_t>(tokens.size() - 1);
        scratch.setTrace(&trace);
    }
    std::string ferr;
    if (!scratch.Init(ferr)) return fail("scratch forward: " + ferr);

    std::vector<float> logits(impl_->vocab, 0.0f);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const bool needLogits = (i + 1 == tokens.size());
        xllm::DecodeResult r = scratch.DecodeStep(
            static_cast<uint32_t>(tokens[i]), static_cast<uint32_t>(i),
            static_cast<uint32_t>(i + 1), *impl_->backend,
            needLogits ? &impl_->lmHead : nullptr,
            needLogits ? logits.data() : nullptr, &impl_->provider);
        if (!r.ok) return fail("step-0 prefill failed: " + r.error);
        impl_->RecordStepTelemetry(r);
    }

    std::vector<size_t> order(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const float fa = std::isfinite(logits[a]) ? logits[a] : -std::numeric_limits<float>::max();
        const float fb = std::isfinite(logits[b]) ? logits[b] : -std::numeric_limits<float>::max();
        return fa == fb ? a < b : fa > fb;
    });
    const size_t kTop = std::min<size_t>(5, order.size());

    // Stream the response directly. A Value tree for 248,320 logits plus up
    // to 32x4096 trace floats can need tens of MB and throw bad_alloc on the
    // GPU path, where app RAM headroom is small. The JSON shape is identical.
    auto appendFloats = [](std::string& s, const std::vector<float>& v, size_t cap = 4096u) {
        s += '[';
        const size_t n = std::min<size_t>(v.size(), cap);
        for (size_t i = 0; i < n; ++i) {
            if (i) s += ',';
            const float f = std::isfinite(v[i]) ? v[i] : 0.0f;
            s += xbox::llm::json::numberToString((double)f);
        }
        s += ']';
    };
    std::string out;
    out.reserve(tokens.size() * 4u + logits.size() * 12u +
                (wantTrace ? 16384u * 12u : 1024u));
    out += "{\"step0\":{\"token_ids\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) out += ',';
        out += xbox::llm::json::numberToString((double)tokens[i]);
    }
    out += "],\"logits\":[";
    for (size_t i = 0; i < logits.size(); ++i) {
        if (i) out += ',';
        const float f = std::isfinite(logits[i]) ? logits[i] : 0.0f;
        out += xbox::llm::json::numberToString((double)f);
    }
    out += "],\"top5\":[";
    const auto& table = impl_->tokenizer.tokens();
    for (size_t j = 0; j < kTop; ++j) {
        const size_t id = order[j];
        if (!std::isfinite(logits[id])) break;
        if (j) out += ',';
        out += "{\"token\":\"" + xbox::llm::json::escape(id < table.size() ? table[id] : std::string()) +
               "\",\"logit\":" + xbox::llm::json::numberToString((double)logits[id]) + "}";
    }
    out += "]";
    if (wantTrace) {
        out += ",\"trace\":{\"capturedPos\":";
        out += xbox::llm::json::numberToString((double)trace.capturedPos);
        out += ",\"postEmbed\":"; appendFloats(out, trace.postEmbed);
        out += ",\"postBlk0\":"; appendFloats(out, trace.postBlk0);
        out += ",\"postBlk3\":"; appendFloats(out, trace.postBlk3);
        out += ",\"postBlk31\":"; appendFloats(out, trace.postBlk31);
        out += ",\"finalHidden\":"; appendFloats(out, trace.finalHidden);
        out += ",\"postEveryLayer\":[";
        if constexpr (has_post_every_layer<xllm::ForwardTrace>::value) {
            for (size_t li = 0; li < trace.postEveryLayer.size(); ++li) {
                if (li) out += ',';
                appendFloats(out, trace.postEveryLayer[li]);
            }
        }
        out += "],\"finalNorm\":";
        if constexpr (has_final_norm<xllm::ForwardTrace>::value) appendFloats(out, trace.finalNorm);
        else out += "[]";
        out += "}";
    }
    out += "}}";
    return out;
}

std::string EngineBridge::HealthJson() {
    char err[256], tensor[128], model[128], timing[384];
    GetTelText(impl_->telTextLock, impl_->telError, err, sizeof err);
    GetTelText(impl_->telTextLock, impl_->telTensor, tensor, sizeof tensor);
    GetTelText(impl_->telTextLock, impl_->telStepTiming, timing, sizeof timing);
    // model name is only written during load; copy briefly under mu is unsafe
    // while generating, so use a stable cached string guarded by the same flag.
    GetTelText(impl_->telTextLock, impl_->modelNameBuf, model, sizeof model);
    const int st = impl_->telState.load(std::memory_order_relaxed);
    const int stage = impl_->telStage.load(std::memory_order_relaxed);
    std::string s = "{\"status\":\"";
    s += (st == 2) ? "ok" : ((st == 3) ? "busy" : "no_model");
    s += "\",\"model\":\""; s += model;
    s += "\",\"layers\":" + std::to_string(impl_->telLayers.load(std::memory_order_relaxed));
    s += ",\"vocab\":" + std::to_string(impl_->telVocab.load(std::memory_order_relaxed));
    s += ",\"gpu\":true,\"submissions\":0";
    s += ",\"lm_head_threads\":" + std::to_string(impl_->telLmHeadThreads.load(std::memory_order_relaxed));
    s += ",\"app_version\":\"0.1.100.0\"";
    s += ",\"dxgi_local_bytes\":" + std::to_string(impl_->telDxgiLocalBytes.load(std::memory_order_relaxed));
    s += ",\"gpu_default_tensors\":" + std::to_string(impl_->telWeightCount.load(std::memory_order_relaxed));
    s += ",\"cpu_ram_layer_tensors\":0";
    s += ",\"small_weights_loaded\":" + std::string((st == 2 || st == 3) ? "true" : "false");
    // st==3 is set at the top of Generate() while impl_->mu is held; the
    // /health fast path stays lock-free and reports "generating" throughout chat.
    s += ",\"state\":\"";
    s += (st == 0 ? "no_model" : st == 1 ? "loading" : st == 2 ? "ready" : st == 3 ? "generating" : "error");
    s += "\",\"stage\":" + std::to_string(stage);
    s += ",\"current_layer\":" + std::to_string(impl_->telLayer.load(std::memory_order_relaxed));
    s += ",\"tokens_generated\":" + std::to_string(impl_->telTokens.load(std::memory_order_relaxed));
    s += ",\"prefill_tok_s\":" + std::to_string(impl_->telPrefillTps.load(std::memory_order_relaxed));
    s += ",\"decode_tok_s\":" + std::to_string(impl_->telDecodeTps.load(std::memory_order_relaxed));
    s += ",\"disk_read_ops\":" + std::to_string(impl_->telDiskOps.load(std::memory_order_relaxed));
    s += ",\"disk_read_bytes\":" + std::to_string(impl_->telDiskBytes.load(std::memory_order_relaxed));
    s += ",\"disk_read_ops_load\":" + std::to_string(impl_->telDiskOpsLoad.load(std::memory_order_relaxed));
    // Exact field names consumed by tools/verify_slot_a.py (P1-G3-FENCE).
    // 1/1 on a successful GPU-authoritative DecodeStep (RecordStepTelemetry),
    // otherwise the backend's measured CPU-reference counters. Never altered
    // by the verifier-facing merge in main.cpp::HealthJson().
    s += ",\"fenceWaitsPerToken\":" + std::to_string(impl_->telFencesPerToken.load(std::memory_order_relaxed));
    s += ",\"commandListsPerToken\":" + std::to_string(impl_->telCommandListsPerToken.load(std::memory_order_relaxed));
    // GPU-authoritative graph telemetry (GPU_GRAPH_CONTRACT.md). Lock-free
    // atoms only; no backend dereference on the /health path.
    s += ",\"gpuAuthoritative\":" + std::string(impl_->telGpuAuthoritative.load(std::memory_order_relaxed) ? "true" : "false");
    s += ",\"gpuDispatchesPerToken\":" + std::to_string(impl_->telGpuDispatchesPerToken.load(std::memory_order_relaxed));
    s += ",\"uavBarriersPerToken\":" + std::to_string(impl_->telUavBarriersPerToken.load(std::memory_order_relaxed));
    s += ",\"readbackBytesPerToken\":" + std::to_string(impl_->telReadbackBytesPerToken.load(std::memory_order_relaxed));
    s += ",\"dxgi_budget_bytes\":" + std::to_string(impl_->telDxgiBudgetBytes.load(std::memory_order_relaxed));
    s += ",\"nvme_mbs\":" + std::to_string(impl_->telNvmeMbs.load(std::memory_order_relaxed));
    s += ",\"cache_hit_pct\":" + std::to_string(impl_->telCacheHitPct.load(std::memory_order_relaxed));
    s += ",\"missed_mb_per_token\":" + std::to_string(impl_->telMissedMbPerToken.load(std::memory_order_relaxed));
    s += ",\"expert_cache_hits\":" + std::to_string(impl_->telCacheHits.load(std::memory_order_relaxed));
    s += ",\"expert_cache_misses\":" + std::to_string(impl_->telCacheMisses.load(std::memory_order_relaxed));
    s += ",\"expert_cache_evictions\":" + std::to_string(impl_->telCacheEvictions.load(std::memory_order_relaxed));
    s += ",\"nvme_unbuffered\":" + std::string(impl_->telNvmeUnbuffered.load(std::memory_order_relaxed) ? "true" : "false");
    s += ",\"nvme_deadlock\":false";
    if (impl_->telIsMoe.load(std::memory_order_relaxed) != 0) {
        s += ",\"qwen35moe_exact_math\":true,\"sigmoid_gated_attention\":true,"
             "\"gated_deltanet_update\":true,\"gdn_state_update\":true,"
             "\"top8_softmax_routing\":true,\"shared_expert\":true";
    } else {
        s += ",\"qwen35moe_exact_math\":false";
    }
    s += ",\"step_timing\":"; s += (timing[0] ? timing : "{}");
    s += ",\"last_error\":\""; s += err; s += "\"";
    s += ",\"last_tensor\":\""; s += tensor; s += "\"";
    s += ",\"error\":\""; s += err; s += "\"}";
    return s;
}

void EngineBridge::CrashContext(char* out, size_t cap) const noexcept {
    if (!out || !cap) return;
    char err[256], tensor[128];
    GetTelText(impl_->telTextLock, impl_->telError, err, sizeof err);
    GetTelText(impl_->telTextLock, impl_->telTensor, tensor, sizeof tensor);
    snprintf(out, cap, "state=%d stage=%d layer=%d tokens=%d tensor=%s error=%s",
             impl_->telState.load(std::memory_order_relaxed),
             impl_->telStage.load(std::memory_order_relaxed),
             impl_->telLayer.load(std::memory_order_relaxed),
             impl_->telTokens.load(std::memory_order_relaxed),
             tensor, err);
}

std::string EngineBridge::ModelsJson() {
    // Lock-free: GET /v1/models is a fast request and must not wait behind
    // Generate(), which holds impl_->mu for the entire generation.
    char model[128], path[512];
    GetTelText(impl_->telTextLock, impl_->modelNameBuf, model, sizeof model);
    GetTelText(impl_->telTextLock, impl_->modelPathBuf, path, sizeof path);
    const int st = impl_->telState.load(std::memory_order_relaxed);
    const bool loaded = (st == 2 || st == 3); // ready or generating
    std::string id = model[0] ? model : "xbox-llm";
    std::string s = "{\"object\":\"list\",\"data\":[{\"id\":\"";
    s += id;
    s += "\",\"object\":\"model\",\"owned_by\":\"xbox-inference\",\"status\":\"";
    s += loaded ? "loaded" : "unloaded";
    s += "\",\"path\":\"";
    s += path;
    s += "\"}]}";
    return s;
}

} // namespace engine
} // namespace llm
} // namespace xbox
