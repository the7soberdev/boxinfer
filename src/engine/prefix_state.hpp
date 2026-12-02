// P1-G4-CACHE: prefix detection + prompt-boundary state orchestration.
// Internal header shared by EngineBridge and the local tests. Pure helpers keep
// the reuse decision testable with a fake backend (no GPU, no live model).
#pragma once

#include "../forward/qwen35_forward.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace xbox {
namespace llm {
namespace engine {
namespace detail {

// How many leading tokens of `tokens` can be served by a snapshot taken at the
// end of `prev`. A full-prompt boundary snapshot is only valid when the WHOLE
// previous prompt is a strict real-token prefix of the new one: otherwise the
// captured state is at prev.size() while prefill would resume earlier, which
// would silently replay tokens on a state that already consumed them.
// Returns 0 (cold start) for no snapshot, equal/short prompts, or divergence.
inline size_t ReusablePrefixTokens(const std::vector<int32_t>& tokens,
                                   const std::vector<int32_t>& prev,
                                   bool snapshotValid) noexcept {
    if (!snapshotValid || prev.empty() || tokens.size() <= prev.size()) return 0;
    for (size_t i = 0; i < prev.size(); ++i)
        if (tokens[i] != prev[i]) return 0;
    return prev.size();
}

// Compact KV layout descriptor derived from the model config. Both backends
// use per-layer [kvHead][maxSeq][kvTokenBytes], K region then V region.
struct KvLayout {
    uint32_t heads = 0, tokenBytes = 0, layers = 0, maxSeq = 0;
    uint64_t fullBytes = 0;    // one full K (or V) cache, all layers

    explicit KvLayout(const xllm::ModelConfig& c, uint32_t maxSeqValue)
        : heads(c.n_head_kv), tokenBytes((c.head_k_dim / 32u) * 34u),
          maxSeq(maxSeqValue)
    {
        layers = 0;
        for (uint32_t i = 0; i < c.n_layer; ++i) if (!c.isRecurrent(i)) ++layers;
        fullBytes = (uint64_t)layers * heads * maxSeq * tokenBytes;
    }
    uint64_t compactBytes(uint32_t tokens) const noexcept {
        return (uint64_t)layers * heads * tokens * tokenBytes;
    }
};

// Restore a captured prompt boundary into the GPU graph (backend override) or
// the CPU-reference RunBuffers. Only [0, tokenCount) of each KV head is
// written; positions at/after tokenCount are left unchanged and are always
// overwritten by the delta prefill before attention can read them. Recurrent
// GDN/conv state is UNPACKED from contiguous per-layer slices back to the
// ORIGINAL layer offsets; attention-layer slices are never touched.
// Returns false when there is nothing valid to restore; the caller must then
// cold-start with ResetGraphState.
inline bool RestoreBoundaryState(xllm::IComputeBackend& backend,
                                 const xllm::ModelConfig& cfg,
                                 xllm::RunBuffers* cpuBuffers,
                                 const xllm::GraphStateSnapshot& snap) {
    if (!snap.valid || snap.tokenCount == 0) return false;
    bool ok = false;
    if (backend.gpuAuthoritative()) {
        ok = backend.RestoreGraphState(snap);   // backend validates its own layout
    } else if (cpuBuffers) {
        const KvLayout L(cfg, (uint32_t)0);     // maxSeq comes from the live cache
        const xllm::RecurrentStateLayout R(cfg, 0);   // CPU: conv_kernel-1 taps
        const size_t perLayer = cpuBuffers->kCache.size() / (L.layers ? L.layers : 1u);
        const uint32_t maxSeq = L.heads && L.tokenBytes
            ? (uint32_t)(perLayer / (L.heads * L.tokenBytes)) : 0;
        const uint64_t want = (uint64_t)L.layers * L.heads * snap.tokenCount * L.tokenBytes;
        // Full layout guards: KV geometry, packed recurrent count/strides and
        // the live buffer sizes must all agree before any state is replayed.
        const bool layoutOk = maxSeq != 0 && R.recurrent != 0 && R.gdnPerLayer != 0 &&
            snap.attnLayers == L.layers &&
            snap.kvHeads == L.heads && snap.kvTokenBytes == L.tokenBytes &&
            snap.kvFullBytes == (uint64_t)L.layers * perLayer &&
            snap.kPrefix.size() == want && snap.vPrefix.size() == want &&
            snap.totalLayers == R.layers && snap.recurrentLayers == R.recurrent &&
            snap.gdnFloatsPerLayer == R.gdnPerLayer &&
            snap.convFloatsPerLayer == R.convPerLayer &&
            snap.gdnState.size() == R.gdnFloats &&
            snap.convState.size() == R.convFloats &&
            cpuBuffers->gdnState.size() == (size_t)R.layers * R.gdnPerLayer &&
            cpuBuffers->convState.size() == (size_t)R.layers * R.convPerLayer &&
            snap.tokenCount <= maxSeq;
        if (layoutOk) {
            // Unpack each packed recurrent slice to its ORIGINAL layer offset.
            size_t packed = 0;
            for (uint32_t il = 0; il < R.layers; ++il) {
                if (!cfg.isRecurrent(il)) continue;
                memcpy(cpuBuffers->gdnState.data() + (size_t)il * R.gdnPerLayer,
                       snap.gdnState.data() + (size_t)packed * R.gdnPerLayer,
                       (size_t)R.gdnPerLayer * sizeof(float));
                memcpy(cpuBuffers->convState.data() + (size_t)il * R.convPerLayer,
                       snap.convState.data() + (size_t)packed * R.convPerLayer,
                       (size_t)R.convPerLayer * sizeof(float));
                ++packed;
            }
            // memcpy per (layer, head): one contiguous tokenCount*tokenBytes run.
            const uint64_t run = (uint64_t)snap.tokenCount * L.tokenBytes;
            for (uint32_t il = 0; il < L.layers; ++il) {
                for (uint32_t h = 0; h < L.heads; ++h) {
                    const size_t base = (size_t)il * perLayer + (size_t)h * maxSeq * L.tokenBytes;
                    const size_t src = ((size_t)il * L.heads + h) * (size_t)run;
                    memcpy(cpuBuffers->kCache.data() + base, snap.kPrefix.data() + src, (size_t)run);
                    memcpy(cpuBuffers->vCache.data() + base, snap.vPrefix.data() + src, (size_t)run);
                }
            }
            ok = true;
        }
    }
    return ok;
}

// Capture the state AFTER prefill and BEFORE empty-think suppression / decode.
// `out` is only valid when the capture succeeded; a failed GPU capture clears
// it so it can never publish a stale prefix. Recurrent layers are packed in
// increasing original-layer order; attention layers are deliberately skipped.
inline bool CaptureBoundaryState(xllm::IComputeBackend& backend,
                                 const xllm::ModelConfig& cfg,
                                 const xllm::RunBuffers* cpuBuffers,
                                 uint32_t tokenCount,
                                 xllm::GraphStateSnapshot& out) {
    out.reset();
    if (tokenCount == 0) return false;
    bool ok = false;
    if (backend.gpuAuthoritative()) {
        ok = backend.SnapshotGraphState(out, tokenCount);  // backend resets first
    } else if (cpuBuffers) {
        // CPU holds the same [layer][head][maxSeq][tokenBytes] KV layout;
        // validate the live cache size before slicing so a config mismatch
        // cannot OOB. The recurrent state is packed from live layer offsets.
        KvLayout L(cfg, 0);
        const xllm::RecurrentStateLayout R(cfg, 0);   // CPU: conv_kernel-1 taps
        const size_t perLayer = cpuBuffers->kCache.size() / (L.layers ? L.layers : 1u);
        const uint32_t maxSeq = (L.heads && L.tokenBytes)
            ? (uint32_t)(perLayer / (L.heads * L.tokenBytes)) : 0;
        const bool stateOk = R.recurrent != 0 && R.gdnPerLayer != 0 &&
            cpuBuffers->gdnState.size() == (size_t)R.layers * R.gdnPerLayer &&
            cpuBuffers->convState.size() == (size_t)R.layers * R.convPerLayer &&
            cpuBuffers->kCache.size() == cpuBuffers->vCache.size();
        if (maxSeq && tokenCount <= maxSeq && stateOk) {
            out.gdnState.resize((size_t)R.gdnFloats);
            out.convState.resize((size_t)R.convFloats);
            size_t packed = 0;
            for (uint32_t il = 0; il < R.layers; ++il) {
                if (!cfg.isRecurrent(il)) continue;
                memcpy(out.gdnState.data() + (size_t)packed * R.gdnPerLayer,
                       cpuBuffers->gdnState.data() + (size_t)il * R.gdnPerLayer,
                       (size_t)R.gdnPerLayer * sizeof(float));
                memcpy(out.convState.data() + (size_t)packed * R.convPerLayer,
                       cpuBuffers->convState.data() + (size_t)il * R.convPerLayer,
                       (size_t)R.convPerLayer * sizeof(float));
                ++packed;
            }
            const size_t run = (size_t)tokenCount * L.tokenBytes;
            const uint64_t want = (uint64_t)L.layers * L.heads * run;
            out.kPrefix.resize((size_t)want);
            out.vPrefix.resize((size_t)want);
            for (uint32_t il = 0; il < L.layers; ++il) {
                for (uint32_t h = 0; h < L.heads; ++h) {
                    const size_t base = (size_t)il * perLayer + (size_t)h * maxSeq * L.tokenBytes;
                    const size_t dst = ((size_t)il * L.heads + h) * run;
                    memcpy(out.kPrefix.data() + dst, cpuBuffers->kCache.data() + base, run);
                    memcpy(out.vPrefix.data() + dst, cpuBuffers->vCache.data() + base, run);
                }
            }
            out.tokenCount = tokenCount;
            out.kvHeads = L.heads;
            out.kvTokenBytes = L.tokenBytes;
            out.attnLayers = L.layers;
            out.kvFullBytes = (uint64_t)L.layers * perLayer;
            out.totalLayers = R.layers;
            out.recurrentLayers = R.recurrent;
            out.gdnFloatsPerLayer = R.gdnPerLayer;
            out.convFloatsPerLayer = R.convPerLayer;
            out.valid = true;
            ok = true;
        }
    }
    if (!ok) { out.reset(); return false; }
    return true;
}

} // namespace detail
} // namespace engine
} // namespace llm
} // namespace xbox
