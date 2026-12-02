// Local (Linux) tests for P1-G4-CACHE compact prefix detection and the
// restore -> prefill -> capture ordering contract. No GPU, no live model: a
// fake backend records graph-state calls; a synthetic ModelConfig + RunBuffers
// exercises the exact compact KV slice layout on the CPU-reference path.
// The recurrent state is validated as RECURRENT-ONLY, packed in layer order.
#include "../../src/engine/prefix_state.hpp"
#include "../../src/forward/qwen35_forward.h"

#include <cstdio>
#include <string>
#include <vector>

using xbox::llm::engine::detail::CaptureBoundaryState;
using xbox::llm::engine::detail::RestoreBoundaryState;
using xbox::llm::engine::detail::ReusablePrefixTokens;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } else { ++g_fail; \
    fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

// Fake backend: records snapshot/restore calls and round-trips a compact GPU
// snapshot. Layout mirrors the real graphKv: [layer][head][token][bytes].
struct RecordingBackend : xllm::IComputeBackend {
    std::vector<std::string> trace;
    bool gpu = false, failSnapshot = false, failRestore = false;
    uint32_t seenTokenCount = 0;
    std::vector<float> restoredGdn, restoredConv;
    std::vector<uint8_t> restoredK, restoredV;

    explicit RecordingBackend(bool g) : gpu(g) {}
    bool gpuAuthoritative() const override { return gpu; }
    bool SnapshotGraphState(xllm::GraphStateSnapshot& snap, uint32_t tokenCount) override {
        trace.push_back("snapshot");
        seenTokenCount = tokenCount;
        if (failSnapshot) { snap.reset(); return false; }
        snap.gdnState = {1, 2, 3, 4};
        snap.convState = {5, 6};
        const size_t run = (size_t)tokenCount * 68u;
        snap.kPrefix.resize(1u * 2u * run);
        snap.vPrefix.resize(1u * 2u * run);
        for (size_t i = 0; i < snap.kPrefix.size(); ++i) snap.kPrefix[i] = (uint8_t)(i & 0xffu);
        for (size_t i = 0; i < snap.vPrefix.size(); ++i) snap.vPrefix[i] = (uint8_t)(200u + (i & 0x3fu));
        snap.tokenCount = tokenCount;
        snap.kvHeads = 2; snap.kvTokenBytes = 68; snap.attnLayers = 1;
        snap.kvFullBytes = 1u * 2u * 16u * 68u;  // layers*heads*maxSeq*tokenBytes
        snap.totalLayers = 4; snap.recurrentLayers = 3;
        snap.gdnFloatsPerLayer = 64; snap.convFloatsPerLayer = 96;
        snap.valid = true;
        return true;
    }
    bool RestoreGraphState(const xllm::GraphStateSnapshot& snap) override {
        trace.push_back("restore");
        if (failRestore || !snap.valid) return false;
        restoredGdn = snap.gdnState; restoredConv = snap.convState;
        restoredK = snap.kPrefix; restoredV = snap.vPrefix;
        seenTokenCount = snap.tokenCount;
        return true;
    }
    void BeginFrame() override {}
    void Embed(uint32_t, float*, uint32_t) override {}
    void MatVec(const char*, const float*, float*, uint32_t, uint32_t) override {}
    void RmsNorm(const char*, const float*, float*, uint32_t, float) override {}
    void Add(const float*, const float*, float*, uint32_t) override {}
    void SiluMul(const float*, const float*, float*, uint32_t) override {}
    void L2NormHeads(const float*, float*, uint32_t, uint32_t, float) override {}
    void RopePartialNeox(const float*, float*, uint32_t, uint32_t, uint32_t,
                         uint32_t, float, float) override {}
    void GdnStep(const float*, const float*, const float*, const float*, const float*,
                 const float*, const float*, float*, float*, uint32_t, uint32_t,
                 uint32_t, float) override {}
    void AttentionStep(const float*, const uint8_t*, const uint8_t*, uint32_t, uint32_t,
                       uint32_t, uint32_t, uint32_t, float, float*) override {}
    void SigmoidInPlace(float*, uint32_t) override {}
    void SoftplusBiasScale(float*, const float*, const float*, uint32_t) override {}
    void Conv1dDepthwise(const float*, const float*, float*, float*, uint32_t, uint32_t) override {}
    void QuantizeQ8_0(const float*, uint8_t*, uint32_t) override {}
    void FenceBeforeLmHead() override {}
    bool Submit() override { return true; }
};

static bool TraceIs(const std::vector<std::string>& t, const char* a,
                     const char* b = nullptr, const char* c = nullptr) {
    if (!a || t.size() < 1 || t[0] != a) return false;
    if (b && (t.size() < 2 || t[1] != b)) return false;
    if (c && (t.size() < 3 || t[2] != c)) return false;
    if (!b && t.size() != 1) return false;
    if (b && !c && t.size() != 2) return false;
    if (c && t.size() != 3) return false;
    return true;
}

// 1 attention layer (layer 3), 2 KV heads, head_k_dim=64 -> 68 B/token.
static xllm::ModelConfig TinyConfig() {
    xllm::ModelConfig c;
    c.arch = "qwen35";
    c.n_layer = 4; c.full_attn_interval = 4;
    c.n_embd = 16; c.n_ff = 32; c.n_head = 4; c.n_head_kv = 2;
    c.head_k_dim = 64; c.head_v_dim = 64; c.conv_kernel = 4;
    c.ssm_group = 2; c.ssm_dt_rank = 4; c.ssm_state = 4; c.vocab = 8;
    return c;
}

// Exact Qwythos-9B-v2 Slot A geometry (see ModelConfig::FromGguf validation).
static xllm::ModelConfig SlotAConfig() {
    xllm::ModelConfig c = TinyConfig();
    c.n_layer = 32;
    c.n_embd = 4096; c.n_ff = 14336; c.n_head = 16; c.n_head_kv = 4;
    c.head_k_dim = 256; c.head_v_dim = 256;
    c.ssm_group = 16; c.ssm_dt_rank = 32; c.ssm_state = 128; c.conv_kernel = 4;
    return c;
}

int main() {
    const xllm::ModelConfig cfg = TinyConfig();
    xbox::llm::engine::detail::KvLayout L(cfg, 0);
    CHECK(L.layers == 1 && L.heads == 2 && L.tokenBytes == 68,
          "synthetic compact KV layout (1 layer, 2 heads, 68 B/token)");
    const xllm::RecurrentStateLayout RT(cfg, 0);
    CHECK(RT.layers == 4 && RT.recurrent == 3 && RT.gdnPerLayer == 64 &&
          RT.convPerLayer == 96 && RT.gdnFloats == 192 && RT.convFloats == 288,
          "synthetic recurrent layout (3 of 4 layers, packed)");

    // ---- 1. Prefix detection: full strict prefix only -----------------------
    const std::vector<int32_t> prev{11, 22, 33};
    CHECK(ReusablePrefixTokens({11, 22, 33, 44, 55}, prev, true) == 3,
          "growing prompt reuses the full 3-token boundary");
    CHECK(ReusablePrefixTokens({11, 22, 33}, prev, true) == 0,
          "equal-length prompt is not a strict reuse");
    CHECK(ReusablePrefixTokens({11, 22}, prev, true) == 0,
          "shorter prompt cannot reuse a longer boundary");
    CHECK(ReusablePrefixTokens({11, 99, 33, 44}, prev, true) == 0,
          "diverging prefix is rejected (no silent token replay)");
    CHECK(ReusablePrefixTokens({11, 22, 33, 44}, prev, false) == 0,
          "no valid snapshot => cold start");
    CHECK(ReusablePrefixTokens({11, 22, 33, 44}, {}, true) == 0,
          "empty previous prompt => cold start");

    // ---- 2. Default backend methods keep doubles compiling ------------------
    xllm::CpuBackend plain(nullptr);
    xllm::GraphStateSnapshot scratch;
    CHECK(!plain.SnapshotGraphState(scratch, 5), "IComputeBackend default snapshot returns false");
    CHECK(!plain.RestoreGraphState(scratch), "IComputeBackend default restore returns false");

    // ---- 3. GPU-authoritative ordering with COMPACT KV ----------------------
    {
        RecordingBackend gpu(true);
        xllm::GraphStateSnapshot snap;
        CHECK(CaptureBoundaryState(gpu, cfg, nullptr, 5, snap),
              "GPU capture succeeds with tokenCount=5");
        CHECK(snap.tokenCount == 5 && snap.kPrefix.size() == 1u * 2u * 5u * 68u,
              "GPU snapshot stores ONLY the 5-token KV prefix (680 B per cache)");
        CHECK(gpu.seenTokenCount == 5, "backend received the exact tokenCount");
        CHECK(TraceIs(gpu.trace, "snapshot"), "capture is the first graph call");
        CHECK(snap.bytes() < 8u * 1024u * 1024u, "compact GPU snapshot stays well under 100 MiB");
        CHECK(snap.recurrentLayers == 3 && snap.gdnFloatsPerLayer == 64 &&
              snap.convFloatsPerLayer == 96, "GPU snapshot carries recurrent layout descriptor");

        const size_t reuse = ReusablePrefixTokens({11, 22, 33, 44}, prev, snap.valid);
        CHECK(reuse == 3, "reuse index equals previous prompt length");
        CHECK(RestoreBoundaryState(gpu, cfg, nullptr, snap), "GPU restore succeeds");
        CHECK(gpu.restoredGdn == std::vector<float>({1, 2, 3, 4}) &&
              gpu.restoredConv == std::vector<float>({5, 6}),
              "restore round-trips the packed recurrent state");
        CHECK(gpu.restoredK == snap.kPrefix && gpu.restoredV == snap.vPrefix,
              "restore round-trips the compact KV prefix");

        // delta prefill (reuse..end) would run here; capture the new boundary.
        xllm::GraphStateSnapshot next;
        CHECK(CaptureBoundaryState(gpu, cfg, nullptr, 6, next),
              "second capture succeeds");
        CHECK(next.tokenCount == 6 && next.kPrefix.size() == 1u * 2u * 6u * 68u,
              "new boundary snapshot grows by exactly one token of KV");
        CHECK(TraceIs(gpu.trace, "snapshot", "restore", "snapshot"),
              "order is snapshot / restore / snapshot (restore before prefill)");

        snap.reset();
        CHECK(!snap.valid && snap.tokenCount == 0 && snap.kPrefix.empty() && snap.vPrefix.empty(),
              "secure-zero reset invalidates and releases the compact snapshot");
        CHECK(snap.recurrentLayers == 0 && snap.gdnFloatsPerLayer == 0 &&
              snap.convFloatsPerLayer == 0, "secure-zero reset clears recurrent descriptor");
    }

    // ---- 4. CPU-reference compact KV + packed recurrent slice exactness -----
    {
        RecordingBackend cpu(false);
        const uint32_t maxSeq = 16, tokenCount = 5;
        xllm::RunBuffers b;
        CHECK(b.Init(cfg, maxSeq), "RunBuffers init");
        const size_t perLayer = b.kCache.size() / L.layers;
        CHECK(perLayer == (size_t)L.heads * maxSeq * L.tokenBytes,
              "CPU cache per-layer layout [head][maxSeq][tokenBytes]");
        for (size_t i = 0; i < b.kCache.size(); ++i) b.kCache[i] = (uint8_t)(i & 0xffu);
        for (size_t i = 0; i < b.vCache.size(); ++i) b.vCache[i] = (uint8_t)((i * 3u) & 0xffu);
        // Distinct per-layer values: layer 3 (attention) is a sentinel that
        // must NEVER be stored or overwritten by the recurrent snapshot.
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            for (size_t j = 0; j < RT.gdnPerLayer; ++j)
                b.gdnState[(size_t)il * RT.gdnPerLayer + j] = 10.0f * il + (float)j;
            for (size_t j = 0; j < RT.convPerLayer; ++j)
                b.convState[(size_t)il * RT.convPerLayer + j] = 100.0f * il + (float)j;
        }

        xllm::GraphStateSnapshot snap;
        CHECK(CaptureBoundaryState(cpu, cfg, &b, tokenCount, snap), "CPU capture succeeds");
        CHECK(snap.tokenCount == tokenCount && snap.attnLayers == 1 &&
              snap.kvHeads == 2 && snap.kvTokenBytes == 68 &&
              snap.kvFullBytes == (uint64_t)L.layers * perLayer,
              "CPU snapshot carries validated compact layout descriptor");
        CHECK(snap.totalLayers == 4 && snap.recurrentLayers == 3 &&
              snap.gdnFloatsPerLayer == 64 && snap.convFloatsPerLayer == 96,
              "CPU snapshot descriptor records recurrent-only packing");
        CHECK(snap.gdnState.size() == 192 && snap.convState.size() == 288,
              "CPU snapshot stores ONLY 3 recurrent layers (not all 4)");
        bool packedExact = true;
        for (uint32_t r = 0; r < RT.recurrent; ++r) {
            for (size_t j = 0; j < RT.gdnPerLayer; ++j)
                if (snap.gdnState[(size_t)r * RT.gdnPerLayer + j] != 10.0f * r + (float)j)
                    packedExact = false;
            for (size_t j = 0; j < RT.convPerLayer; ++j)
                if (snap.convState[(size_t)r * RT.convPerLayer + j] != 100.0f * r + (float)j)
                    packedExact = false;
        }
        CHECK(packedExact, "CPU capture packs recurrent layers in original order");
        CHECK(snap.kPrefix.size() == 1u * 2u * tokenCount * 68u &&
              snap.vPrefix.size() == snap.kPrefix.size(),
              "CPU snapshot is 680 B per cache, not the full 2176 B");
        bool prefixExact = true;
        for (uint32_t h = 0; h < L.heads; ++h)
            for (size_t j = 0; j < (size_t)tokenCount * L.tokenBytes; ++j) {
                const size_t src = (size_t)h * maxSeq * L.tokenBytes + j;
                const size_t dst = (size_t)h * (size_t)tokenCount * L.tokenBytes + j;
                if (snap.kPrefix[dst] != b.kCache[src] || snap.vPrefix[dst] != b.vCache[src])
                    prefixExact = false;
            }
        CHECK(prefixExact, "CPU capture copies exactly [0,tokenCount) per layer/head");
        CHECK(cpu.trace.empty(), "CPU path makes no backend graph calls");

        // Simulate decode mutating prefix AND tail; restore must fix prefix only.
        std::fill(b.kCache.begin(), b.kCache.end(), 0xEE);
        std::fill(b.vCache.begin(), b.vCache.end(), 0xDD);
        std::fill(b.gdnState.begin(), b.gdnState.end(), 99.0f);
        std::fill(b.convState.begin(), b.convState.end(), 98.0f);
        CHECK(RestoreBoundaryState(cpu, cfg, &b, snap), "CPU restore succeeds");
        bool restoredExact = true, tailUntouched = true, attentionUntouched = true;
        for (uint32_t r = 0; r < RT.recurrent; ++r) {
            for (size_t j = 0; j < RT.gdnPerLayer; ++j)
                if (b.gdnState[(size_t)r * RT.gdnPerLayer + j] != 10.0f * r + (float)j)
                    restoredExact = false;
            for (size_t j = 0; j < RT.convPerLayer; ++j)
                if (b.convState[(size_t)r * RT.convPerLayer + j] != 100.0f * r + (float)j)
                    restoredExact = false;
        }
        for (size_t j = 0; j < RT.gdnPerLayer; ++j)
            if (b.gdnState[(size_t)3 * RT.gdnPerLayer + j] != 99.0f) attentionUntouched = false;
        for (size_t j = 0; j < RT.convPerLayer; ++j)
            if (b.convState[(size_t)3 * RT.convPerLayer + j] != 98.0f) attentionUntouched = false;
        for (uint32_t h = 0; h < L.heads; ++h) {
            for (uint32_t t = 0; t < tokenCount; ++t)
                for (size_t j = 0; j < L.tokenBytes; ++j) {
                    const size_t idx = (size_t)h * maxSeq * L.tokenBytes + (size_t)t * L.tokenBytes + j;
                    const size_t src = ((size_t)h * tokenCount + t) * L.tokenBytes + j;
                    if (b.kCache[idx] != snap.kPrefix[src] || b.vCache[idx] != snap.vPrefix[src])
                        restoredExact = false;
                }
            for (uint32_t t = tokenCount; t < maxSeq; ++t)
                if (b.kCache[(size_t)h * maxSeq * L.tokenBytes + (size_t)t * L.tokenBytes] != 0xEE)
                    tailUntouched = false;
        }
        CHECK(restoredExact, "CPU restore writes packed recurrent slices + exact KV prefix");
        CHECK(attentionUntouched, "CPU restore never touches attention-layer state slices");
        CHECK(tailUntouched, "CPU restore skips the tail (attention reads only t<seqLen)");
        CHECK(cpu.trace.empty(), "CPU restore stays on the CPU path");

        // Layout mismatch must be rejected, never replayed on wrong positions.
        const uint32_t savedRecurrent = snap.recurrentLayers;
        snap.recurrentLayers = 2;
        CHECK(!RestoreBoundaryState(cpu, cfg, &b, snap),
              "recurrent-count mismatch is rejected on restore");
        snap.recurrentLayers = savedRecurrent;
        const uint32_t savedStride = snap.gdnFloatsPerLayer;
        snap.gdnFloatsPerLayer = 63;
        CHECK(!RestoreBoundaryState(cpu, cfg, &b, snap),
              "recurrent stride mismatch is rejected on restore");
        snap.gdnFloatsPerLayer = savedStride;
        const uint32_t savedHeads = snap.kvHeads;
        snap.kvHeads = 3;
        CHECK(!RestoreBoundaryState(cpu, cfg, &b, snap),
              "KV layout mismatch is rejected on restore");
        snap.kvHeads = savedHeads;
    }

    // ---- 5. Failed capture/restore must not publish stale state -------------
    {
        RecordingBackend gpu(true);
        gpu.failSnapshot = true;
        xllm::GraphStateSnapshot snap;
        CHECK(!CaptureBoundaryState(gpu, cfg, nullptr, 5, snap), "failed capture reports failure");
        CHECK(!snap.valid && snap.tokenCount == 0 && snap.kPrefix.empty(),
              "failed capture clears the snapshot (incl. tokenCount)");

        RecordingBackend gpu2(true);
        xllm::GraphStateSnapshot good;
        good.gdnState = {1}; good.convState = {2};
        good.kPrefix = {3}; good.vPrefix = {4};
        good.tokenCount = 5; good.kvHeads = 2; good.kvTokenBytes = 4;
        good.attnLayers = 2; good.kvFullBytes = 256; good.valid = true;
        gpu2.failRestore = true;
        CHECK(!RestoreBoundaryState(gpu2, cfg, nullptr, good),
              "failed restore reports failure (caller cold-starts)");
    }

    // ---- 6. Slot A exact byte budget ---------------------------------------
    {
        const xllm::ModelConfig sa = SlotAConfig();
        const xllm::RecurrentStateLayout cpuR(sa, 0);              // k-1 taps
        const xllm::RecurrentStateLayout gpuR(sa, sa.conv_kernel); // k slots
        xbox::llm::engine::detail::KvLayout kv(sa, 8192);
        const uint64_t kv64 = kv.compactBytes(64);
        const uint64_t cpuTotal = cpuR.bytes() + 2u * kv64;
        const uint64_t gpuTotal = gpuR.bytes() + 2u * kv64;
        printf("Slot A: recurrent=%u of %u layers; gdn=%llu B (48 MiB); "
               "conv_cpu=%llu B; conv_gpu=%llu B; kv64=2x%llu B; "
               "snapshot_cpu=%llu B; snapshot_gpu=%llu B\n",
               cpuR.recurrent, cpuR.layers,
               (unsigned long long)cpuR.gdnFloats * 4u,
               (unsigned long long)cpuR.convFloats * 4u,
               (unsigned long long)gpuR.convFloats * 4u,
               (unsigned long long)kv64,
               (unsigned long long)cpuTotal, (unsigned long long)gpuTotal);
        CHECK(cpuR.recurrent == 24 && kv.layers == 8 && kv.heads == 4 && kv.tokenBytes == 272,
              "Slot A geometry: 24 recurrent / 8 attention layers, 272 B/token KV");
        CHECK(cpuR.gdnFloats * 4u == 48ull * 1024u * 1024u,
              "Slot A packed GDN state is exactly 48 MiB (was 64 MiB)");
        CHECK(cpuTotal <= 55ull * 1024u * 1024u && gpuTotal <= 55ull * 1024u * 1024u,
              "Slot A packed snapshot fits the <=55 MiB target");
    }

    printf("Prefix-state tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
