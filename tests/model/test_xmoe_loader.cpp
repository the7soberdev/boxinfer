// Unit tests for XmoeFile, ModelConfig (qwen35moe), StaticArena::BuildXmoePlan,
// ExpertIoPool, and two-class ExpertCache.
#include "../../src/model/xmoe.h"
#include "../../src/model/model_config.h"
#include "../../src/model/gguf_arena.h"
#include "../../src/model/expert_io_pool.h"
#include "../../src/model/expert_cache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } else { ++g_fail; \
    fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

static bool FileExists(const char* p) {
    struct stat st{};
    return ::stat(p, &st) == 0 && st.st_size > 0;
}

int main() {
    using namespace xllm;
    using namespace xllm::slotb;

    const char* kRealXmoe = std::getenv("XMOE_TEST_PATH");
    if (kRealXmoe && *kRealXmoe && FileExists(kRealXmoe)) {
        XmoeFile xmoe;
        std::string err;
        CHECK(xmoe.Open(kRealXmoe, &err), ("Open real .xmoe: " + err).c_str());
        CHECK(xmoe.header().layers == 40 && xmoe.header().experts == 256, "40 layers x 256 experts");
        CHECK(xmoe.header().tableEntries == 10240, "10240 table entries");
        CHECK(xmoe.header().fileSize == 17345155072ull, "exact .xmoe byte size");

        GgufFile gg;
        CHECK(xmoe.LoadMetadata(gg, &err), ("LoadMetadata: " + err).c_str());
        ModelConfig cfg;
        CHECK(ModelConfig::FromGguf(gg, cfg, err), ("ModelConfig::FromGguf: " + err).c_str());
        CHECK(cfg.isMoe && cfg.arch == "qwen35moe", "arch == qwen35moe");
        CHECK(cfg.n_layer == 40 && cfg.n_embd == 2048 && cfg.vocab == 248320, "geometry");
        CHECK(cfg.n_expert == 256 && cfg.n_expert_used == 8 && cfg.n_ff_exp == 512 && cfg.n_ff_shexp == 512, "MoE dims");
        CHECK(cfg.isRecurrent(0) && cfg.isRecurrent(1) && cfg.isRecurrent(2) && !cfg.isRecurrent(3), "GDN/Attn pattern");
        CHECK(cfg.attnInnerDim() == 4096, "attnInnerDim == 4096 != n_embd(2048)");

        auto l0 = xmoe.LayerExpertTypes(0);
        auto l3 = xmoe.LayerExpertTypes(3);
        CHECK(l0.gate == GgufType::Q3_K && l0.up == GgufType::Q4_K && l0.down == GgufType::Q5_K,
              "layer 0 per-projection quants Q3_K/Q4_K/Q5_K");
        CHECK(l3.gate == GgufType::Q3_K && l3.up == GgufType::Q5_K && l3.down == GgufType::Q4_K,
              "layer 3 per-projection quants Q3_K/Q5_K/Q4_K");

        ArenaPlan plan;
        CHECK(StaticArena::BuildXmoePlan(xmoe, cfg, plan, err), ("BuildXmoePlan: " + err).c_str());
        CHECK(plan.lmHeadType == GgufType::Q8_0, "Occamy output.weight is Q8_0");
        // token_embd + output = 1,080,688,640 B (+64K aligned)
        CHECK(plan.cpuBytes >= 1080688640ull && plan.cpuBytes <= 1082000000ull,
              "CPU arena holds both token_embd + output.weight");
        // GPU skeleton (~1.46 GB decimal)
        CHECK(plan.gpuBytes >= 1450000000ull && plan.gpuBytes <= 1500000000ull,
              "GPU skeleton < 1.50 GB");

        // Exercise ExpertIoPool + 2-class ExpertCache against the real .xmoe file.
        ExpertIoPool pool;
        CHECK(pool.Start(xmoe, 4, &err), ("ExpertIoPool Start: " + err).c_str());
        ExpertCache cache;
        std::vector<uint32_t> smallLayers, largeLayers;
        for (uint32_t L = 0; L < cfg.n_layer; ++L) {
            if (xmoe.tripleBytes(L, 0) <= 1507328u) smallLayers.push_back(L);
            else largeLayers.push_back(L);
        }
        CHECK(!smallLayers.empty() && !largeLayers.empty(), "both small and large layer classes exist");
        CHECK(cache.InitializeHostTwoClass(1507328u, 4u, 2162688u, 4u, 20u << 20, &err),
              ("InitializeHostTwoClass: " + err).c_str());

        uint32_t sL = smallLayers[0], lL = largeLayers[0];
        uint32_t layers[8] = {sL, sL, sL, sL, lL, lL, lL, lL};
        uint32_t exps[8]   = {0, 1, 2, 3, 0, 1, 2, 3};
        ExpertCache::SlotInfo infos[8];
        CHECK(cache.LoadBatch(layers, exps, 8, cfg.n_expert, xmoe, pool, infos, &err),
              ("LoadBatch misses: " + err).c_str());
        CHECK(infos[0].poolIndex == 0 && infos[4].poolIndex != 0, "routed to small vs large pool");
        auto st = cache.stats();
        CHECK(st.misses == 8 && st.hits == 0, "8 cold misses recorded");
        // Hit all 8 again
        CHECK(cache.LoadBatch(layers, exps, 8, cfg.n_expert, xmoe, pool, infos, &err),
              "LoadBatch hits");
        st = cache.stats();
        CHECK(st.hits == 8 && st.misses == 8, "8 warm hits recorded (100% hit)");

        // Evict all 3 unpinned Small slots cleanly while keeping the pinned slot resident.
        CHECK(cache.Pin(sL, 0, cfg.n_expert), "pin small expert");
        uint32_t evL[3] = {sL, sL, sL};
        uint32_t evE[3] = {10, 11, 12};
        ExpertCache::SlotInfo evInfos[3];
        CHECK(cache.LoadBatch(evL, evE, 3, cfg.n_expert, xmoe, pool, evInfos, &err),
              "LoadBatch evicting small slots");
        CHECK(cache.CpuAddress(sL, 0, cfg.n_expert) != nullptr, "pinned expert stayed resident");
        CHECK(cache.stats().evictions >= 3, "evictions counted");

        pool.Wipe();
        cache.Wipe();
        CHECK(cache.residentBytes() == 0 && !cache.initialized(), "cache Wipe resets residentBytes to 0");
        xmoe.Close();
    } else {
        // Portable fallback test when NTFS volume isn't mounted (e.g. CI).
        ExpertCache cache;
        std::string err;
        CHECK(cache.InitializeHostTwoClass(1507328u, 4u, 2162688u, 2u, 16u << 20, &err),
              "host two-class init");
        CHECK(cache.residentBytes() == 4ull * 1507328ull + 2ull * 2162688ull, "two-class stride math");
        cache.Wipe();
        CHECK(cache.residentBytes() == 0, "wipe clears host cache");
    }

    printf("xmoe_loader tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
