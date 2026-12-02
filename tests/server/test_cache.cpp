// DeltaNet prefix cache tests.
#include "../../src/cache/prefix_cache.hpp"

#include <memory>
#include <string>
#include <vector>

#include "test_util.hpp"

using namespace xbox::llm::cache;

int main() {
    PrefixCache cache;
    const std::string system = "You are a Mineflayer bot.";
    const std::string tools = "[{\"type\":\"function\",\"function\":{\"name\":\"mine\"}}]";
    std::vector<int32_t> prefix{10, 20, 30, 40, 50};

    cache.setStaticPrefix(system, tools, prefix, "model-A");
    CHECK(cache.size() == 1);
    CHECK(cache.has(PrefixCache::fingerprint(system, tools)));
    CHECK(PrefixCache::fingerprint(system, tools) == PrefixCache::fingerprint(system, tools));
    CHECK(PrefixCache::fingerprint(system, tools) != PrefixCache::fingerprint(system, "[]"));

    {
        std::vector<int32_t> full = prefix;
        full.insert(full.end(), {7, 8, 9}); // world-state delta
        auto m = cache.match(full, system, tools);
        CHECK(m.hit);
        CHECK(m.prefixTokens == prefix.size());
        CHECK(m.deltaTokenIds == std::vector<int32_t>({7, 8, 9}));
        CHECK(!m.kvAvailable);
        CHECK(cache.stats().hits == 1 && cache.stats().misses == 0);
        CHECK(cache.stats().tokensSaved == prefix.size());
        CHECK(cache.stats().hitRate() == 1.0);
    }
    {
        // Different first token => miss even with same signature.
        std::vector<int32_t> full{99, 20, 30};
        auto m = cache.match(full, system, tools);
        CHECK(!m.hit);
        CHECK(cache.stats().misses == 1);
    }
    {
        // Different system prompt => different key => miss.
        auto m = cache.match(prefix, "different system", tools);
        CHECK(!m.hit);
    }

    // KV snapshot attachment.
    {
        auto dummy = std::make_shared<int>(42);
        KvSnapshot kv;
        kv.handle = dummy;
        kv.tokenCount = prefix.size();
        kv.arenaBytes = 4096;
        kv.modelId = "model-A";
        CHECK(cache.attachKv(PrefixCache::fingerprint(system, tools), kv));
        CHECK(!cache.attachKv("missing", kv));
        auto m = cache.matchByKey(PrefixCache::fingerprint(system, tools), prefix);
        CHECK(m.hit && m.kvAvailable && m.kv != nullptr);
        CHECK(dummy.use_count() >= 2); // caller + cache entry
    }

    // Capacity eviction and per-model wipe.
    cache.setCapacity(2);
    cache.setStaticPrefix("s2", "t2", {1, 2}, "model-A");
    cache.setStaticPrefix("s3", "t3", {3, 4}, "model-B");
    CHECK(cache.size() == 2);
    CHECK(cache.stats().evictions >= 1);

    cache.clearModel("model-A");
    CHECK(!cache.has(PrefixCache::fingerprint("s2", "t2")));
    CHECK(cache.has(PrefixCache::fingerprint("s3", "t3")));

    // Full arena wipe clears everything.
    cache.clear();
    CHECK(cache.size() == 0);
    CHECK(!cache.match(prefix, system, tools).hit);

    // Disabled cache always misses.
    cache.setEnabled(false);
    cache.setStaticPrefix(system, tools, prefix);
    CHECK(!cache.match(prefix, system, tools).hit);
    cache.setEnabled(true);
    cache.setStaticPrefix(system, tools, prefix); // disabled set() was correctly ignored
    CHECK(cache.match(prefix, system, tools).hit);

    cache.resetStats();
    CHECK(cache.stats().lookups == 0 && cache.stats().hitRate() == 0.0);

    return testutil::report("test_cache");
}
