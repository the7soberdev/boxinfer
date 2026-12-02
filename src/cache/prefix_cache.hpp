// DeltaNet prefix cache: snapshots the static system prompt + tool schema so
// repeated Mineflayer turns only prefill the world-state delta.
//
// The engine owns the actual KV tensors; this module owns the bookkeeping and
// an opaque, shared_ptr-managed snapshot handle. Nothing here touches bpy/D3D
// or the model arena directly, so it is testable with g++ off-box.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace xbox::llm::cache {

struct KvSnapshot {
    // Engine-owned state; the deleter supplied by the parent releases the
    // corresponding KV arena region when the last reference goes away.
    std::shared_ptr<void> handle;
    uint64_t tokenCount = 0;
    uint64_t arenaBytes = 0;
    std::string modelId;

    bool valid() const { return handle != nullptr; }
    void reset() { handle.reset(); tokenCount = arenaBytes = 0; modelId.clear(); }
};

struct CacheStats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t prefixTokensServed = 0;
    uint64_t tokensSaved = 0;

    double hitRate() const { return lookups ? static_cast<double>(hits) / static_cast<double>(lookups) : 0.0; }
};

struct PrefixEntry {
    std::string key;                 // fingerprint of system prompt + tool schema
    std::vector<int32_t> tokenIds;   // static prefix tokens (immutable for this key)
    KvSnapshot kv;                   // optional captured KV for these tokens
    std::string modelId;
    uint64_t createdSeq = 0;
};

struct PrefixMatch {
    bool hit = false;                // true when a cached prefix matched
    std::string key;
    size_t prefixTokens = 0;         // number of leading tokens served from cache
    std::vector<int32_t> deltaTokenIds; // remaining tokens the caller must prefill
    bool kvAvailable = false;
    const KvSnapshot* kv = nullptr;  // valid only while the cache is unchanged
};

class PrefixCache {
public:
    static std::string fingerprint(const std::string& systemPrompt, const std::string& toolSchemaJson);

    void setEnabled(bool enabled);
    bool enabled() const;
    void setCapacity(size_t capacity);
    size_t capacity() const;

    // Register (or replace) the static prefix for a system prompt + tool schema.
    // `prefixTokenIds` must be the tokenization of the static prefix only.
    void setStaticPrefix(const std::string& systemPrompt, const std::string& toolSchemaJson,
                         std::vector<int32_t> prefixTokenIds, const std::string& modelId = "",
                         KvSnapshot kv = {});

    // Attach a KV snapshot after the engine has warmed the prefix.
    bool attachKv(const std::string& key, KvSnapshot kv);

    bool has(const std::string& key) const;
    const PrefixEntry* get(const std::string& key) const;

    // Match the full prompt against the cached static prefix for the same
    // system/tool signature. Returns the delta that still needs prefilling.
    PrefixMatch match(const std::vector<int32_t>& fullPromptTokenIds,
                      const std::string& systemPrompt, const std::string& toolSchemaJson) const;
    PrefixMatch matchByKey(const std::string& key,
                           const std::vector<int32_t>& fullPromptTokenIds) const;

    // Must be called on a full arena wipe (POST /v1/models/unload).
    void clear();
    void clearModel(const std::string& modelId);

    size_t size() const;
    CacheStats stats() const;
    void resetStats();

private:
    mutable std::mutex mutex_;
    bool enabled_ = true;
    size_t capacity_ = 8;
    uint64_t sequence_ = 0;
    std::vector<PrefixEntry> entries_;
    mutable CacheStats stats_; // hit counters are updated from const match()
};

} // namespace xbox::llm::cache
