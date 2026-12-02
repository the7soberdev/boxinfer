#include "prefix_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <sstream>

namespace xbox::llm::cache {
namespace {

void hashBytes(uint64_t& h, const std::string& s) {
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
}

} // namespace

std::string PrefixCache::fingerprint(const std::string& systemPrompt, const std::string& toolSchemaJson) {
    uint64_t h = 1469598103934665603ULL; // FNV-1a offset basis
    std::ostringstream len;
    len << systemPrompt.size() << ':' << toolSchemaJson.size() << '|';
    hashBytes(h, len.str());
    hashBytes(h, systemPrompt);
    hashBytes(h, "|");
    hashBytes(h, toolSchemaJson);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

void PrefixCache::setEnabled(bool enabled) {
    std::lock_guard<std::mutex> l(mutex_);
    enabled_ = enabled;
}

bool PrefixCache::enabled() const {
    std::lock_guard<std::mutex> l(mutex_);
    return enabled_;
}

void PrefixCache::setCapacity(size_t capacity) {
    std::lock_guard<std::mutex> l(mutex_);
    capacity_ = std::max<size_t>(capacity, 1);
    while (entries_.size() > capacity_) {
        entries_.erase(entries_.begin());
        ++stats_.evictions;
    }
}

size_t PrefixCache::capacity() const {
    std::lock_guard<std::mutex> l(mutex_);
    return capacity_;
}

void PrefixCache::setStaticPrefix(const std::string& systemPrompt, const std::string& toolSchemaJson,
                                  std::vector<int32_t> prefixTokenIds, const std::string& modelId,
                                  KvSnapshot kv) {
    std::string key = fingerprint(systemPrompt, toolSchemaJson);
    std::lock_guard<std::mutex> l(mutex_);
    if (!enabled_) return;
    auto it = std::find_if(entries_.begin(), entries_.end(),
                           [&](const PrefixEntry& e) { return e.key == key; });
    PrefixEntry entry;
    entry.key = key;
    entry.tokenIds = std::move(prefixTokenIds);
    entry.kv = std::move(kv);
    entry.modelId = modelId;
    entry.createdSeq = ++sequence_;
    if (it != entries_.end()) *it = std::move(entry);
    else {
        entries_.push_back(std::move(entry));
        while (entries_.size() > capacity_) {
            entries_.erase(entries_.begin());
            ++stats_.evictions;
        }
    }
}

bool PrefixCache::attachKv(const std::string& key, KvSnapshot kv) {
    std::lock_guard<std::mutex> l(mutex_);
    for (PrefixEntry& e : entries_) {
        if (e.key == key) { e.kv = std::move(kv); return true; }
    }
    return false;
}

bool PrefixCache::has(const std::string& key) const {
    std::lock_guard<std::mutex> l(mutex_);
    return std::any_of(entries_.begin(), entries_.end(),
                       [&](const PrefixEntry& e) { return e.key == key; });
}

const PrefixEntry* PrefixCache::get(const std::string& key) const {
    std::lock_guard<std::mutex> l(mutex_);
    for (const PrefixEntry& e : entries_) if (e.key == key) return &e;
    return nullptr;
}

PrefixMatch PrefixCache::matchByKey(const std::string& key,
                                    const std::vector<int32_t>& fullPromptTokenIds) const {
    std::lock_guard<std::mutex> l(mutex_);
    ++stats_.lookups;
    PrefixMatch m;
    m.key = key;
    if (!enabled_) { ++stats_.misses; return m; }

    auto it = std::find_if(entries_.begin(), entries_.end(),
                           [&](const PrefixEntry& e) { return e.key == key; });
    if (it == entries_.end()) { ++stats_.misses; return m; }

    const PrefixEntry& e = *it;
    size_t n = std::min(e.tokenIds.size(), fullPromptTokenIds.size());
    size_t matched = 0;
    while (matched < n && e.tokenIds[matched] == fullPromptTokenIds[matched]) ++matched;

    if (matched == 0) { ++stats_.misses; return m; }

    m.hit = true;
    m.prefixTokens = matched;
    m.kvAvailable = e.kv.valid();
    m.kv = m.kvAvailable ? &e.kv : nullptr;
    m.deltaTokenIds.assign(fullPromptTokenIds.begin() + matched, fullPromptTokenIds.end());
    ++stats_.hits;
    stats_.prefixTokensServed += matched;
    stats_.tokensSaved += matched;
    return m;
}

PrefixMatch PrefixCache::match(const std::vector<int32_t>& fullPromptTokenIds,
                               const std::string& systemPrompt, const std::string& toolSchemaJson) const {
    return matchByKey(fingerprint(systemPrompt, toolSchemaJson), fullPromptTokenIds);
}

void PrefixCache::clear() {
    std::lock_guard<std::mutex> l(mutex_);
    for (PrefixEntry& e : entries_) e.kv.reset();
    entries_.clear();
}

void PrefixCache::clearModel(const std::string& modelId) {
    std::lock_guard<std::mutex> l(mutex_);
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
        [&](PrefixEntry& e) {
            if (e.modelId != modelId) return false;
            e.kv.reset();
            return true;
        }), entries_.end());
}

size_t PrefixCache::size() const {
    std::lock_guard<std::mutex> l(mutex_);
    return entries_.size();
}

CacheStats PrefixCache::stats() const {
    std::lock_guard<std::mutex> l(mutex_);
    return stats_;
}

void PrefixCache::resetStats() {
    std::lock_guard<std::mutex> l(mutex_);
    stats_ = CacheStats{};
}

} // namespace xbox::llm::cache
