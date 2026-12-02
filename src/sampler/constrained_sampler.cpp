#include "constrained_sampler.hpp"

#include <cmath>
#include <limits>

namespace xbox::llm::sampler {

void ConstrainedJsonSampler::reset() {
    grammar_.reset();
}

void ConstrainedJsonSampler::resetObject() {
    grammar_.resetObject();
}

void ConstrainedJsonSampler::setTokenBytes(TokenBytes fn) {
    tokenBytes_ = std::move(fn);
    tokenCache_.clear();
}

void ConstrainedJsonSampler::setTokenTable(std::vector<std::string> table) {
    tokenCache_ = std::move(table);
    tokenBytes_ = [this](int32_t id) -> std::string {
        // Out-of-range ids must be rejected, not treated as an empty (valid)
        // prefix. A raw control byte is never a valid JSON prefix.
        if (id < 0 || static_cast<size_t>(id) >= tokenCache_.size()) return std::string("\x01", 1);
        return tokenCache_[static_cast<size_t>(id)];
    };
}

void ConstrainedJsonSampler::constrainLogits(std::vector<float>& logits, float negInf) const {
    if (!tokenBytes_) return;
    std::vector<std::string> bytes;
    bytes.reserve(logits.size());
    for (size_t i = 0; i < logits.size(); ++i)
        bytes.push_back(tokenBytes_(static_cast<int32_t>(i)));
    grammar_.constrainLogits(bytes, logits, negInf);
}

int32_t ConstrainedJsonSampler::argmax(const std::vector<float>& logits) const {
    int32_t best = -1;
    float bestVal = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) continue;
        if (best < 0 || logits[i] > bestVal) { bestVal = logits[i]; best = static_cast<int32_t>(i); }
    }
    return best;
}

int32_t ConstrainedJsonSampler::sample(const std::vector<float>& logits, float temperature,
                                       uint64_t seed) const {
    if (logits.empty()) return -1;
    if (temperature <= 0.0f) return argmax(logits);

    double maxLogit = -std::numeric_limits<double>::infinity();
    for (float l : logits) if (std::isfinite(l) && l > maxLogit) maxLogit = l;
    if (!std::isfinite(maxLogit)) return -1;

    double sum = 0.0;
    for (float l : logits) if (std::isfinite(l)) sum += std::exp(static_cast<double>(l) / temperature - maxLogit / temperature);
    if (sum <= 0.0 || !std::isfinite(sum)) return argmax(logits);

    uint64_t x = seed ? seed : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    double r = static_cast<double>((x * 2685821657736338717ULL) >> 11) /
               static_cast<double>(1ULL << 53);
    double target = r * sum;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) continue;
        double w = std::exp(static_cast<double>(logits[i]) / temperature - maxLogit / temperature);
        target -= w;
        if (target <= 0.0) return static_cast<int32_t>(i);
    }
    return -1;
}

bool ConstrainedJsonSampler::commit(int32_t tokenId) {
    if (!tokenBytes_) return false;
    JsonGrammarState probe = grammar_;
    if (!probe.consume(tokenBytes_(tokenId))) return false;
    grammar_ = probe;
    return true;
}

} // namespace xbox::llm::sampler
