// Constrained sampling helper: turns the JSON prefix grammar into a logit mask
// suitable for the forward pass, then commits the chosen token back into the
// grammar state so tool-call arguments are always well-formed JSON.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "json_grammar.hpp"

namespace xbox::llm::sampler {

class ConstrainedJsonSampler {
public:
    // token id -> token bytes as decoded by the tokenizer (must include any
    // leading space / special markers the tokenizer would emit).
    using TokenBytes = std::function<std::string(int32_t)>;

    void reset();                         // expect any JSON value
    void resetObject();                   // expect a JSON object (tool arguments)
    void setTokenBytes(TokenBytes fn);
    // Convenience for a dense vocabulary table indexed by token id.
    void setTokenTable(std::vector<std::string> table);

    JsonGrammarState& grammar() { return grammar_; }
    const JsonGrammarState& grammar() const { return grammar_; }

    // Mask logits in place using the token byte table.
    void constrainLogits(std::vector<float>& logits, float negInf = -1.0e30f) const;

    // Deterministic argmax over allowed tokens; returns -1 if none allowed.
    int32_t argmax(const std::vector<float>& logits) const;

    // Temperature sample over allowed tokens; returns -1 if none allowed.
    // `seed` lets callers make tests reproducible.
    int32_t sample(const std::vector<float>& logits, float temperature, uint64_t seed) const;

    // Advance grammar state with the chosen token. Returns false if the token
    // would make the JSON invalid (the caller should then resample).
    bool commit(int32_t tokenId);

    bool finished() const { return grammar_.complete(); }

private:
    JsonGrammarState grammar_;
    TokenBytes tokenBytes_;
    std::vector<std::string> tokenCache_; // optional cache filled by setTokenTable
};

} // namespace xbox::llm::sampler
