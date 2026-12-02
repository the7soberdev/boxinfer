// Temporary step-0 parity debug hook (Phase 1). Header-only; no build-system
// change. Subagent 5 wires this into ServerHooks / Server::handle in main.cpp.
//
// Exact endpoint names the external verifier probes (tools/verify_slot_a.py):
//   POST /v1/tests/logits   {"prompt": "...", "step": 0}
//   POST /v1/tests/step0    {"prompt": "...", "step": 0}
//   POST /v1/tests/forward  {"prompt": "...", "step": 0}
//   GET  /v1/tests/logits?step=0   (uses the most recent captured prompt)
// Response body shape (verifier accepts either level):
//   {"step0":{"token_ids":[...],"logits":[...],"top5":[{"id":N,"logit":X},...]}}
//
// IMPORTANT: token_ids must come from BpeTokenizer::Encode(prompt) DIRECTLY —
// do NOT call EncodeChat: the verifier supplies already-formatted chat markup
// and expects no extra system/user wrapper and no BOS (this GGUF has none).
#pragma once
#include "qwen35_forward.h"
#include "../tokenizer/bpe_tokenizer.h"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace xllm { namespace trace_http {

struct Step0Result {
    std::vector<int32_t> token_ids;
    std::vector<float>   logits;
    std::vector<std::pair<int32_t, float>> top5;
};

inline std::string LastPromptJson(const std::string& prompt) {
    std::string s = "{\"prompt\":\"";
    for (unsigned char c : prompt) {
        if (c == '"' || c == '\\') { s += '\\'; s += (char)c; }
        else if (c == '\n') s += "\\n";
        else if (c == '\r') s += "\\r";
        else if (c == '\t') s += "\\t";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); s += b; }
        else s += (char)c;
    }
    s += '"';
    return s;
}

// Runs the same DecodeStep stream the engine uses for prefill. Caller must
// hold the engine mutex while a generation could otherwise be running.
inline bool RunStep0(Qwen35Forward& fwd, IComputeBackend& backend, ILmHead* head,
                     IWeightProvider* weights, ForwardTrace& trace, float* logits,
                     const BpeTokenizer& tok, const std::string& prompt,
                     Step0Result& out, std::string& err) {
    out.token_ids = tok.Encode(prompt, TokenizeOptions()); // no BOS, no re-wrap
    if (out.token_ids.empty()) { err = "tokenization produced no tokens"; return false; }
    trace.enabled = true;
    trace.capturePos = (uint32_t)out.token_ids.size() - 1; // logits for token #1
    trace.logits.clear();
    for (size_t i = 0; i < out.token_ids.size(); ++i) {
        DecodeResult r = fwd.DecodeStep((uint32_t)out.token_ids[i], (uint32_t)i,
                                        (uint32_t)i + 1, backend, head, logits, weights);
        if (!r.ok) { err = r.error; trace.enabled = false; return false; }
    }
    trace.enabled = false;
    // logits[] holds the result of the last prefill step = step-0 logits.
    // trace.logits is the same vector captured inside DecodeStep; keep both.
    out.logits.assign(logits, logits + fwd.config().vocab);
    const uint32_t vocab = (uint32_t)out.logits.size();
    std::vector<uint32_t> order(vocab);
    std::iota(order.begin(), order.end(), 0u);
    std::nth_element(order.begin(), order.begin() + std::min<uint32_t>(5, vocab),
                     order.end(), [&](uint32_t a, uint32_t b) { return out.logits[a] > out.logits[b]; });
    out.top5.clear();
    for (uint32_t i = 0; i < std::min<uint32_t>(5, vocab); ++i) {
        uint32_t id = order[i];
        out.top5.push_back({ (int32_t)id, out.logits[id] });
    }
    return true;
}

inline std::string ToJson(const Step0Result& r, const std::string* prompt = nullptr) {
    std::string s;
    s.reserve(r.logits.size() * 12 + 256);
    s += "{";
    if (prompt) { s += LastPromptJson(*prompt) + ","; }
    s += "\"step0\":{\"token_ids\":[";
    for (size_t i = 0; i < r.token_ids.size(); ++i) {
        if (i) s += ',';
        s += std::to_string(r.token_ids[i]);
    }
    s += "],\"logits\":[";
    char buf[64];
    for (size_t i = 0; i < r.logits.size(); ++i) {
        if (i) s += ',';
        snprintf(buf, sizeof buf, "%.6g", (double)r.logits[i]);
        s += buf;
    }
    s += "],\"top5\":[";
    for (size_t i = 0; i < r.top5.size(); ++i) {
        if (i) s += ',';
        snprintf(buf, sizeof buf, "{\"id\":%d,\"logit\":%.6g}",
                 r.top5[i].first, (double)r.top5[i].second);
        s += buf;
    }
    s += "]}}";
    return s;
}

} } // namespace xllm::trace_http
