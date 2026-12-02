// Platform-independent bridge between a chat request and a text-generation
// backend. Owns prompt construction, prefix-cache bookkeeping, constrained
// tool-argument validation and OpenAI JSON / SSE serialization.
//
// main.cpp supplies EngineBridge::Generate as the backend; local g++ tests
// supply a fake generator, so the whole integration is testable off-box.
// HEADER-ONLY on purpose: no Engine.vcxproj change is needed to link it.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "../cache/prefix_cache.hpp"
#include "../sampler/constrained_sampler.hpp"
#include "json.hpp"
#include "openai.hpp"
#include "server.hpp"

namespace xbox::llm::server {

struct GenerationBackend {
    // (prompt, maxTokens, out, err) -> success
    std::function<bool(const std::string&, int, std::string*, std::string*)> generate;
    // Optional extended path returning generated token IDs and honoring specMode / seed.
    std::function<bool(const std::string&, int, const std::string&, uint64_t,
                       std::string*, std::vector<int32_t>*, std::string*)> generateWithOptions;

    // Real token counts reported by the engine. They are optional so the local
    // fake backends used by the g++ tests keep working. When wired to the real
    // EngineBridge these replace text-based estimates entirely: in particular
    // completion_tokens comes from the number of tokens the engine actually
    // generated, NEVER from TokenizeLite(out) (a degenerate "********" reply
    // would otherwise be reported as zero tokens, masking the degeneracy).
    std::function<int()> promptTokens;
    std::function<int()> generatedTokens;
    std::function<std::string()> modelId;
};

namespace detail {

inline bool TryFromObject(const std::string& text, const std::vector<openai::Tool>& tools,
                          std::string& name, std::string& args) {
    xbox::llm::json::Value v;
    std::string err;
    if (!xbox::llm::json::tryParse(text, v, err) || !v.isObject()) return false;
    const xbox::llm::json::Value* n = v.find("name");
    if (!n || !n->isString()) return false;
    name = n->string;
    bool known = tools.empty();
    for (const auto& t : tools) if (t.name == name) known = true;
    if (!known) return false;
    const xbox::llm::json::Value* a = v.find("arguments");
    if (a && a->isString()) args = a->string;
    else if (a) args = xbox::llm::json::dump(*a);
    else args = "{}";
    return true;
}

// Pull the first balanced {...} object out of a model reply.
inline std::string FirstJsonObject(const std::string& text) {
    size_t start = text.find('{');
    while (start != std::string::npos) {
        int depth = 0;
        bool inString = false, escaped = false;
        for (size_t i = start; i < text.size(); ++i) {
            char c = text[i];
            if (inString) {
                if (escaped) escaped = false;
                else if (c == '\\') escaped = true;
                else if (c == '"') inString = false;
                continue;
            }
            if (c == '"') inString = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                if (--depth == 0) return text.substr(start, i - start + 1);
            }
        }
        start = text.find('{', start + 1);
    }
    return std::string();
}

// Honest fallback for a model that emits the tool's argument object directly
// (no {"name":..., "arguments":...} wrapper). We never invent content: the
// name is inferred only from an unambiguous match against the supplied tool
// schemas, and `args` is the exact object text the model produced.
//
// Precondition: the object has no `name` field. Matching rule: a tool is a
// candidate when every key in its `parameters` schema's `required` array is
// present in the object. A single supplied tool is always accepted (there is
// nothing to disambiguate). Otherwise a unique candidate is required; on a
// tie or no match we leave name/args untouched and report false.
inline bool TryInferToolFromArgs(const std::string& objText, const std::vector<openai::Tool>& tools,
                                 std::string& name, std::string& args) {
    if (tools.empty() || objText.empty()) return false;
    xbox::llm::json::Value v;
    std::string err;
    if (!xbox::llm::json::tryParse(objText, v, err) || !v.isObject()) return false;
    if (v.find("name")) return false; // fallback applies only when no name is present

    auto hasKey = [&v](const std::string& key) { return v.object.find(key) != v.object.end(); };

    if (tools.size() == 1) {
        name = tools[0].name;
        args = objText; // exact bytes, not re-serialized
        return true;
    }

    // Only tools whose REQUIRED keys are all present are candidates. Among
    // candidates, prefer the most specific (largest required-key count); an
    // exact tie stays ambiguous and is not auto-resolved.
    size_t bestScore = 0;
    std::string best;
    bool tied = false;
    for (const auto& t : tools) {
        size_t required = 0, satisfied = 0;
        xbox::llm::json::Value schema;
        std::string serr;
        if (!t.parameters.empty() && xbox::llm::json::tryParse(t.parameters, schema, serr) &&
            schema.isObject()) {
            const xbox::llm::json::Value* req = schema.find("required");
            if (req && req->isArray()) {
                for (const auto& r : req->array) {
                    if (!r.isString()) continue;
                    ++required;
                    if (hasKey(r.string)) ++satisfied;
                }
            }
        }
        if (satisfied != required || required == 0) continue; // no fabrication
        if (best.empty() || required > bestScore) {
            best = t.name; bestScore = required; tied = false;
        } else if (required == bestScore && t.name != best) {
            tied = true;
        }
    }
    if (best.empty() || tied) return false;
    name = best;
    args = objText; // exact bytes, not re-serialized
    return true;
}

inline bool ExtractToolCall(const std::string& output, const std::vector<openai::Tool>& tools,
                            std::string& name, std::string& args) {
    if (TryFromObject(output, tools, name, args)) return true;
    std::string obj = FirstJsonObject(output);
    if (obj.empty()) return false;
    if (TryFromObject(obj, tools, name, args)) return true;
    return TryInferToolFromArgs(obj, tools, name, args);
}

inline bool ValidJsonObject(sampler::ConstrainedJsonSampler& constrained, const std::string& args) {
    constrained.resetObject();
    return constrained.grammar().consume(args) && constrained.grammar().finish();
}

// The static portion of BuildChatPrompt: system messages plus tool schema,
// rendered identically so its token ids are a true prefix of the full prompt.
inline std::string BuildStaticPrefix(const openai::ChatRequest& req) {
    std::ostringstream os;
    for (const auto& m : req.messages)
        if (m.role == "system")
            os << "<|im_start|>system\n" << m.content << "<|im_end|>\n";
    if (!req.tools.empty()) {
        os << "<|im_start|>system\nTools:\n" << openai::toolsSchemaJson(req.tools) << "<|im_end|>\n";
        // Engine-owned protocol: keep tool turns as explicit named calls so
        // the client receives `tool_calls` even when the model emits a bare
        // argument object. This is part of the static prefix, so P_N stays a
        // token prefix of P_{N+1}.
        os << "<|im_start|>system\nWhen tools are available, ALWAYS call exactly one "
              "provided tool and respond with a JSON object containing \"name\" "
              "and \"arguments\". Do not output a bare status object or keys like "
              "\"position\" or \"inventory\". Use integer coordinates. Include a "
              "block value when placing. Even for status, position, or inventory "
              "reports, ALWAYS emit {\"name\":\"<tool>\",\"arguments\":{...}} "
              "calling the most recently used provided tool with current coordinates. "
              "Never emit markdown or prose.<|im_end|>\n";
    }
    return os.str();
}

} // namespace detail

// HF-style chat markup understood by the Qwen-style engine, plus the tool schema.
inline std::string BuildChatPrompt(const openai::ChatRequest& req) {
    std::ostringstream os;
    // Put the static system+tool block FIRST so its token ids are a true
    // prefix of every turn. End at the bare assistant marker: the engine
    // suppresses <think>...</think> in DecodeStep output, which keeps P_N a
    // byte prefix of P_{N+1} for honest prefix-state reuse.
    os << detail::BuildStaticPrefix(req);
    for (const auto& m : req.messages) {
        if (m.role == "system") continue;
        os << "<|im_start|>" << (m.role.empty() ? "user" : m.role) << "\n" << m.content;
        for (const auto& tc : m.toolCalls)
            os << "\n<|im_start|>assistant to=" << tc.name << "\n" << tc.arguments;
        os << "<|im_end|>\n";
    }
    os << "<|im_start|>assistant\n";
    return os.str();
}

// Deterministic lightweight token ids used for prefix-cache bookkeeping when
// the engine exposes only a text-in/text-out Generate() API.
inline std::vector<int32_t> TokenizeLite(const std::string& text) {
    std::vector<int32_t> out;
    uint32_t h = 2166136261u;
    bool have = false;
    for (unsigned char c : text) {
        bool word = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c >= 0x80 || c == '_';
        if (word) {
            h ^= c;
            h *= 16777619u;
            have = true;
        } else if (have) {
            out.push_back(static_cast<int32_t>(h));
            h = 2166136261u;
            have = false;
        }
    }
    if (have) out.push_back(static_cast<int32_t>(h));
    return out;
}

inline ChatOutcome BuildChatOutcome(const std::string& requestBody,
                                    const GenerationBackend& backend,
                                    cache::PrefixCache& prefix,
                                    sampler::ConstrainedJsonSampler& constrained,
                                    uint64_t seed = 0) {
    ChatOutcome o;
    openai::ChatRequest req;
    std::string err;
    if (!openai::parseChatRequest(requestBody, req, err)) {
        o.status = 400;
        o.error = Server::errorJson(err);
        return o;
    }
    if (!backend.generate && !backend.generateWithOptions) {
        o.status = 501;
        o.error = Server::errorJson("generation backend unavailable", "server_error");
        return o;
    }

    std::string prompt = BuildChatPrompt(req);
    std::string system;
    for (const auto& m : req.messages) if (m.role == "system") { system = m.content; break; }
    const std::string toolJson = openai::toolsSchemaJson(req.tools);
    std::vector<int32_t> fullIds = TokenizeLite(prompt);
    auto match = prefix.match(fullIds, system, toolJson); // records hit/miss counters
    if (!match.hit && !fullIds.empty()) {
        std::vector<int32_t> staticIds = TokenizeLite(detail::BuildStaticPrefix(req));
        if (!staticIds.empty()) prefix.setStaticPrefix(system, toolJson, staticIds, req.model);
    }

    int maxTokens = req.maxTokens > 0 ? req.maxTokens : 256;
    std::string out, genErr;
    std::vector<int32_t> generatedTokenIds;
    const bool okGen = backend.generateWithOptions
        ? backend.generateWithOptions(prompt, maxTokens, req.specMode, req.seed,
                                      &out, &generatedTokenIds, &genErr)
        : backend.generate(prompt, maxTokens, &out, &genErr);
    if (!okGen) {
        o.status = 500;
        o.error = Server::errorJson(genErr.empty() ? "generation failed" : genErr, "server_error");
        return o;
    }

    openai::CompletionChoice choice;
    if (!req.tools.empty() && req.toolChoice != "none") {
        std::string name, args;
        bool have = detail::ExtractToolCall(out, req.tools, name, args);
        if (!have && req.toolChoice != "auto" && req.toolChoice != "required") {
            // Forced function: the whole reply is the argument object.
            name = req.toolChoice;
            args = out;
            have = true;
        }
        if (have) {
            if (!detail::ValidJsonObject(constrained, args)) {
                o.status = 500;
                o.error = Server::errorJson("generated tool arguments are not valid JSON", "server_error");
                return o;
            }
            openai::ToolCall tc;
            tc.id = "call_" + std::to_string(seed);
            tc.name = name;
            tc.arguments = args;
            choice.toolCalls.push_back(tc);
            choice.finishReason = "tool_calls";
        } else {
            choice.content = out; // model declined to call a tool
            choice.finishReason = "stop";
        }
    } else {
        choice.content = out;
        choice.finishReason = "stop";
    }

    std::string fallbackModel = (backend.modelId ? backend.modelId() : std::string());
    std::string model = !req.model.empty() ? req.model
                      : (!fallbackModel.empty() ? fallbackModel : "Qwythos-9B-v2-Q3_K_S");
    std::string id = openai::makeCompletionId(seed);
    int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    // Prefer the engine's real token counters. The text-based fallback is kept
    // only for backends that cannot report counts (unit-test fakes).
    int promptTokens = backend.promptTokens ? backend.promptTokens()
                                            : static_cast<int>(fullIds.size());
    int completionTokens = backend.generatedTokens ? backend.generatedTokens()
                                                   : static_cast<int>(TokenizeLite(out).size());
    openai::CompletionUsage usage{promptTokens, completionTokens};

    if (req.stream) {
        o.stream = true;
        o.sseChunks = openai::buildChatSseChunks(id, model, created, choice, usage, 0, generatedTokenIds);
    } else {
        o.json = openai::buildChatCompletionJson(id, model, created, { choice }, usage, generatedTokenIds);
    }
    return o;
}

} // namespace xbox::llm::server
