#include "openai.hpp"

#include "json.hpp"

#include <chrono>
#include <cstdio>

namespace xbox::llm::openai {
namespace {

using xbox::llm::json::Value;

ToolCall parseToolCall(const Value& v) {
    ToolCall tc;
    if (const Value* id = v.find("id")) tc.id = id->asString();
    if (const Value* type = v.find("type")) tc.type = type->asString("function");
    if (const Value* fn = v.find("function")) {
        if (const Value* name = fn->find("name")) tc.name = name->asString();
        if (const Value* args = fn->find("arguments")) {
            tc.arguments = args->isString() ? args->string : xbox::llm::json::dump(*args);
        }
    }
    return tc;
}

} // namespace

bool parseChatRequest(const std::string& jsonText, ChatRequest& out, std::string& error) {
    try {
        Value root = xbox::llm::json::parse(jsonText);
        if (!root.isObject()) { error = "request must be a JSON object"; return false; }

        if (const Value* v = root.find("model")) out.model = v->asString();
        if (const Value* v = root.find("stream")) out.stream = v->asBool(false);
        if (const Value* v = root.find("temperature")) out.temperature = xbox::llm::json::dump(*v);
        if (const Value* v = root.find("top_p")) out.topP = xbox::llm::json::dump(*v);
        if (const Value* v = root.find("max_tokens")) out.maxTokens = static_cast<int>(v->asNumber(-1));
        if (const Value* v = root.find("n")) out.n = static_cast<int>(v->asNumber(1));
        if (const Value* v = root.find("user")) out.user = v->asString();
        if (const Value* v = root.find("spec_mode")) out.specMode = v->asString("off");
        if (const Value* v = root.find("seed")) out.seed = static_cast<uint64_t>(std::max(0.0, v->asNumber(0.0)));

        if (const Value* msgs = root.find("messages")) {
            if (!msgs->isArray()) { error = "messages must be an array"; return false; }
            for (const Value& mv : msgs->array) {
                if (!mv.isObject()) continue;
                ChatMessage m;
                if (const Value* v = mv.find("role")) m.role = v->asString();
                if (const Value* v = mv.find("content")) {
                    m.content = v->isString() ? v->string : (v->isNull() ? std::string() : xbox::llm::json::dump(*v));
                }
                if (const Value* v = mv.find("name")) m.name = v->asString();
                if (const Value* v = mv.find("tool_call_id")) m.toolCallId = v->asString();
                if (const Value* tcs = mv.find("tool_calls")) {
                    if (tcs->isArray()) for (const Value& tc : tcs->array) m.toolCalls.push_back(parseToolCall(tc));
                }
                out.messages.push_back(m);
            }
        }

        if (const Value* tools = root.find("tools")) {
            if (!tools->isArray()) { error = "tools must be an array"; return false; }
            for (const Value& tv : tools->array) {
                if (!tv.isObject()) continue;
                Tool t;
                if (const Value* v = tv.find("type")) t.type = v->asString("function");
                const Value* fn = tv.find("function");
                if (!fn || !fn->isObject()) continue;
                if (const Value* v = fn->find("name")) t.name = v->asString();
                if (const Value* v = fn->find("description")) t.description = v->asString();
                if (const Value* v = fn->find("parameters")) {
                    t.parameters = v->isString() ? v->string : xbox::llm::json::dump(*v);
                }
                out.tools.push_back(t);
            }
        }

        if (const Value* tc = root.find("tool_choice")) {
            if (tc->isString()) out.toolChoice = tc->string;
            else if (const Value* fn = tc->find("function")) {
                if (const Value* name = fn->find("name")) out.toolChoice = name->asString();
            }
        }

        if (out.messages.empty()) { error = "at least one message is required"; return false; }
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

std::string buildChatCompletionJson(const std::string& id, const std::string& model,
                                    int64_t created, const std::vector<CompletionChoice>& choices,
                                    const CompletionUsage& usage,
                                    const std::vector<int32_t>& tokenIds) {
    Value root;
    root.type = Value::Type::Object;
    root.object["id"] = Value{ Value::Type::String, false, 0, id, {}, {} };
    root.object["object"] = Value{ Value::Type::String, false, 0, "chat.completion", {}, {} };
    root.object["created"] = Value{ Value::Type::Number, false, static_cast<double>(created), "", {}, {} };
    root.object["model"] = Value{ Value::Type::String, false, 0, model, {}, {} };

    Value arr; arr.type = Value::Type::Array;
    for (const CompletionChoice& c : choices) {
        Value ch; ch.type = Value::Type::Object;
        ch.object["index"] = Value{ Value::Type::Number, false, static_cast<double>(c.index), "", {}, {} };
        Value msg; msg.type = Value::Type::Object;
        msg.object["role"] = Value{ Value::Type::String, false, 0, "assistant", {}, {} };
        msg.object["content"] = Value{ Value::Type::String, false, 0, c.content, {}, {} };
        if (!c.toolCalls.empty()) {
            Value tcs; tcs.type = Value::Type::Array;
            for (const ToolCall& tc : c.toolCalls) {
                Value tv; tv.type = Value::Type::Object;
                tv.object["id"] = Value{ Value::Type::String, false, 0, tc.id, {}, {} };
                tv.object["type"] = Value{ Value::Type::String, false, 0, tc.type, {}, {} };
                Value fn; fn.type = Value::Type::Object;
                fn.object["name"] = Value{ Value::Type::String, false, 0, tc.name, {}, {} };
                // Arguments are emitted as a JSON string, matching OpenAI's tool_calls shape.
                fn.object["arguments"] = Value{ Value::Type::String, false, 0, tc.arguments, {}, {} };
                tv.object["function"] = fn;
                tcs.array.push_back(tv);
            }
            msg.object["tool_calls"] = tcs;
        }
        ch.object["message"] = msg;
        ch.object["finish_reason"] = Value{ Value::Type::String, false, 0, c.finishReason, {}, {} };
        arr.array.push_back(ch);
    }
    root.object["choices"] = arr;

    Value u; u.type = Value::Type::Object;
    u.object["prompt_tokens"] = Value{ Value::Type::Number, false, static_cast<double>(usage.promptTokens), "", {}, {} };
    u.object["completion_tokens"] = Value{ Value::Type::Number, false, static_cast<double>(usage.completionTokens), "", {}, {} };
    u.object["total_tokens"] = Value{ Value::Type::Number, false, static_cast<double>(usage.totalTokens()), "", {}, {} };
    root.object["usage"] = u;

    if (!tokenIds.empty()) {
        Value tids; tids.type = Value::Type::Array;
        tids.array.reserve(tokenIds.size());
        for (int32_t tid : tokenIds)
            tids.array.push_back(Value{ Value::Type::Number, false, static_cast<double>(tid), "", {}, {} });
        root.object["token_ids"] = std::move(tids);
    }

    return xbox::llm::json::dump(root);
}

std::string buildSseChunk(const std::string& id, const std::string& model, int64_t created,
                          const std::string& delta, const std::string& finishReason) {
    Value deltaObj = xbox::llm::json::parse(delta.empty() ? "{}" : delta);
    Value root; root.type = Value::Type::Object;
    root.object["id"] = Value{ Value::Type::String, false, 0, id, {}, {} };
    root.object["object"] = Value{ Value::Type::String, false, 0, "chat.completion.chunk", {}, {} };
    root.object["created"] = Value{ Value::Type::Number, false, static_cast<double>(created), "", {}, {} };
    root.object["model"] = Value{ Value::Type::String, false, 0, model, {}, {} };
    Value choices; choices.type = Value::Type::Array;
    Value ch; ch.type = Value::Type::Object;
    ch.object["index"] = Value{ Value::Type::Number, false, 0, "", {}, {} };
    ch.object["delta"] = deltaObj;
    ch.object["finish_reason"] = finishReason.empty()
        ? Value()
        : Value{ Value::Type::String, false, 0, finishReason, {}, {} };
    choices.array.push_back(ch);
    root.object["choices"] = choices;
    return xbox::llm::json::dump(root);
}

std::vector<std::string> buildChatSseChunks(const std::string& id, const std::string& model,
                                            int64_t created, const CompletionChoice& choice,
                                            const CompletionUsage& usage,
                                            size_t contentChunkChars,
                                            const std::vector<int32_t>& tokenIds) {
    std::vector<std::string> out;
    out.push_back(buildSseChunk(id, model, created, "{\"role\":\"assistant\",\"content\":\"\"}", ""));

    for (const std::string& piece : chunkString(choice.content, contentChunkChars)) {
        Value d; d.type = Value::Type::Object;
        d.object["content"] = Value{ Value::Type::String, false, 0, piece, {}, {} };
        out.push_back(buildSseChunk(id, model, created, xbox::llm::json::dump(d), ""));
    }
    for (size_t i = 0; i < choice.toolCalls.size(); ++i) {
        const ToolCall& tc = choice.toolCalls[i];
        Value fn; fn.type = Value::Type::Object;
        fn.object["name"] = Value{ Value::Type::String, false, 0, tc.name, {}, {} };
        fn.object["arguments"] = Value{ Value::Type::String, false, 0, tc.arguments, {}, {} };
        Value tcObj; tcObj.type = Value::Type::Object;
        tcObj.object["index"] = Value{ Value::Type::Number, false, static_cast<double>(i), "", {}, {} };
        tcObj.object["id"] = Value{ Value::Type::String, false, 0, tc.id, {}, {} };
        tcObj.object["type"] = Value{ Value::Type::String, false, 0, tc.type, {}, {} };
        tcObj.object["function"] = fn;
        Value d; d.type = Value::Type::Object;
        d.object["tool_calls"] = Value{ Value::Type::Array, false, 0, "", {tcObj}, {} };
        out.push_back(buildSseChunk(id, model, created, xbox::llm::json::dump(d), ""));
    }

    out.push_back(buildSseChunk(id, model, created, "{}",
                                choice.finishReason.empty() ? "stop" : choice.finishReason));
    Value u; u.type = Value::Type::Object;
    u.object["prompt_tokens"] = Value{ Value::Type::Number, false, static_cast<double>(usage.promptTokens), "", {}, {} };
    u.object["completion_tokens"] = Value{ Value::Type::Number, false, static_cast<double>(usage.completionTokens), "", {}, {} };
    u.object["total_tokens"] = Value{ Value::Type::Number, false, static_cast<double>(usage.totalTokens()), "", {}, {} };
    Value wrapper; wrapper.type = Value::Type::Object;
    // OpenAI streams usage in a chunk with empty choices.
    wrapper.object["choices"] = Value{ Value::Type::Array, false, 0, "", {}, {} };
    wrapper.object["usage"] = u;
    wrapper.object["id"] = Value{ Value::Type::String, false, 0, id, {}, {} };
    wrapper.object["object"] = Value{ Value::Type::String, false, 0, "chat.completion.chunk", {}, {} };
    wrapper.object["created"] = Value{ Value::Type::Number, false, static_cast<double>(created), "", {}, {} };
    wrapper.object["model"] = Value{ Value::Type::String, false, 0, model, {}, {} };
    if (!tokenIds.empty()) {
        Value tids; tids.type = Value::Type::Array;
        tids.array.reserve(tokenIds.size());
        for (int32_t tid : tokenIds)
            tids.array.push_back(Value{ Value::Type::Number, false, static_cast<double>(tid), "", {}, {} });
        wrapper.object["token_ids"] = std::move(tids);
    }
    out.push_back(xbox::llm::json::dump(wrapper));
    return out;
}

std::vector<std::string> chunkString(const std::string& s, size_t maxChars) {
    if (maxChars == 0 || s.size() <= maxChars) return { s };
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size(); i += maxChars) out.push_back(s.substr(i, maxChars));
    return out;
}

std::string toolsSchemaJson(const std::vector<Tool>& tools) {
    Value arr; arr.type = Value::Type::Array;
    for (const Tool& t : tools) {
        Value tv; tv.type = Value::Type::Object;
        tv.object["type"] = Value{ Value::Type::String, false, 0, t.type, {}, {} };
        Value fn; fn.type = Value::Type::Object;
        fn.object["name"] = Value{ Value::Type::String, false, 0, t.name, {}, {} };
        if (!t.description.empty())
            fn.object["description"] = Value{ Value::Type::String, false, 0, t.description, {}, {} };
        if (!t.parameters.empty())
            fn.object["parameters"] = xbox::llm::json::parse(t.parameters);
        tv.object["function"] = fn;
        arr.array.push_back(tv);
    }
    return xbox::llm::json::dump(arr);
}

std::string makeCompletionId(uint64_t seed) {
    auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    uint64_t h = seed ^ static_cast<uint64_t>(now);
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "chatcmpl-%016llx", static_cast<unsigned long long>(h));
    return buf;
}

} // namespace xbox::llm::openai
