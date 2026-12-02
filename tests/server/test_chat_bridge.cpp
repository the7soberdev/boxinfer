// Integration-logic tests for the chat bridge (no WinRT, no network).
#include "../../src/server/chat_bridge.hpp"
#include "../../src/server/http.hpp"
#include "../../src/server/json.hpp"

#include <string>

#include "test_util.hpp"

using namespace xbox::llm;

static std::string ChatBody(bool stream, const std::string& tools = "") {
    std::string s = "{\"model\":\"m\",\"stream\":" + std::string(stream ? "true" : "false") +
                    ",\"messages\":[{\"role\":\"system\",\"content\":\"You are a bot.\"},"
                    "{\"role\":\"user\",\"content\":\"mine iron\"}]";
    if (!tools.empty()) s += ",\"tools\":" + tools;
    return s + "}";
}

static const char* kMineTool =
    "[{\"type\":\"function\",\"function\":{\"name\":\"mine\",\"parameters\":{\"type\":\"object\"}}}]";

// Tools whose schemas carry `required` keys, for the direct-argument fallback.
static const char* kMineToolReq =
    "[{\"type\":\"function\",\"function\":{\"name\":\"mine\",\"parameters\":{\"type\":\"object\",\"required\":[\"block\"]}}}]";
static const char* kTwoToolsReq =
    "[{\"type\":\"function\",\"function\":{\"name\":\"mine\",\"parameters\":{\"type\":\"object\",\"required\":[\"block\"]}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"smelt\",\"parameters\":{\"type\":\"object\",\"required\":[\"ore\"]}}}]";

int main() {
    cache::PrefixCache prefix;
    sampler::ConstrainedJsonSampler constrained;

    // --- plain text completion ------------------------------------------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) {
            *out = "hello miner"; return true;
        };
        auto o = server::BuildChatOutcome(ChatBody(false), gen, prefix, constrained, 1);
        CHECK(o.status == 200 && !o.stream);
        json::Value v = json::parse(o.json);
        CHECK(v.object.at("choices").array[0].object.at("message").object.at("content").asString() == "hello miner");
        CHECK(v.object.at("choices").array[0].object.at("finish_reason").asString() == "stop");
        CHECK(v.object.at("usage").object.at("prompt_tokens").asNumber() > 0);
    }

    // --- SSE completion --------------------------------------------------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) { *out = "streamed"; return true; };
        auto o = server::BuildChatOutcome(ChatBody(true), gen, prefix, constrained, 2);
        CHECK(o.status == 200 && o.stream);
        CHECK(o.sseChunks.size() >= 4);
        for (const auto& ch : o.sseChunks) CHECK(json::parse(ch).isObject());
    }

    // --- valid tool call -------------------------------------------------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) {
            *out = "{\"name\":\"mine\",\"arguments\":\"{\\\"block\\\":\\\"iron_ore\\\"}\"}";
            return true;
        };
        auto o = server::BuildChatOutcome(ChatBody(false, kMineTool), gen, prefix, constrained, 3);
        CHECK(o.status == 200);
        json::Value v = json::parse(o.json);
        const json::Value& ch = v.object.at("choices").array[0];
        CHECK(ch.object.at("finish_reason").asString() == "tool_calls");
        const json::Value& tc = ch.object.at("message").object.at("tool_calls").array[0];
        CHECK(tc.object.at("function").object.at("name").asString() == "mine");
        CHECK(json::parse(tc.object.at("function").object.at("arguments").asString()).isObject());
    }

    // --- fallback: direct argument object, single tool ------------------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) {
            *out = "{\"block\":\"iron_ore\"}"; return true;
        };
        auto o = server::BuildChatOutcome(ChatBody(false, kMineToolReq), gen, prefix, constrained, 10);
        CHECK(o.status == 200);
        json::Value v = json::parse(o.json);
        const json::Value& ch = v.object.at("choices").array[0];
        CHECK(ch.object.at("finish_reason").asString() == "tool_calls");
        const json::Value& tc = ch.object.at("message").object.at("tool_calls").array[0];
        CHECK(tc.object.at("function").object.at("name").asString() == "mine");
        // args must be the exact object text the model emitted, not a re-dump.
        CHECK(tc.object.at("function").object.at("arguments").asString() == "{\"block\":\"iron_ore\"}");
    }

    // --- fallback: object embedded in surrounding text ------------------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) {
            *out = "Sure, here it is: {\"block\":\"iron_ore\"} done"; return true;
        };
        auto o = server::BuildChatOutcome(ChatBody(false, kMineToolReq), gen, prefix, constrained, 11);
        CHECK(o.status == 200);
        json::Value v = json::parse(o.json);
        const json::Value& ch = v.object.at("choices").array[0];
        CHECK(ch.object.at("finish_reason").asString() == "tool_calls");
        const json::Value& tc = ch.object.at("message").object.at("tool_calls").array[0];
        CHECK(tc.object.at("function").object.at("name").asString() == "mine");
        CHECK(tc.object.at("function").object.at("arguments").asString() == "{\"block\":\"iron_ore\"}");
    }

    // --- fallback: unique match by required keys among multiple tools ----
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) {
            *out = "{\"ore\":\"iron\"}"; return true; // satisfies smelt, not mine
        };
        auto o = server::BuildChatOutcome(ChatBody(false, kTwoToolsReq), gen, prefix, constrained, 12);
        CHECK(o.status == 200);
        json::Value v = json::parse(o.json);
        const json::Value& ch = v.object.at("choices").array[0];
        CHECK(ch.object.at("finish_reason").asString() == "tool_calls");
        const json::Value& tc = ch.object.at("message").object.at("tool_calls").array[0];
        CHECK(tc.object.at("function").object.at("name").asString() == "smelt");
        CHECK(tc.object.at("function").object.at("arguments").asString() == "{\"ore\":\"iron\"}");
    }

    // --- no unique match: no tool_calls, content preserved --------------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) {
            *out = "{\"block\":\"iron\",\"ore\":\"iron\"}"; return true; // satisfies both
        };
        auto o = server::BuildChatOutcome(ChatBody(false, kTwoToolsReq), gen, prefix, constrained, 13);
        CHECK(o.status == 200);
        json::Value v = json::parse(o.json);
        const json::Value& ch = v.object.at("choices").array[0];
        CHECK(ch.object.at("finish_reason").asString() == "stop");
        CHECK(ch.object.at("message").object.find("tool_calls") == ch.object.at("message").object.end());
        CHECK(ch.object.at("message").object.at("content").asString() == "{\"block\":\"iron\",\"ore\":\"iron\"}");
    }
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) {
            *out = "{\"foo\":1}"; return true; // satisfies neither tool
        };
        auto o = server::BuildChatOutcome(ChatBody(false, kTwoToolsReq), gen, prefix, constrained, 14);
        CHECK(o.status == 200);
        json::Value v = json::parse(o.json);
        const json::Value& msg = v.object.at("choices").array[0].object.at("message");
        CHECK(msg.object.find("tool_calls") == msg.object.end());
    }

    // --- object with a `name` field never takes the fallback ------------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) {
            *out = "{\"name\":\"bogus\",\"block\":\"iron\"}"; return true;
        };
        auto o = server::BuildChatOutcome(ChatBody(false, kMineToolReq), gen, prefix, constrained, 15);
        CHECK(o.status == 200);
        json::Value v = json::parse(o.json);
        const json::Value& msg = v.object.at("choices").array[0].object.at("message");
        CHECK(msg.object.find("tool_calls") == msg.object.end());
    }

    // --- malformed tool arguments are rejected, never emitted -----------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) {
            *out = "{\"name\":\"mine\",\"arguments\":\"{bad}\"}"; return true;
        };
        auto o = server::BuildChatOutcome(ChatBody(false, kMineTool), gen, prefix, constrained, 4);
        CHECK(o.status == 500);
        CHECK(o.error.find("not valid JSON") != std::string::npos);
    }

    // --- backend error and parse error ----------------------------------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string*, std::string* err) { *err = "oom"; return false; };
        auto o = server::BuildChatOutcome(ChatBody(false), gen, prefix, constrained, 5);
        CHECK(o.status == 500 && o.error.find("oom") != std::string::npos);
        o = server::BuildChatOutcome("not json", gen, prefix, constrained, 6);
        CHECK(o.status == 400);
    }

    // --- prefix cache hit on a repeated turn -----------------------------
    {
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) { *out = "ok"; return true; };
        cache::PrefixCache p;
        sampler::ConstrainedJsonSampler c;
        auto s = ChatBody(false, kMineTool);
        server::BuildChatOutcome(s, gen, p, c, 7);
        server::BuildChatOutcome(s, gen, p, c, 8);
        CHECK(p.stats().lookups == 2);
        CHECK(p.stats().hits >= 1);
        CHECK(p.stats().tokensSaved > 0);
        CHECK(p.size() == 1);
    }

    // --- prompt shape ----------------------------------------------------
    {
        openai::ChatRequest req;
        std::string err;
        CHECK(openai::parseChatRequest(ChatBody(false, kMineTool), req, err));
        std::string prompt = server::BuildChatPrompt(req);
        CHECK(prompt.find("<|im_start|>system\nYou are a bot.") != std::string::npos);
        CHECK(prompt.find("\"mine\"") != std::string::npos);
        CHECK(prompt.find("<|im_start|>assistant\n") != std::string::npos);
        CHECK(!server::TokenizeLite(prompt).empty());
    }

    // --- full wire path through Server ----------------------------------
    {
        server::Server s;
        server::GenerationBackend gen;
        gen.generate = [](const std::string&, int, std::string* out, std::string*) { *out = "wire"; return true; };
        server::ServerHooks h;
        h.chat = [&](const std::string& body) { return server::BuildChatOutcome(body, gen, prefix, constrained, 9); };
        h.modelsInfo = [] { return "{\"status\":\"parsed\",\"version\":3}"; };
        s.setHooks(std::move(h));

        std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
                          std::to_string(ChatBody(false).size()) + "\r\n\r\n" + ChatBody(false);
        std::string wire = s.handleRaw(raw);
        CHECK(wire.find("\"content\":\"wire\"") != std::string::npos);
        CHECK(wire.find("Access-Control-Allow-Origin: *") != std::string::npos);

        raw = "GET /v1/models/info HTTP/1.1\r\n\r\n";
        wire = s.handleRaw(raw);
        CHECK(wire.find("\"status\":\"parsed\",\"version\":3") != std::string::npos);
        CHECK(wire.find("200 OK") != std::string::npos);
    }

    return testutil::report("test_chat_bridge");
}
