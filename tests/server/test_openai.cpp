// OpenAI request/response serialization tests (no network).
#include "../../src/server/openai.hpp"
#include "../../src/server/json.hpp"

#include <string>

#include "test_util.hpp"

using namespace xbox::llm;

int main() {
    // --- request parsing -------------------------------------------------
    {
        const std::string body = R"({
          "model":"Qwythos-9B-v2-Q3_K_S",
          "stream":true,
          "temperature":0.2,
          "max_tokens":128,
          "tool_choice":{"type":"function","function":{"name":"mine"}},
          "messages":[
            {"role":"system","content":"You are a Mineflayer bot."},
            {"role":"user","content":"mine iron"},
            {"role":"assistant","content":null,"tool_calls":[
              {"id":"call_1","type":"function","function":{"name":"mine","arguments":"{\"block\":\"iron_ore\"}"}}
            ]}
          ],
          "tools":[{"type":"function","function":{
            "name":"mine","description":"mine a block",
            "parameters":{"type":"object","properties":{"block":{"type":"string"}},"required":["block"]}
          }}]
        })";
        openai::ChatRequest req;
        std::string err;
        CHECK(openai::parseChatRequest(body, req, err));
        CHECK(req.model == "Qwythos-9B-v2-Q3_K_S");
        CHECK(req.stream);
        CHECK(req.maxTokens == 128);
        CHECK(req.toolChoice == "mine");
        CHECK(req.messages.size() == 3);
        CHECK(req.messages[0].role == "system");
        CHECK(req.messages[2].toolCalls.size() == 1);
        CHECK(req.messages[2].toolCalls[0].id == "call_1");
        CHECK(req.messages[2].toolCalls[0].name == "mine");
        CHECK(req.tools.size() == 1);
        CHECK(req.tools[0].parameters.find("iron_ore") == std::string::npos);
        CHECK(req.tools[0].parameters.find("\"block\"") != std::string::npos);
    }
    {
        openai::ChatRequest req;
        std::string err;
        CHECK(!openai::parseChatRequest("not json", req, err));
        CHECK(!err.empty());
        CHECK(!openai::parseChatRequest("{}", req, err)); // no messages
    }

    // --- non-stream response --------------------------------------------
    {
        openai::CompletionChoice c;
        c.content = "";
        c.finishReason = "tool_calls";
        c.toolCalls.push_back({"call_abc", "function", "mine", "{\"block\":\"iron_ore\"}"});
        openai::CompletionUsage u{12, 5};
        std::string wire = openai::buildChatCompletionJson("chatcmpl-1", "m", 1700000000, {c}, u);
        json::Value root = json::parse(wire);
        CHECK(root.object.at("id").asString() == "chatcmpl-1");
        CHECK(root.object.at("object").asString() == "chat.completion");
        const json::Value& choices = root.object.at("choices");
        CHECK(choices.isArray());
        const json::Value& msg = choices.array[0].object.at("message");
        CHECK(msg.object.at("role").asString() == "assistant");
        const json::Value& tcs = msg.object.at("tool_calls");
        CHECK(tcs.isArray() && tcs.array.size() == 1);
        const json::Value& fn = tcs.array[0].object.at("function");
        CHECK(fn.object.at("name").asString() == "mine");
        std::string args = fn.object.at("arguments").asString();
        json::Value parsedArgs = json::parse(args); // must be valid JSON object
        CHECK(parsedArgs.isObject());
        CHECK(parsedArgs.object.at("block").asString() == "iron_ore");
        CHECK(root.object.at("usage").object.at("total_tokens").asNumber() == 17);
    }

    // --- SSE chunks ------------------------------------------------------
    {
        openai::CompletionChoice c;
        c.content = "hello";
        c.finishReason = "stop";
        openai::CompletionUsage u{3, 2};
        auto chunks = openai::buildChatSseChunks("id", "m", 1, c, u, 2);
        CHECK(chunks.size() >= 5);
        for (const auto& ch : chunks) {
            json::Value v = json::parse(ch); // every payload is valid JSON
            CHECK(v.object.at("object").asString() == "chat.completion.chunk");
        }
        json::Value first = json::parse(chunks[0]);
        CHECK(first.object.at("choices").array[0].object.at("delta").object.at("role").asString() == "assistant");
        CHECK(chunks.back().find("\"total_tokens\":5") != std::string::npos);
        auto pieces = openai::chunkString("abcdef", 2);
        CHECK(pieces.size() == 3 && pieces[0] == "ab" && pieces[2] == "ef");
    }

    // --- tools schema for prefix cache ----------------------------------
    {
        openai::Tool t{"function", "mine", "mine a block", "{\"type\":\"object\"}"};
        std::string schema = openai::toolsSchemaJson({t});
        json::Value v = json::parse(schema);
        CHECK(v.isArray() && v.array.size() == 1);
        CHECK(v.array[0].object.at("function").object.at("name").asString() == "mine");
        CHECK(!openai::makeCompletionId(42).empty());
    }

    return testutil::report("test_openai");
}
