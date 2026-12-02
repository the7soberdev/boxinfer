// GBNF JSON validity + token-mask tests.
#include "../../src/sampler/json_grammar.hpp"
#include "../../src/sampler/constrained_sampler.hpp"

#include <string>
#include <vector>

#include "test_util.hpp"

using namespace xbox::llm::sampler;

int main() {
    // --- full-document validity -----------------------------------------
    const std::vector<std::string> valid = {
        "{}", "{\"a\":1}", "{\"a\":1,\"b\":[2,3]}", "[1,2,3]", "[]",
        "\"hello\"", "123", "-1.5e+3", "0", "true", "false", "null",
        "{\"nested\":{\"x\":[{\"y\":\"z\"}]}}",
        "{\"u\":\"\\u0041\\n\\t\"}", "  { \"a\" : 1 }  "
    };
    for (const auto& s : valid) CHECK_MSG(JsonGrammarState::isValidJson(s), ("valid: " + s).c_str());

    const std::vector<std::string> invalid = {
        "", "{", "{\"a\":}", "{\"a\":1,}", "{a:1}", "[1,]", "[", "\"unterminated",
        "01", "1.", "1e", "-", "tru", "nul", "{\"a\":\"\\q\"}", "{\"a\":1}x",
        "{\"a\" 1}", "[1 2]", "{'a':1}", "NaN", "{\"a\":1 \"b\":2}"
    };
    for (const auto& s : invalid) CHECK_MSG(!JsonGrammarState::isValidJson(s), ("invalid: " + s).c_str());

    // Object-only grammar for tool arguments.
    CHECK(JsonGrammarState::isValidJsonObject("{\"x\":1}"));
    CHECK(!JsonGrammarState::isValidJsonObject("[]"));
    CHECK(!JsonGrammarState::isValidJsonObject("5"));
    CHECK(!JsonGrammarState::isValidJsonObject("null"));

    // --- streaming prefix validity --------------------------------------
    {
        JsonGrammarState g;
        CHECK(g.consume("{\"a\":"));
        CHECK(g.validPrefix());
        CHECK(!g.complete());
        CHECK(g.consume("1}"));
        CHECK(g.complete());
        CHECK(!g.consume("x")); // trailing garbage invalid
    }
    {
        JsonGrammarState g;
        CHECK(g.consume("{\"a\":\"\\u00"));
        CHECK(g.validPrefix());
        CHECK(g.consume("41\"}"));
        CHECK(g.finish());
    }
    {
        // UTF-8 code point split across two token boundaries.
        JsonGrammarState g;
        CHECK(g.consume("\"\xE2\x82"));
        CHECK(g.validPrefix());
        CHECK(g.consume("\xAC\""));
        CHECK(g.finish());
    }
    {
        JsonGrammarState g;
        CHECK(!g.consume("\"\xC0\x80\"")); // overlong encoding
    }

    // --- token mask ------------------------------------------------------
    {
        // A tiny byte-level vocabulary.
        std::vector<std::string> vocab = {
            "{", "}", "[", "]", "\"", ":", ",", "a", "x", "1", "2",
            "t", "r", "u", "e", "-", " ", "\n"
        };
        auto index = [&](const std::string& s) {
            for (size_t i = 0; i < vocab.size(); ++i) if (vocab[i] == s) return static_cast<int>(i);
            return -1;
        };

        JsonGrammarState g;
        g.resetObject();
        auto mask = g.maskTokens(vocab);
        CHECK(mask[index("{")] != 0);
        CHECK(mask[index(" ")] != 0);
        CHECK(mask[index("x")] == 0);   // object must start with '{'
        CHECK(mask[index("1")] == 0);
        CHECK(mask[index("[")] == 0);

        CHECK(g.consume("{"));
        mask = g.maskTokens(vocab);
        CHECK(mask[index("\"")] != 0); // object key
        CHECK(mask[index("}")] != 0);  // empty object close
        CHECK(mask[index("1")] == 0);

        CHECK(g.consume("\"a\""));
        mask = g.maskTokens(vocab);
        CHECK(mask[index(":")] != 0);
        CHECK(mask[index(",")] == 0);

        CHECK(g.consume(":"));
        mask = g.maskTokens(vocab);
        CHECK(mask[index("1")] != 0);
        CHECK(mask[index("x")] == 0); // bare identifier is not a JSON value

        CHECK(g.consume("1}"));
        CHECK(g.complete());
        mask = g.maskTokens(vocab);
        CHECK(mask[index("}")] == 0); // cannot extend a complete document

        // applyMask writes -inf into disallowed logits.
        std::vector<float> logits(vocab.size(), 1.0f);
        g.applyMask(mask, logits);
        CHECK(logits[index("}")] < -1.0e29f);
        CHECK(logits[index("x")] < -1.0e29f);
    }

    // --- constrained sampler end-to-end ---------------------------------
    {
        ConstrainedJsonSampler s;
        s.setTokenTable({"{" , "\"", "x", "\"", ":", "1", "}", ",", "y", "2", " ", "junk"});
        s.resetObject();
        std::vector<float> logits(12, 0.0f);
        s.constrainLogits(logits);
        CHECK(logits[0] > -1.0e29f); // '{'
        CHECK(logits[11] < -1.0e29f); // 'junk'

        const int seq[] = {0, 1, 2, 3, 4, 5, 6}; // {"x":1}
        for (int id : seq) CHECK(s.commit(id));
        CHECK(s.finished());
        CHECK(JsonGrammarState::isValidJsonObject("{\"x\":1}"));
        CHECK(!s.commit(7)); // cannot continue after completion
    }
    {
        // Out-of-range token ids are rejected rather than silently allowed.
        ConstrainedJsonSampler s;
        s.setTokenTable({"{" , "\"", "x"});
        s.resetObject();
        std::vector<float> logits(5, 0.0f);
        s.constrainLogits(logits);
        CHECK(logits[0] > -1.0e29f);
        CHECK(logits[3] < -1.0e29f);
        CHECK(logits[4] < -1.0e29f);
    }

    return testutil::report("test_gbnf");
}
