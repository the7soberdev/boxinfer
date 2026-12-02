// GBNF-style constrained JSON grammar for tool-call arguments.
//
// This is an incremental JSON *prefix* validator: it accepts every byte string
// that can still become a valid JSON value, and rejects any byte string that
// can no longer do so. That property is exactly what a logit mask needs, so a
// Mineflayer tool call can never emit malformed JSON.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xbox::llm::sampler {

enum class State {
    Value,            // expecting a value
    ArrayOpen,        // just after '['  -> value or ']'
    ArrayComma,       // just after ',' in array -> value required
    ObjectOpen,       // just after '{'  -> key or '}'
    ObjectComma,      // just after ',' in object -> key required
    ObjectColonWait,  // just after a key string -> ':'
    ObjectColon,      // just after ':' -> value required
    ArrayEnd,         // after a value in array -> ',' or ']'
    ObjectEnd,        // after a value in object -> ',' or '}'
    String,
    StringEsc,
    StringUnicode,
    Number,
    Literal,
    Done,
    Invalid
};

enum class NumState { Sign, IntZero, IntDigits, Dot, FracDigits, ExpMark, ExpSign, ExpDigits };

class JsonGrammarState {
public:
    JsonGrammarState() { reset(); }

    // Expect any complete JSON value at top level.
    void reset();
    // Expect a top-level JSON *object* (tool-call arguments shape).
    void resetObject();

    // Feed one decoded Unicode code point. Returns validPrefix().
    bool consumeCodePoint(uint32_t cp);
    // Feed raw UTF-8 bytes (handles code points split across calls/tokens).
    bool consume(const std::string& bytes);

    // Finalize a pending number at end-of-input. Invalid for unfinished
    // strings, literals, or numbers such as "1." / "1e".
    bool finish();

    bool validPrefix() const { return state_ != State::Invalid; }
    bool complete() const { return state_ == State::Done && validPrefix(); }
    State state() const { return state_; }
    size_t containerDepth() const { return stack_.size(); }

    // Clone-based token filtering. A token is allowed when appending its bytes
    // keeps the grammar a valid JSON prefix. `mask[i] != 0` means allowed.
    std::vector<uint8_t> maskTokens(const std::vector<std::string>& tokenBytes) const;

    // Write -inf (negInf) into disallowed logits, leaving allowed logits intact.
    void applyMask(const std::vector<uint8_t>& mask, std::vector<float>& logits,
                   float negInf = -1.0e30f) const;
    // Combined convenience.
    void constrainLogits(const std::vector<std::string>& tokenBytes, std::vector<float>& logits,
                         float negInf = -1.0e30f) const;

    // Standalone full-document validation (no streaming state kept).
    static bool isValidJson(const std::string& text);
    static bool isValidJsonObject(const std::string& text);

private:
    State state_ = State::Value;
    NumState num_ = NumState::Sign;
    std::string literal_;
    std::vector<char> stack_;        // 'o' object, 'a' array (avoids brace ambiguity)
    uint32_t unicodeRemaining_ = 0;
    bool stringIsKey_ = false;
    bool topMustBeObject_ = false; // resetObject(): top-level value must be '{'
    std::string utf8Buf_;
    uint32_t utf8Expected_ = 0;

    void invalidate() { state_ = State::Invalid; }
    bool canStartValue() const;
    void startNumber(uint32_t cp);
    bool numberAccepts(uint32_t cp) const;
    void advanceNumber(uint32_t cp);
    void startLiteral(const char* text);
    void finalizeValue();
    bool finalizeNumber();
    void closeContainer(char kind);
};

} // namespace xbox::llm::sampler
