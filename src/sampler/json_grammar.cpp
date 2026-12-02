#include "json_grammar.hpp"

#include <cstring>

namespace xbox::llm::sampler {
namespace {

bool isWs(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r'; }
bool isDigit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
bool isHexCp(uint32_t cp) {
    return isDigit(cp) || (cp >= 'a' && cp <= 'f') || (cp >= 'A' && cp <= 'F');
}

} // namespace

void JsonGrammarState::reset() {
    state_ = State::Value;
    num_ = NumState::Sign;
    literal_.clear();
    stack_.clear();
    unicodeRemaining_ = 0;
    stringIsKey_ = false;
    topMustBeObject_ = false;
    utf8Buf_.clear();
    utf8Expected_ = 0;
}

void JsonGrammarState::resetObject() {
    reset();
    topMustBeObject_ = true;
}

bool JsonGrammarState::canStartValue() const {
    return state_ == State::Value || state_ == State::ArrayOpen ||
           state_ == State::ArrayComma || state_ == State::ObjectColon;
}

void JsonGrammarState::startNumber(uint32_t cp) {
    state_ = State::Number;
    if (cp == '-') num_ = NumState::Sign;
    else if (cp == '0') num_ = NumState::IntZero;
    else num_ = NumState::IntDigits;
}

bool JsonGrammarState::numberAccepts(uint32_t cp) const {
    switch (num_) {
    case NumState::Sign:      return isDigit(cp);
    case NumState::IntZero:   return cp == '.' || cp == 'e' || cp == 'E';
    case NumState::IntDigits: return isDigit(cp) || cp == '.' || cp == 'e' || cp == 'E';
    case NumState::Dot:       return isDigit(cp);
    case NumState::FracDigits:return isDigit(cp) || cp == 'e' || cp == 'E';
    case NumState::ExpMark:   return cp == '+' || cp == '-' || isDigit(cp);
    case NumState::ExpSign:   return isDigit(cp);
    case NumState::ExpDigits: return isDigit(cp);
    }
    return false;
}

void JsonGrammarState::advanceNumber(uint32_t cp) {
    switch (num_) {
    case NumState::Sign:
        num_ = (cp == '0') ? NumState::IntZero : NumState::IntDigits;
        break;
    case NumState::IntDigits:
        if (cp == '.') num_ = NumState::Dot;
        else if (cp == 'e' || cp == 'E') num_ = NumState::ExpMark;
        break;
    case NumState::IntZero:
        if (cp == '.') num_ = NumState::Dot;
        else if (cp == 'e' || cp == 'E') num_ = NumState::ExpMark;
        break;
    case NumState::Dot:       num_ = NumState::FracDigits; break;
    case NumState::FracDigits:
        if (cp == 'e' || cp == 'E') num_ = NumState::ExpMark;
        break;
    case NumState::ExpMark:   num_ = (cp == '+' || cp == '-') ? NumState::ExpSign : NumState::ExpDigits; break;
    case NumState::ExpSign:   num_ = NumState::ExpDigits; break;
    case NumState::ExpDigits: break;
    }
}

void JsonGrammarState::startLiteral(const char* text) {
    state_ = State::Literal;
    literal_ = text + 1; // first char consumed by the caller transition
}

void JsonGrammarState::finalizeValue() {
    if (stack_.empty()) { state_ = State::Done; return; }
    state_ = (stack_.back() == 'a') ? State::ArrayEnd : State::ObjectEnd;
}

bool JsonGrammarState::finalizeNumber() {
    if (num_ == NumState::IntZero || num_ == NumState::IntDigits ||
        num_ == NumState::FracDigits || num_ == NumState::ExpDigits) {
        finalizeValue();
        return true;
    }
    invalidate();
    return false;
}

void JsonGrammarState::closeContainer(char kind) {
    if (stack_.empty() || stack_.back() != kind) { invalidate(); return; }
    stack_.pop_back();
    finalizeValue();
}

bool JsonGrammarState::consumeCodePoint(uint32_t cp) {
    if (!validPrefix()) return false;
    const bool ws = isWs(cp);

    for (int guard = 0; guard < 8; ++guard) {
        if (!validPrefix()) return false;
        bool reprocess = false;
        switch (state_) {
        case State::Done:
            if (!ws) invalidate();
            break;

        case State::String:
            if (cp == '"') {
                if (stringIsKey_) { stringIsKey_ = false; state_ = State::ObjectColonWait; }
                else finalizeValue();
            } else if (cp == '\\') {
                state_ = State::StringEsc;
            } else if (cp < 0x20) {
                invalidate();
            }
            break;

        case State::StringEsc:
            if (cp == 'u') { state_ = State::StringUnicode; unicodeRemaining_ = 4; }
            else if (cp == '"' || cp == '\\' || cp == '/' || cp == 'b' || cp == 'f' ||
                     cp == 'n' || cp == 'r' || cp == 't') state_ = State::String;
            else invalidate();
            break;

        case State::StringUnicode:
            if (isHexCp(cp)) { if (--unicodeRemaining_ == 0) state_ = State::String; }
            else invalidate();
            break;

        case State::Literal:
            if (!literal_.empty() && cp == static_cast<uint32_t>(literal_[0])) {
                literal_.erase(literal_.begin());
                if (literal_.empty()) finalizeValue();
            } else invalidate();
            break;

        case State::Number:
            if (numberAccepts(cp)) advanceNumber(cp);
            else { finalizeNumber(); reprocess = true; }
            break;

        default:
            if (ws) break;
            if (topMustBeObject_ && stack_.empty() && cp != '{') { invalidate(); break; }
            if (cp == '{' && canStartValue()) { stack_.push_back('o'); state_ = State::ObjectOpen; }
            else if (cp == '[' && canStartValue()) { stack_.push_back('a'); state_ = State::ArrayOpen; }
            else if (cp == '"' && canStartValue()) { stringIsKey_ = false; state_ = State::String; }
            else if (cp == '"' && (state_ == State::ObjectOpen || state_ == State::ObjectComma)) {
                stringIsKey_ = true; state_ = State::String;
            }
            else if ((cp == '-' || isDigit(cp)) && canStartValue()) startNumber(cp);
            else if (cp == 't' && canStartValue()) startLiteral("true");
            else if (cp == 'f' && canStartValue()) startLiteral("false");
            else if (cp == 'n' && canStartValue()) startLiteral("null");
            else if (cp == ']' && (state_ == State::ArrayOpen || state_ == State::ArrayEnd)) closeContainer('a');
            else if (cp == '}' && (state_ == State::ObjectOpen || state_ == State::ObjectEnd)) closeContainer('o');
            else if (cp == ',' && state_ == State::ArrayEnd) state_ = State::ArrayComma;
            else if (cp == ',' && state_ == State::ObjectEnd) state_ = State::ObjectComma;
            else if (cp == ':' && state_ == State::ObjectColonWait) state_ = State::ObjectColon;
            else invalidate();
            break;
        }
        if (!reprocess) break;
    }
    return validPrefix();
}

bool JsonGrammarState::consume(const std::string& bytes) {
    for (unsigned char b : bytes) {
        if (utf8Buf_.empty()) {
            if (b < 0x80) {
                if (!consumeCodePoint(b)) return false;
                continue;
            }
            if ((b & 0xe0) == 0xc0) utf8Expected_ = 2;
            else if ((b & 0xf0) == 0xe0) utf8Expected_ = 3;
            else if ((b & 0xf8) == 0xf0) utf8Expected_ = 4;
            else { invalidate(); return false; }
            utf8Buf_.push_back(static_cast<char>(b));
        } else {
            if ((b & 0xc0) != 0x80) { invalidate(); return false; }
            utf8Buf_.push_back(static_cast<char>(b));
        }
        if (utf8Buf_.size() == utf8Expected_) {
            const unsigned char* p = reinterpret_cast<const unsigned char*>(utf8Buf_.data());
            uint32_t cp = 0;
            if (utf8Expected_ == 2) cp = ((p[0] & 0x1f) << 6) | (p[1] & 0x3f);
            else if (utf8Expected_ == 3) cp = ((p[0] & 0x0f) << 12) | ((p[1] & 0x3f) << 6) | (p[2] & 0x3f);
            else cp = ((p[0] & 0x07) << 18) | ((p[1] & 0x3f) << 12) | ((p[2] & 0x3f) << 6) | (p[3] & 0x3f);
            bool overlong = (utf8Expected_ == 2 && cp < 0x80) ||
                            (utf8Expected_ == 3 && cp < 0x800) ||
                            (utf8Expected_ == 4 && cp < 0x10000);
            if (overlong || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) {
                invalidate();
                return false;
            }
            utf8Buf_.clear();
            utf8Expected_ = 0;
            if (!consumeCodePoint(cp)) return false;
        }
    }
    return validPrefix();
}

bool JsonGrammarState::finish() {
    if (!validPrefix()) return false;
    if (state_ == State::Number) finalizeNumber();
    if (!utf8Buf_.empty()) { invalidate(); return false; }
    return complete();
}

std::vector<uint8_t> JsonGrammarState::maskTokens(const std::vector<std::string>& tokenBytes) const {
    std::vector<uint8_t> mask;
    mask.reserve(tokenBytes.size());
    for (const std::string& tok : tokenBytes) {
        JsonGrammarState probe = *this;
        mask.push_back(probe.consume(tok) ? 1 : 0);
    }
    return mask;
}

void JsonGrammarState::applyMask(const std::vector<uint8_t>& mask, std::vector<float>& logits,
                                 float negInf) const {
    for (size_t i = 0; i < logits.size(); ++i) {
        if (i >= mask.size() || mask[i] == 0) logits[i] = negInf;
    }
}

void JsonGrammarState::constrainLogits(const std::vector<std::string>& tokenBytes,
                                       std::vector<float>& logits, float negInf) const {
    applyMask(maskTokens(tokenBytes), logits, negInf);
}

bool JsonGrammarState::isValidJson(const std::string& text) {
    JsonGrammarState g;
    return g.consume(text) && g.finish();
}

bool JsonGrammarState::isValidJsonObject(const std::string& text) {
    JsonGrammarState g;
    g.resetObject();
    return g.consume(text) && g.finish();
}

} // namespace xbox::llm::sampler
