// Minimal, dependency-free JSON value / parser / serializer.
// Used by the OpenAI-compatible server module; kept header-only so local
// g++ tests and the WinRT engine build can both consume it without a lib.
#pragma once

#include <cmath>
#include <cstdint>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xbox::llm::json {

struct Value;
using Object = std::map<std::string, Value>;
using Array = std::vector<Value>;

struct ParseError : std::runtime_error {
    size_t position = 0;
    ParseError(const std::string& msg, size_t pos) : std::runtime_error(msg), position(pos) {}
};

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    Array array;
    Object object;

    bool isNull()   const { return type == Type::Null; }
    bool isBool()   const { return type == Type::Bool; }
    bool isNumber() const { return type == Type::Number; }
    bool isString() const { return type == Type::String; }
    bool isArray()  const { return type == Type::Array; }
    bool isObject() const { return type == Type::Object; }

    const Value* find(const std::string& key) const {
        if (!isObject()) return nullptr;
        auto it = object.find(key);
        return it == object.end() ? nullptr : &it->second;
    }
    Value* find(const std::string& key) {
        if (!isObject()) return nullptr;
        auto it = object.find(key);
        return it == object.end() ? nullptr : &it->second;
    }
    std::string asString(const std::string& def = "") const { return isString() ? string : def; }
    double asNumber(double def = 0.0) const { return isNumber() ? number : def; }
    bool asBool(bool def = false) const { return isBool() ? boolean : def; }
};

class Parser {
public:
    explicit Parser(const std::string& text) : s_(text) {}

    Value parse() {
        skipWs();
        Value v = parseValue();
        skipWs();
        if (i_ != s_.size()) fail("trailing characters");
        return v;
    }

private:
    const std::string& s_;
    size_t i_ = 0;
    int depth_ = 0;

    [[noreturn]] void fail(const char* msg) const { throw ParseError(msg, i_); }

    void skipWs() {
        while (i_ < s_.size()) {
            char c = s_[i_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++i_;
            else break;
        }
    }

    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }

    Value parseValue() {
        if (i_ >= s_.size()) fail("unexpected end of input");
        char c = s_[i_];
        if (c == '{') return parseObject();
        if (c == '[') return parseArray();
        if (c == '"') { Value v; v.type = Value::Type::String; v.string = parseString(); return v; }
        if (c == 't') { expectLiteral("true");  Value v; v.type = Value::Type::Bool; v.boolean = true;  return v; }
        if (c == 'f') { expectLiteral("false"); Value v; v.type = Value::Type::Bool; v.boolean = false; return v; }
        if (c == 'n') { expectLiteral("null");  return Value(); }
        if (c == '-' || (c >= '0' && c <= '9')) return parseNumber();
        fail("invalid value");
    }

    void expectLiteral(const char* lit) {
        for (const char* p = lit; *p; ++p) {
            if (i_ >= s_.size() || s_[i_] != *p) fail("invalid literal");
            ++i_;
        }
    }

    static int hexVal(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    uint32_t parseHex4() {
        uint32_t r = 0;
        for (int k = 0; k < 4; ++k) {
            if (i_ >= s_.size()) fail("short unicode escape");
            int h = hexVal(s_[i_++]);
            if (h < 0) fail("bad unicode escape");
            r = (r << 4) | static_cast<uint32_t>(h);
        }
        return r;
    }

    static void appendUtf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7f) out += static_cast<char>(cp);
        else if (cp <= 0x7ff) {
            out += static_cast<char>(0xc0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        } else if (cp <= 0xffff) {
            out += static_cast<char>(0xe0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        } else {
            out += static_cast<char>(0xf0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3f));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        }
    }

    std::string parseString() {
        if (peek() != '"') fail("expected string");
        ++i_;
        std::string out;
        while (i_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[i_++]);
            if (c == '"') return out;
            if (c == '\\') {
                if (i_ >= s_.size()) fail("short escape");
                char e = s_[i_++];
                switch (e) {
                case '"':  out += '"'; break;
                case '\\': out += '\\'; break;
                case '/':  out += '/'; break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u': {
                    uint32_t cp = parseHex4();
                    if (cp >= 0xd800 && cp <= 0xdbff && i_ + 1 < s_.size() &&
                        s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                        size_t save = i_;
                        i_ += 2;
                        uint32_t lo = parseHex4();
                        if (lo >= 0xdc00 && lo <= 0xdfff)
                            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                        else i_ = save;
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default: fail("invalid escape");
                }
            } else {
                if (c < 0x20) fail("control character in string");
                out += static_cast<char>(c);
            }
        }
        fail("unterminated string");
    }

    Value parseNumber() {
        size_t start = i_;
        if (peek() == '-') ++i_;
        if (i_ >= s_.size()) fail("bad number");
        if (peek() == '0') {
            ++i_;
        } else if (peek() >= '1' && peek() <= '9') {
            while (i_ < s_.size() && peek() >= '0' && peek() <= '9') ++i_;
        } else fail("bad number");
        if (i_ < s_.size() && peek() == '.') {
            ++i_;
            if (i_ >= s_.size() || peek() < '0' || peek() > '9') fail("bad fraction");
            while (i_ < s_.size() && peek() >= '0' && peek() <= '9') ++i_;
        }
        if (i_ < s_.size() && (peek() == 'e' || peek() == 'E')) {
            ++i_;
            if (i_ < s_.size() && (peek() == '+' || peek() == '-')) ++i_;
            if (i_ >= s_.size() || peek() < '0' || peek() > '9') fail("bad exponent");
            while (i_ < s_.size() && peek() >= '0' && peek() <= '9') ++i_;
        }
        Value v;
        v.type = Value::Type::Number;
        try { v.number = std::stod(s_.substr(start, i_ - start)); }
        catch (...) { fail("number out of range"); }
        return v;
    }

    Value parseObject() {
        if (++depth_ > 128) fail("nesting too deep");
        ++i_; // '{'
        Value v;
        v.type = Value::Type::Object;
        skipWs();
        if (peek() == '}') { ++i_; --depth_; return v; }
        for (;;) {
            skipWs();
            if (peek() != '"') fail("expected object key");
            std::string key = parseString();
            skipWs();
            if (peek() != ':') fail("expected ':'");
            ++i_;
            skipWs();
            v.object[key] = parseValue();
            skipWs();
            if (peek() == ',') { ++i_; continue; }
            if (peek() == '}') { ++i_; --depth_; return v; }
            fail("expected ',' or '}'");
        }
    }

    Value parseArray() {
        if (++depth_ > 128) fail("nesting too deep");
        ++i_; // '['
        Value v;
        v.type = Value::Type::Array;
        skipWs();
        if (peek() == ']') { ++i_; --depth_; return v; }
        for (;;) {
            skipWs();
            v.array.push_back(parseValue());
            skipWs();
            if (peek() == ',') { ++i_; continue; }
            if (peek() == ']') { ++i_; --depth_; return v; }
            fail("expected ',' or ']'");
        }
    }
};

inline Value parse(const std::string& text) { return Parser(text).parse(); }

inline bool tryParse(const std::string& text, Value& out, std::string& err) {
    try { out = parse(text); return true; }
    catch (const std::exception& e) { err = e.what(); return false; }
}

inline std::string escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\b': o += "\\b"; break;
        case '\f': o += "\\f"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                static const char* hex = "0123456789abcdef";
                o += "\\u00";
                o += hex[(c >> 4) & 0xf];
                o += hex[c & 0xf];
            } else o += static_cast<char>(c);
        }
    }
    return o;
}

inline std::string numberToString(double d) {
    if (d == 0.0) return "0";
    if (std::isfinite(d) && d == std::floor(d) &&
        d >= -9.007199254740992e15 && d <= 9.007199254740992e15)
        return std::to_string(static_cast<long long>(d));
    std::ostringstream os;
    os.precision(9);
    os << d;
    return os.str();
}

inline std::string dump(const Value& v) {
    switch (v.type) {
    case Value::Type::Null:    return "null";
    case Value::Type::Bool:    return v.boolean ? "true" : "false";
    case Value::Type::Number:  return numberToString(v.number);
    case Value::Type::String:  return "\"" + escape(v.string) + "\"";
    case Value::Type::Array: {
        std::string o = "[";
        bool first = true;
        for (const auto& e : v.array) {
            if (!first) o += ',';
            first = false;
            o += dump(e);
        }
        o += ']';
        return o;
    }
    case Value::Type::Object: {
        std::string o = "{";
        bool first = true;
        for (const auto& kv : v.object) {
            if (!first) o += ',';
            first = false;
            o += '"' + escape(kv.first) + "\":" + dump(kv.second);
        }
        o += '}';
        return o;
    }
    }
    return "null";
}

} // namespace xbox::llm::json
