#include "bpe_tokenizer.h"
#include <algorithm>
#include <cstring>

namespace xllm {
namespace {

// GPT-2 byte encoder table (byte value -> unicode code point).
std::vector<int> BuildByteToUnicode() {
    std::vector<int> t(256); int n = 0;
    for (int b = 0; b < 256; ++b) {
        if ((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) t[b] = b;
        else t[b] = 0x100 + n++;
    }
    return t;
}

void AppendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    }
}

uint32_t NextCodePoint(const std::string& s, size_t& i) {
    uint8_t c = (uint8_t)s[i++];
    if (c < 0x80) return c;
    auto take = [&]() -> uint32_t { return (uint8_t)s[i++]; };
    if ((c & 0xE0) == 0xC0 && i < s.size()) {
        uint32_t c1 = take(); return ((c & 0x1F) << 6) | (c1 & 0x3F);
    }
    if ((c & 0xF0) == 0xE0 && i + 1 < s.size()) {
        uint32_t c1 = take(), c2 = take();
        return ((c & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
    }
    if ((c & 0xF8) == 0xF0 && i + 2 < s.size()) {
        uint32_t c1 = take(), c2 = take(), c3 = take();
        return ((c & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
    }
    return c;
}

int DecodeCodePoint(uint32_t cp, const std::vector<int>& b2u) {
    for (int b = 0; b < 256; ++b) if (b2u[b] == (int)cp) return b;
    return -1;
}

} // namespace

std::string BytesToMapped(const std::string& bytes) {
    static const std::vector<int> t = BuildByteToUnicode();
    std::string out; out.reserve(bytes.size() * 2);
    for (unsigned char b : bytes) AppendUtf8(out, (uint32_t)t[b]);
    return out;
}

std::string MappedToBytes(const std::string& mapped) {
    static const std::vector<int> t = BuildByteToUnicode();
    std::string out; size_t i = 0;
    while (i < mapped.size()) {
        uint32_t cp = NextCodePoint(mapped, i);
        int b = DecodeCodePoint(cp, t);
        if (b >= 0) out += (char)b;
    }
    return out;
}

bool BpeTokenizer::Load(const GgufFile& f, std::string& err) {
    tokens_.clear(); types_.clear(); mergeRank_.clear(); merges_.clear(); specials_.clear();
    if (!f.GetStringArray("tokenizer.ggml.tokens", tokens_) || tokens_.empty()) {
        err = "missing tokenizer.ggml.tokens"; return false;
    }
    std::string model; f.GetString("tokenizer.ggml.model", model);
    if (model != "gpt2") { err = "only gpt2 BPE tokenizer supported (got " + model + ")"; return false; }

    std::vector<int64_t> tt;
    if (f.GetIntArray("tokenizer.ggml.token_type", tt) && tt.size() == tokens_.size()) {
        types_.resize(tt.size());
        for (size_t i = 0; i < tt.size(); ++i) types_[i] = (int32_t)tt[i];
    } else {
        types_.assign(tokens_.size(), 1);
    }

    tokenToId_.clear();
    for (size_t i = 0; i < tokens_.size(); ++i) tokenToId_[tokens_[i]] = (int32_t)i;

    std::vector<std::string> mg;
    if (!f.GetStringArray("tokenizer.ggml.merges", mg)) { err = "missing tokenizer.ggml.merges"; return false; }
    merges_.reserve(mg.size());
    for (uint32_t rank = 0; rank < mg.size(); ++rank) {
        size_t sp = mg[rank].find(' ');
        if (sp == std::string::npos) continue;
        std::string a = mg[rank].substr(0, sp), b = mg[rank].substr(sp + 1);
        merges_.push_back({ a, b });
        mergeRank_[mg[rank]] = rank;
    }

    // Special tokens: token_type != 1 (normal/byte). Keep longest-first for scanning.
    for (size_t i = 0; i < tokens_.size(); ++i) {
        if (types_[i] != 1 && !tokens_[i].empty()) specials_.push_back(tokens_[i]);
    }
    std::sort(specials_.begin(), specials_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    im_start_ = tokenToId_.count("<|im_start|>") ? tokenToId_["<|im_start|>"] : -1;
    im_end_ = tokenToId_.count("<|im_end|>") ? tokenToId_["<|im_end|>"] : -1;
    think_start_ = tokenToId_.count("<think>") ? tokenToId_["<think>"] : -1;
    think_end_ = tokenToId_.count("</think>") ? tokenToId_["</think>"] : -1;
    if (im_start_ < 0 || im_end_ < 0) { err = "missing chat special tokens"; return false; }
    return true;
}

std::vector<int32_t> BpeTokenizer::EncodeChunk(const std::string& mapped) const {
    // Split mapped UTF-8 into codepoint strings; each must be a 1-char vocab token.
    std::vector<std::string> cur;
    size_t i = 0;
    while (i < mapped.size()) {
        size_t start = i; NextCodePoint(mapped, i);
        cur.push_back(mapped.substr(start, i - start));
    }
    for (;;) {
        int bestRank = -1; std::string bestPair;
        for (size_t p = 0; p + 1 < cur.size(); ++p) {
            std::string pair = cur[p] + " " + cur[p + 1];
            auto it = mergeRank_.find(pair);
            if (it == mergeRank_.end()) continue;
            if (bestRank < 0 || it->second < (uint32_t)bestRank) {
                bestRank = (int)it->second; bestPair = pair;
            }
        }
        if (bestRank < 0) break;
        // Merge all non-overlapping occurrences of the best pair.
        std::vector<std::string> next; next.reserve(cur.size());
        for (size_t p = 0; p < cur.size();) {
            if (p + 1 < cur.size() && cur[p] + " " + cur[p + 1] == bestPair) {
                next.push_back(cur[p] + cur[p + 1]); p += 2;
            } else next.push_back(cur[p++]);
        }
        cur.swap(next);
    }
    std::vector<int32_t> ids; ids.reserve(cur.size());
    for (const std::string& s : cur) {
        auto it = tokenToId_.find(s);
        if (it != tokenToId_.end()) ids.push_back(it->second);
        else ids.push_back(0); // should never happen with a complete byte alphabet
    }
    return ids;
}

std::vector<int32_t> BpeTokenizer::Encode(const std::string& text, const TokenizeOptions& opt) const {
    std::vector<int32_t> out;
    if (opt.addImStart && im_start_ >= 0) out.push_back(im_start_);

    // Scan for special token substrings; encode plain chunks with BPE.
    size_t pos = 0;
    while (pos < text.size()) {
        size_t hitPos = std::string::npos; const std::string* hit = nullptr;
        if (opt.allowSpecial) {
            for (const std::string& sp : specials_) {
                size_t at = text.find(sp, pos);
                if (at != std::string::npos && (hitPos == std::string::npos || at < hitPos)) { hitPos = at; hit = &sp; }
            }
        }
        if (!hit) {
            std::string chunk = text.substr(pos);
            std::vector<int32_t> ids = EncodeChunk(BytesToMapped(chunk));
            out.insert(out.end(), ids.begin(), ids.end());
            break;
        }
        if (hitPos > pos) {
            std::string chunk = text.substr(pos, hitPos - pos);
            std::vector<int32_t> ids = EncodeChunk(BytesToMapped(chunk));
            out.insert(out.end(), ids.begin(), ids.end());
        }
        auto it = tokenToId_.find(*hit);
        if (it != tokenToId_.end()) out.push_back(it->second);
        pos = hitPos + hit->size();
    }
    if (opt.addImEnd && im_end_ >= 0) out.push_back(im_end_);
    return out;
}

std::string BpeTokenizer::Decode(const int32_t* ids, size_t n, bool parseSpecial) const {
    std::string out; std::string mapped;
    auto flush = [&]() { if (!mapped.empty()) { out += MappedToBytes(mapped); mapped.clear(); } };
    for (size_t i = 0; i < n; ++i) {
        int32_t id = ids[i];
        if (id < 0 || (size_t)id >= tokens_.size()) continue;
        bool special = types_[(size_t)id] != 1;
        if (special && parseSpecial) { flush(); out += tokens_[(size_t)id]; }
        else mapped += tokens_[(size_t)id];
    }
    flush();
    return out;
}

std::vector<int32_t> BpeTokenizer::EncodeChat(const std::string& system, const std::string& user,
                                               bool enableThinking) const {
    // The OpenAI/chat HTTP layer already renders the full HF chat template
    // (BuildChatPrompt) and engine_bridge.cpp forwards that rendered string
    // here as `user`. Re-wrapping it adds a spurious empty system turn and a
    // nested assistant/think prefix; that prompt shape drives the degenerate
    // "****" output. If chat markup is already present, encode it verbatim.
    if (user.find("<|im_start|>") != std::string::npos)
        return Encode(user, TokenizeOptions());

    std::string prompt;
    prompt += "<|im_start|>system\n" + system + "<|im_end|>\n";
    prompt += "<|im_start|>user\n" + user + "<|im_end|>\n";
    prompt += "<|im_start|>assistant\n";
    if (enableThinking && think_start_ >= 0 && think_end_ >= 0)
        prompt += "<think>\n";
    return Encode(prompt, TokenizeOptions());
}

} // namespace xllm
