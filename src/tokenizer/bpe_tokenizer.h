// GPT-2 byte-level BPE tokenizer built directly from GGUF metadata.
// No HuggingFace tokenizer dependency: vocabulary, merge ranks, token types and
// special-token IDs all come from the model's own GGUF (tokenizer.ggml.* keys).
#pragma once
#include "../model/gguf.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xllm {

struct TokenizeOptions {
    bool addImStart = false;   // prepend <|im_start|> id
    bool addImEnd = false;     // append <|im_end|> id
    bool allowSpecial = true;  // recognize <|im_start|> etc. inside text
};

class BpeTokenizer {
public:
    bool Load(const GgufFile& f, std::string& err);

    // Encode raw UTF-8 text to token IDs.
    std::vector<int32_t> Encode(const std::string& text,
                                const TokenizeOptions& opt = TokenizeOptions()) const;
    // Decode token IDs back to UTF-8 bytes. parseSpecial controls whether special
    // token strings are emitted literally (true) or skipped (false).
    std::string Decode(const int32_t* ids, size_t n, bool parseSpecial = true) const;
    std::string Decode(const std::vector<int32_t>& ids, bool parseSpecial = true) const {
        return Decode(ids.data(), ids.size(), parseSpecial);
    }

    size_t vocabSize() const { return tokens_.size(); }
    const std::vector<std::string>& tokens() const { return tokens_; }
    int32_t imStart() const { return im_start_; }
    int32_t imEnd() const { return im_end_; }
    int32_t thinkStart() const { return think_start_; }
    int32_t thinkEnd() const { return think_end_; }

    // Build HF-style chat prompt: <|im_start|>role\ncontent<|im_end|>\n...
    std::vector<int32_t> EncodeChat(const std::string& system, const std::string& user,
                                    bool enableThinking = true) const;

private:
    std::vector<std::string> tokens_;
    std::vector<int32_t> types_;
    std::unordered_map<std::string, int32_t> tokenToId_;
    std::unordered_map<std::string, uint32_t> mergeRank_; // "A B" -> rank
    std::vector<std::pair<std::string, std::string>> merges_;
    std::vector<std::string> specials_; // longest-first scan list
    int32_t im_start_ = -1, im_end_ = -1, think_start_ = -1, think_end_ = -1;

    std::vector<int32_t> EncodeChunk(const std::string& mapped) const;
};

// GPT-2 byte <-> unicode helpers (exported for tests).
std::string BytesToMapped(const std::string& utf8);
std::string MappedToBytes(const std::string& mapped);

} // namespace xllm
