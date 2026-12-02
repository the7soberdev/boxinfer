// BPE tokenizer tests. Ground-truth IDs derived from the model's own GGUF
// metadata (tokenizer.ggml.tokens / merges / token_type) using tools/parity
// reference method; see tools/parity/README.md.
#include "../../src/tokenizer/bpe_tokenizer.h"
#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } else { ++g_fail; \
    fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

static void ExpectEncode(const xllm::BpeTokenizer& tok, const std::string& text,
                         const std::vector<int32_t>& want) {
    std::vector<int32_t> got = tok.Encode(text);
    if (got != want) {
        ++g_fail;
        fprintf(stderr, "FAIL encode %s:\n  got :", text.c_str());
        for (int32_t x : got) fprintf(stderr, " %d", x);
        fprintf(stderr, "\n  want:");
        for (int32_t x : want) fprintf(stderr, " %d", x);
        fprintf(stderr, "\n");
    } else ++g_pass;
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "../../assets/Q3KS_head.bin";
    std::string err;
    xllm::GgufFile f;
    if (!f.Open(path, err)) { fprintf(stderr, "Open failed: %s\n", err.c_str()); return 2; }
    xllm::BpeTokenizer tok;
    if (!tok.Load(f, err)) { fprintf(stderr, "Tokenizer load failed: %s\n", err.c_str()); return 2; }
    CHECK(tok.vocabSize() == 248320, "vocab 248320");
    CHECK(tok.imStart() == 248045 && tok.imEnd() == 248046, "im_start/im_end IDs");
    CHECK(tok.thinkStart() == 248068 && tok.thinkEnd() == 248069, "think IDs");

    ExpectEncode(tok, "hello world", { 14556, 1814 });
    ExpectEncode(tok, "The quick brown fox", { 760, 3841, 13477, 37550 });
    ExpectEncode(tok, "Qwythos", { 48, 21845, 337, 428 });
    ExpectEncode(tok, "<|im_start|>user\nHi<|im_end|>", { 248045, 846, 198, 12675, 248046 });
    ExpectEncode(tok, "Hello, world! 123", { 9419, 11, 1814, 0, 220, 16, 17, 18 });
    ExpectEncode(tok, "\n\n", { 271 });
    ExpectEncode(tok, "  leading spaces", { 256, 20028, 12258 });
    ExpectEncode(tok, "def foo(x):\n    return x+1", { 727, 14785, 2007, 1590, 198, 257, 671, 830, 10, 16 });

    // Round-trip decode for each probe.
    const char* probes[] = {
        "hello world", "The quick brown fox", "Qwythos",
        "<|im_start|>user\nHi<|im_end|>", "Hello, world! 123", "\n\n",
        "  leading spaces", "def foo(x):\n    return x+1"
    };
    for (const char* p : probes) {
        std::vector<int32_t> ids = tok.Encode(p);
        std::string s = tok.Decode(ids, true);
        CHECK(s == p, (std::string("roundtrip: ") + p).c_str());
    }

    // Special tokens are recognized inside plain text without BPE merge.
    std::vector<int32_t> ids = tok.Encode("a<|im_start|>b");
    bool hasStart = false;
    for (int32_t id : ids) if (id == 248045) hasStart = true;
    CHECK(hasStart, "special token matched mid-text");

    // Chat template prompt structure.
    std::vector<int32_t> chat = tok.EncodeChat("sys", "hi", true);
    CHECK(chat.size() > 5 && chat.front() == 248045 && chat.back() != 248046,
          "EncodeChat begins with im_start and opens assistant/think");
    std::string chatText = tok.Decode(chat, true);
    CHECK(chatText.find("<|im_start|>assistant\n<think>\n") != std::string::npos,
          "chat prompt contains assistant think prefix");

    // Byte-level helpers.
    CHECK(xllm::MappedToBytes(xllm::BytesToMapped(std::string("A\x00\xff", 3))) == std::string("A\x00\xff", 3),
          "byte<->mapped roundtrip");
    CHECK(xllm::BytesToMapped(" ") == "\xc4\xa0", "space maps to U+0120 (Ġ)");

    printf("Tokenizer tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
