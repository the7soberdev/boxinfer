// Print exact GGUF BPE token IDs for the two directive parity prompts.
// Build: g++ -std=c++17 -O2 -I src tools/parity/dump_prompt_ids.cpp \
//          src/model/gguf.cpp src/tokenizer/bpe_tokenizer.cpp -o dump_prompt_ids
#include "src/model/gguf.h"
#include "src/tokenizer/bpe_tokenizer.h"
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const char* gguf = argc > 1 ? argv[1]
        : "/tmp/opencode/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf";
    std::string err;
    xllm::GgufFile f;
    if (!f.Open(gguf, err)) { fprintf(stderr, "open: %s\n", err.c_str()); return 2; }
    xllm::BpeTokenizer tok;
    if (!tok.Load(f, err)) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 2; }
    const char* prompts[] = {
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
        "<|im_start|>user\nWrite a short paragraph about the ocean at dawn.<|im_end|>\n<|im_start|>assistant\n",
        "The capital of France is"
    };
    for (const char* p : prompts) {
        std::vector<int32_t> ids = tok.Encode(p);
        printf("PROMPT %s\nIDS", p);
        for (int32_t id : ids) printf(" %d", id);
        printf("\nN %zu\n", ids.size());
    }
    return 0;
}
