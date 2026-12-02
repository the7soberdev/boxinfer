// llama.cpp b10964-compatible step-0 logits extractor.
// Loads the exact GGUF with --mmap --no-mlock semantics and -c 64 only;
// never maps/copies more than the model file (OS-backed mmap).
//
// Build (after building llama.cpp with -DLLAMA_UNITY_BUILD=OFF):
//   g++ -std=c++17 -O2 -I /tmp/opencode/llama.cpp/include \
//     tools/parity/llama_step0.cpp \
//     -L/tmp/opencode/llama.cpp/build/bin -lllama \
//     -Wl,-rpath,/tmp/opencode/llama.cpp/build/bin -o /tmp/opencode/parity/llama_step0
//
// Run:
//   /tmp/opencode/parity/llama_step0 MODEL.gguf PROMPT > logits.txt
// Output: one "logits[0, ID] = VALUE" line per vocab entry (matches the
// parser in tools/verify_slot_a.py), plus "TOKEN_IDS ..." on stderr.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: llama_step0 GGUF PROMPT\n"); return 2; }
    const char* path = argv[1];
    std::string prompt = argv[2];
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;  // --mmap, and NOT LLAMA_LOAD_MODE_MMAP_MLOCK
    mp.n_gpu_layers = 0;
    llama_model* model = llama_load_model_from_file(path, mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 3; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;           // -c 64
    cp.n_batch = 64;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    llama_context* ctx = llama_new_context_with_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 4; }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(4096);
    int n = llama_tokenize(vocab, prompt.data(), (int32_t)prompt.size(),
                           toks.data(), (int32_t)toks.size(),
                           false,  // no BOS (this GGUF has none)
                           true);  // parse <|im_start|> etc.
    if (n <= 0) { fprintf(stderr, "tokenize failed: %d\n", n); return 5; }
    fprintf(stderr, "TOKEN_IDS");
    for (int i = 0; i < n; ++i) fprintf(stderr, " %d", (int)toks[i]);
    fprintf(stderr, "\nN %d\n", n);

    // llama_batch_get_one() leaves logits/pos/seq_id NULL in this build;
    // allocate and fill explicitly so only the last token produces logits.
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n - 1) ? 1 : 0;
    }
    fprintf(stderr, "BEFORE_DECODE n=%d n_ctx=%d\n", n, llama_n_ctx(ctx));
    int dr = llama_decode(ctx, batch);
    fprintf(stderr, "AFTER_DECODE ret=%d\n", dr);
    if (dr != 0) { fprintf(stderr, "decode failed\n"); return 6; }
    llama_batch_free(batch);

    const int nv = llama_vocab_n_tokens(vocab);
    const float* logits = llama_get_logits_ith(ctx, -1);
    if (!logits) { fprintf(stderr, "no logits\n"); return 7; }
    for (int i = 0; i < nv; ++i) printf("logits[0, %d] = %.9g\n", i, logits[i]);

    llama_free(ctx);
    llama_free_model(model);
    llama_backend_free();
    return 0;
}
