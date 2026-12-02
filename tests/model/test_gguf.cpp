// GGUF parser / model config / arena planner unit tests.
// Run: g++ -std=c++17 -O2 -Isrc/model tests/model/test_gguf.cpp \
//        src/model/gguf.cpp src/model/model_config.cpp src/model/gguf_arena.cpp -o /tmp/test_gguf
#include "../../src/model/gguf.h"
#include "../../src/model/model_config.h"
#include "../../src/model/gguf_arena.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <set>

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, msg) do { if (cond) { ++g_pass; } else { ++g_fail; \
    fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } } while (0)

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "../../assets/Q3KS_head.bin";
    std::string err;
    xllm::GgufFile f;
    if (!f.Open(path, err)) { fprintf(stderr, "Open failed: %s\n", err.c_str()); return 2; }

    CHECK(f.version() == 3, "GGUF version 3");
    CHECK(f.tensors().size() == 442, "tensor count 442");
    CHECK(f.headerEnd() == 10969602, "header_end 10969602");
    CHECK(f.dataStart() == 10969632, "data_start 32-byte aligned");

    xllm::ModelConfig c;
    if (!xllm::ModelConfig::FromGguf(f, c, err)) { fprintf(stderr, "Config failed: %s\n", err.c_str()); return 2; }
    CHECK(c.arch == "qwen35", "architecture qwen35");
    CHECK(c.block_count_all == 33, "block_count 33");
    CHECK(c.nextn_predict_layers == 1, "nextn 1");
    CHECK(c.n_layer == 32, "real layers 32");
    CHECK(c.n_embd == 4096 && c.n_ff == 12288, "embd/ff dims");
    CHECK(c.n_head == 16 && c.n_head_kv == 4, "attention heads 16/4");
    CHECK(c.head_k_dim == 256 && c.head_v_dim == 256, "attention head dim 256");
    CHECK(c.rope_dim == 64, "partial RoPE 64 dims");
    CHECK(c.conv_kernel == 4 && c.ssm_group == 16 && c.ssm_dt_rank == 32 && c.ssm_state == 128,
          "GDN geometry 4/16/32/128");
    CHECK(c.vocab == 248320, "vocab 248320");
    CHECK(std::fabs(c.norm_eps - 1e-6f) < 1e-12f, "norm eps 1e-6");
    CHECK(c.im_start == 248045 && c.im_end == 248046, "chat special IDs");
    CHECK(c.think_start == 248068 && c.think_end == 248069, "think special IDs");
    CHECK(c.tool_call == 248058 && c.tool_call_end == 248059, "tool_call special IDs");
    CHECK(c.tool_response == 248066 && c.tool_response_end == 248067, "tool_response special IDs");
    CHECK(c.isRecurrent(0) && c.isRecurrent(2) && !c.isRecurrent(3) && !c.isRecurrent(31),
          "GDN/attention layer split (3,7,...,31 attention)");

    // Tensor index: exact known tensor.
    const xllm::GgufTensor* emb = f.Find("token_embd.weight");
    CHECK(emb != nullptr, "token_embd.weight present");
    if (emb) {
        CHECK(emb->dims.size() == 2 && emb->dims[0] == 4096 && emb->dims[1] == 248320, "emb dims");
        // llama.cpp b10964 type IDs: 11 == Q3_K (verified from ggml.h), 1760 B/row.
        CHECK(xllm::GgufTypeName(emb->type) == std::string("Q3_K"), "token_embd is Q3_K in b10964 IDs");
        CHECK(emb->nbytes == 437043200ull, "emb nbytes 437043200");
    }
    const xllm::GgufTensor* out = f.Find("output.weight");
    CHECK(out != nullptr, "output.weight present");
    // Runtime parity fix: output.weight is a DISTINCT Q6_K tensor starting at
    // offset 0 (first tensor in the data section), NOT a tied Q3_K alias.
    CHECK(out && out->type == xllm::GgufType::Q6_K, "output.weight is Q6_K");
    CHECK(out && out->dims.size() == 2 && out->dims[0] == 4096 && out->dims[1] == 248320,
          "output.weight dims 4096 x 248320");
    CHECK(out && out->nbytes == 834355200ull, "output.weight nbytes 834355200 (3360 B/row)");
    CHECK(emb && out && emb->offset != out->offset, "output.weight distinct from token_embd");
    CHECK(xllm::GgufTypeName(xllm::GgufType::Q3_K) == std::string("Q3_K"), "Q3_K name");
    CHECK(xllm::GgufBlockBytes(xllm::GgufType::Q5_K) == 176, "Q5_K block bytes");
    CHECK(xllm::GgufBlockBytes(xllm::GgufType::Q3_K) == 110, "Q3_K block bytes");
    CHECK(xllm::GgufBlockBytes(xllm::GgufType::Q8_0) == 34, "Q8_0 block bytes");

    // Arena plan: strictly exclude blk.32.* and *.nextn.*.
    xllm::ArenaPlan plan;
    if (!xllm::StaticArena::BuildPlan(f, c, plan, err)) { fprintf(stderr, "Plan failed: %s\n", err.c_str()); return 2; }
    CHECK(plan.cpuBytes >= 834355200ull && plan.cpuBytes < 834355200ull + 65536ull,
          "CPU arena holds only Q6_K output.weight (834355200 B + alignment)");
    CHECK(plan.gpuBytes > 3ull * 1024 * 1024 * 1024, "GPU arena > 3 GiB");
    bool tokenInGpu = false, outInCpu = false;
    for (const auto& e : plan.entries) {
        if (e.name == "token_embd.weight" && e.target == xllm::Placement::GPU_DEFAULT) tokenInGpu = true;
        if (e.name == "output.weight" && e.target == xllm::Placement::CPU_RAM &&
            e.type == xllm::GgufType::Q6_K && e.size == 834355200ull && e.arenaOffset == 0) outInCpu = true;
    }
    CHECK(tokenInGpu, "token embedding resident in GPU-addressable heap");
    CHECK(outInCpu, "output.weight Q6_K resident in CPU_RAM only (no GPU duplicate)");
    CHECK(plan.skippedTensors > 0, "MTP tensors skipped");
    CHECK(plan.lmHeadName == "output.weight", "lm_head descriptor exposed");
    CHECK(plan.lmHeadType == xllm::GgufType::Q6_K && plan.lmHeadBytes == 834355200ull,
          "lm_head descriptor type/size");
    CHECK(!plan.lmHeadTiedToEmbedding, "lm_head is distinct (not tied)");
    bool bad = false;
    std::set<int> layers;
    for (const auto& e : plan.entries) {
        if (e.name.find("blk.32") != std::string::npos) bad = true;
        if (e.name.find(".nextn.") != std::string::npos) bad = true;
        if (e.layer >= 0) layers.insert(e.layer);
    }
    CHECK(!bad, "no blk.32/nextn tensors in plan");
    CHECK(layers.size() == 32, "exactly 32 layers in plan");

    printf("GGUF tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
