// Model hyperparameters parsed from GGUF metadata (architectures: qwen35, qwen35moe).
#pragma once
#include "gguf.h"
#include <cstdint>
#include <string>
#include <vector>

namespace xllm {

struct ModelConfig {
    std::string arch;
    bool isMoe = false;
    uint32_t block_count_all = 0;   // block_count (includes MTP/nextn blocks)
    uint32_t nextn_predict_layers = 0;
    uint32_t n_layer = 0;           // real decoder layers = block_count - nextn
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;              // dense FFN dim or shared-expert FFN dim for MoE
    uint32_t n_head = 0;            // attention Q heads
    uint32_t n_head_kv = 0;         // attention KV heads (GQA)
    uint32_t head_k_dim = 0;        // attention head dim (key_length)
    uint32_t head_v_dim = 0;        // attention head dim (value_length)
    uint32_t rope_dim = 0;          // partial RoPE dimension (64)
    uint32_t full_attn_interval = 4;
    float rope_freq_base = 1000000.0f;
    float rope_scale = 1.0f;
    uint32_t rope_orig_ctx = 0;
    float norm_eps = 1e-6f;

    // Gated DeltaNet (recurrent) layer params.
    uint32_t conv_kernel = 4;
    uint32_t ssm_inner = 0;         // n_v_heads * head_dim (4096)
    uint32_t ssm_state = 128;       // head dim of recurrent state (128)
    uint32_t ssm_dt_rank = 0;       // n_v_heads (32)
    uint32_t ssm_group = 0;         // n_k_heads (16)
    uint32_t vocab = 0;

    // MoE (qwen35moe) layer params.
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_ff_shexp = 0;
    float expert_weights_scale = 0.0f;
    bool expert_weights_norm = true;
    std::vector<bool> recurrent_layers;

    // Tokenizer specials (IDs read from GGUF metadata).
    int32_t eos = -1, bos = -1, pad = -1, im_start = -1, im_end = -1;
    int32_t think_start = -1, think_end = -1, tool_call = -1, tool_call_end = -1;
    int32_t tool_response = -1, tool_response_end = -1;

    bool isRecurrent(int il) const {
        if (il >= 0 && (size_t)il < recurrent_layers.size()) return recurrent_layers[(size_t)il];
        return (il + 1) % full_attn_interval != 0;
    }

    uint32_t attnInnerDim() const { return n_head * head_k_dim; } // Slot A: 4096, Slot B: 4096
    uint32_t gdnKHeads() const { return ssm_group; }         // 16
    uint32_t gdnVHeads() const { return ssm_dt_rank; }        // 32
    uint32_t gdnHeadDim() const { return ssm_state; }         // 128
    uint32_t gdnKeyDim() const { return ssm_state * ssm_group; }   // 2048
    uint32_t gdnValueDim() const { return ssm_state * ssm_dt_rank; }// 4096

    static bool FromGguf(const GgufFile& f, ModelConfig& out, std::string& err);
};

} // namespace xllm
