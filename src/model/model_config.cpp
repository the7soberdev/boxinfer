#include "model_config.h"
#include <cstring>

namespace xllm {

static bool Get(const GgufFile& f, const std::string& k, uint32_t& o) { return f.GetU32(k, o); }
static bool Get(const GgufFile& f, const std::string& k, float& o) { return f.GetF32(k, o); }

static int32_t FindToken(const std::vector<std::string>& toks, const char* s) {
    for (size_t i = 0; i < toks.size(); ++i) if (toks[i] == s) return (int32_t)i;
    return -1;
}

bool ModelConfig::FromGguf(const GgufFile& f, ModelConfig& c, std::string& err) {
    c = ModelConfig();
    std::string arch;
    if (!f.GetString("general.architecture", arch)) { err = "missing general.architecture"; return false; }
    if (arch != "qwen35" && arch != "qwen35moe") { err = "unsupported architecture: " + arch; return false; }
    c.arch = arch;
    c.isMoe = (arch == "qwen35moe");
    const std::string p = arch + ".";

    if (!Get(f, p + "block_count", c.block_count_all)) { err = "missing block_count"; return false; }
    f.GetU32(p + "nextn_predict_layers", c.nextn_predict_layers);
    if (!Get(f, p + "embedding_length", c.n_embd)) { err = "missing embedding_length"; return false; }
    if (!c.isMoe) {
        if (!Get(f, p + "feed_forward_length", c.n_ff)) { err = "missing feed_forward_length"; return false; }
    } else {
        Get(f, p + "expert_count", c.n_expert);
        Get(f, p + "expert_used_count", c.n_expert_used);
        Get(f, p + "expert_feed_forward_length", c.n_ff_exp);
        Get(f, p + "expert_shared_feed_forward_length", c.n_ff_shexp);
        Get(f, p + "expert_weights_scale", c.expert_weights_scale);
        if (const GgufValue* wnv = f.Meta(p + "expert_weights_norm"); wnv && wnv->kind == GgufValue::BOOL)
            c.expert_weights_norm = wnv->b;
        else
            c.expert_weights_norm = true; // qwen35moe.cpp unconditionally passes norm_w=true
        if (!Get(f, p + "feed_forward_length", c.n_ff))
            c.n_ff = c.n_ff_shexp ? c.n_ff_shexp : c.n_ff_exp;
    }
    if (!Get(f, p + "attention.head_count", c.n_head)) { err = "missing head_count"; return false; }
    if (!Get(f, p + "attention.head_count_kv", c.n_head_kv)) { err = "missing head_count_kv"; return false; }
    f.GetU32(p + "attention.key_length", c.head_k_dim);
    f.GetU32(p + "attention.value_length", c.head_v_dim);
    if (!c.head_k_dim && c.n_head) c.head_k_dim = c.n_embd / c.n_head;
    if (!c.head_v_dim) c.head_v_dim = c.head_k_dim;
    f.GetU32(p + "rope.dimension_count", c.rope_dim);
    if (!c.rope_dim) c.rope_dim = 64;
    f.GetU32(p + "full_attention_interval", c.full_attn_interval);
    if (!c.full_attn_interval) c.full_attn_interval = 4;
    Get(f, p + "rope.freq_base", c.rope_freq_base);
    Get(f, p + "rope.scaling.factor", c.rope_scale);
    uint32_t orig = 0;
    if (Get(f, p + "rope.scaling.original_context_length", orig)) c.rope_orig_ctx = orig;
    Get(f, p + "attention.layer_norm_rms_epsilon", c.norm_eps);
    if (c.norm_eps <= 0) c.norm_eps = 1e-6f;

    Get(f, p + "ssm.conv_kernel", c.conv_kernel);
    Get(f, p + "ssm.inner_size", c.ssm_inner);
    Get(f, p + "ssm.state_size", c.ssm_state);
    Get(f, p + "ssm.time_step_rank", c.ssm_dt_rank);
    Get(f, p + "ssm.group_count", c.ssm_group);
    if (!c.ssm_state) c.ssm_state = 128;
    if (!c.ssm_inner) c.ssm_inner = c.n_embd;

    if (c.block_count_all <= c.nextn_predict_layers) { err = "bad layer count"; return false; }
    c.n_layer = c.block_count_all - c.nextn_predict_layers;
    if (c.n_layer == 0 || c.n_layer > 128) { err = "bad layer count"; return false; }

    const GgufValue* recV = f.Meta(p + "attention.recurrent_layers");
    if (recV && recV->kind == GgufValue::ARR_BOOL && recV->ab.size() >= c.n_layer) {
        c.recurrent_layers.assign(recV->ab.begin(), recV->ab.begin() + c.n_layer);
    } else {
        c.recurrent_layers.resize(c.n_layer);
        for (uint32_t il = 0; il < c.n_layer; ++il)
            c.recurrent_layers[il] = ((il + 1) % c.full_attn_interval) != 0;
    }

    if (!c.isMoe) {
        // Sanity-check the exact Slot A geometry.
        if (c.n_embd != 4096 || c.head_k_dim != 256 || c.n_head != 16 || c.n_head_kv != 4 ||
            c.ssm_state != 128 || c.ssm_group != 16 || c.ssm_dt_rank != 32 || c.conv_kernel != 4) {
            err = "model geometry mismatch with Qwythos-9B-v2 reference"; return false;
        }
    } else {
        if (c.n_embd == 0 || (c.n_embd % 256u) != 0 || c.head_k_dim == 0 || (c.head_k_dim % 32u) != 0 ||
            c.n_head == 0 || c.n_head_kv == 0 || c.n_head < c.n_head_kv || (c.n_head % c.n_head_kv) != 0 ||
            c.ssm_state == 0 || c.ssm_group == 0 || c.ssm_dt_rank == 0 || c.conv_kernel == 0 ||
            c.n_expert == 0 || c.n_expert_used == 0 || c.n_expert_used > c.n_expert ||
            c.n_ff_exp == 0) {
            err = "invalid qwen35moe geometry"; return false;
        }
    }

    const GgufTensor* emb = f.Find("token_embd.weight");
    if (!emb || emb->dims.size() < 2) { err = "missing token_embd.weight"; return false; }
    c.vocab = (uint32_t)emb->dims[1];

    // Tokenizer specials from token table.
    std::vector<std::string> toks;
    if (f.GetStringArray("tokenizer.ggml.tokens", toks)) {
        c.im_start = FindToken(toks, "<|im_start|>");
        c.im_end = FindToken(toks, "<|im_end|>");
        c.think_start = FindToken(toks, "<think>");
        c.think_end = FindToken(toks, "</think>");
        c.tool_call = FindToken(toks, "<tool_call>");
        c.tool_call_end = FindToken(toks, "</tool_call>");
        c.tool_response = FindToken(toks, "<tool_response>");
        c.tool_response_end = FindToken(toks, "</tool_response>");
    }
    int32_t t;
    if ((t = FindToken(toks, "<|endoftext|>")) >= 0) c.pad = t;
    const GgufValue* eosv = f.Meta("tokenizer.ggml.eos_token_id");
    if (eosv && (eosv->kind == GgufValue::U32 || eosv->kind == GgufValue::I32))
        c.eos = (int32_t)(eosv->kind == GgufValue::U32 ? eosv->u : eosv->i);
    const GgufValue* bosv = f.Meta("tokenizer.ggml.bos_token_id");
    if (bosv && (bosv->kind == GgufValue::U32 || bosv->kind == GgufValue::I32))
        c.bos = (int32_t)(bosv->kind == GgufValue::U32 ? bosv->u : bosv->i);
    return true;
}

} // namespace xllm
