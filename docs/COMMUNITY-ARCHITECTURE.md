# BoxInfer — Multi-Backend Architecture (`boxinfer`)

This document defines the unified OpenAI-compatible HTTP + telemetry contract shared across both hardware backends in **BoxInfer**:

1. **Xbox Series X D3D12 Engine (`src/`, Windows/Xbox UWP):**
   - **Slot A (Dense Hybrid GDN+Attn):** `Qwythos-9B-v2-Q3_K_S.gguf` (`4.48 GiB`), full GPU `D3D12_HEAP_TYPE_DEFAULT` weights, single-fence compute graph (`~20.2 tok/s`), 6-thread AVX2 LUT `DirectQ6KHead`.
   - **Slot B (Sparse MoE Streaming):** `Accio-Lab_occamy-1.0-Q3_K_M.xmoe` (`16.15 GiB`, 40 layers, 256 experts, 8 active + 1 shared), GPU LFU-Clock `ExpertCache` fed by 8-worker synchronous `FILE_FLAG_NO_BUFFERING` NVMe `ExpertIoPool`, 7-thread AVX2 `DirectQ8_0Head`, and `cached_self` speculative decoding with GPU `graphSpecState` GDN+KV rollback.
2. **macOS Apple Silicon MLX Backend (`backends/mlx/`):**
   - **Primary Vision-Language / Edge Agent Model:** `LiquidAI/LFM3-1.7B-MLX-4bit` loaded via **`mlx-vlm>=0.7.11`** (`--model LiquidAI/LFM3-1.7B-MLX-4bit`), supporting unified-memory zero-copy weights, multimodal `image_url` turns, and fast text/JSON generation for laptops & Apple Silicon desktops.
   - **Text Fallback Runtime:** `mlx-lm` adapter (`--backend auto|vlm|lm`) for pure-text Qwen3.5 / LFM / Llama MLX quantizations, plus optional `--draft-model` speculative decoding.

---

## 1. Unified HTTP & OpenAI Contract

Both backends bind port `8080` (configurable) with permissive CORS (`Access-Control-Allow-Origin: *`, `OPTIONS` -> `200 OK`) so OpenCode, StealthCode, `MinecraftAI`, Brave Page Assist, and iOS PocketPal AI work identically against either backend without client changes.

### Endpoints

| Method & Path | Purpose | Notes |
|---|---|---|
| `GET /health` | Liveness, memory, throughput, prefix-cache telemetry | Non-blocking (`< 100 ms` even while generating) |
| `GET /v1/models` | OpenAI model list (`object: "list"`) | Exposes loaded/available local models |
| `GET /v1/models/info` | Extended active model metadata | Vocab, layers, backend capabilities |
| `POST /v1/models/load` | Load `{"model": "..."}` (and optional `draft_model`) | Unloads previous model cleanly first |
| `POST /v1/models/unload` | Free active model weights & prefix cache | Returns residual memory cleanly |
| `POST /v1/chat/completions` | OpenAI Chat Completions (`stream: true/false`) | Supports `tools`, `seed`, `spec_mode`, `enable_thinking` |

### `GET /health` Telemetry Schema

Every backend emits these top-level keys:

```json
{
  "status": "ok | busy | no_model",
  "state": "ready | generating | loading | no_model",
  "model": "Accio-Lab_occamy-1.0-Q3_K_M",
  "backend": "d3d12 | mlx",
  "decode_tok_s": 20.18,
  "prefill_tok_s": 42.5,
  "prefix_cache": {
    "lookups": 3,
    "hits": 2,
    "misses": 1,
    "tokens_saved": 564,
    "hit_rate": 0.666667
  },
  "spec_mode": "off | cached_self | draft_model",
  "mem_bytes": 5060550656
}
```

Xbox builds additionally populate `dxgi_local_bytes`, `dxgi_budget_bytes`, `app_memory_usage_bytes`, `fenceWaitsPerToken`, `commandListsPerToken`, `nvme_mbs`, `cache_hit_pct`, `missed_mb_per_token`, and `step_timing`.

---

## 2. Prefix Caching, `<think>` Suppression & Tool Calls

1. **Prefix KV / Boundary Caching:**
   - Xbox captures a single GPU recurrent+KV boundary snapshot (`GraphStateSnapshot`) at the exact end of prompt prefill (`CapturePromptState`) and restores it whenever the next turn starts with a matching token prefix (`turn 3` < `turn 1` latency).
   - MLX tracks tokenized/rendered prompt prefixes in `PrefixCacheManager` and passes reusable `prompt_cache` KV tensors into `mlx_lm`/`mlx_vlm`, recording exact `lookups`, `hits`, `misses`, `tokens_saved`, and `hit_rate`.
2. **Real-Time Thinking Suppression:**
   - For latency-sensitive agent loops (e.g. Mineflayer bot turns), requests passing `"enable_thinking": false` or `"/no_think"` suppress reasoning monologues (`<think>\n\n</think>\n\n` prefill fast-forward on Xbox; chat-template flag + `<think>...</think>` stripping on MLX) so compact JSON actions return directly.
3. **Structured JSON & Tool Calling (`tools`):**
   - Requests including OpenAI `tools` enforce/extract valid JSON objects and populate `choices[0].message.tool_calls` (with `finish_reason: "tool_calls"`).
4. **Parity & Determinism:**
   - Passing `"seed": 0`, `"temperature": 0.0`, and `"spec_mode": "off | cached_self | draft_model"` emits top-level `"token_ids": [...]` (and in the final SSE `usage` chunk before `data: [DONE]\n\n`) so automated verifiers check exact token-ID parity.

---

## 3. Agent Trajectory Dataset & Fine-Tuning Flow

Compatible agent runners (e.g. Mineflayer bots) can record opt-in multi-turn observations, candidate skills, valid JSON actions, and execution feedback to `training_data/trajectories.jsonl` (`{"ts", "slot", "model", "prompt_messages", "response", "action", "outcome", "ok"}`).

See [`backends/mlx/README_MAC.md`](../backends/mlx/README_MAC.md) for running `mlx_lm.lora` fine-tuning workflows targeting `Qwythos-9B`, `Occamy-35B`, or `LFM3-1.7B`.
