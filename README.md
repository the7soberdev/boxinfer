# BoxInfer (`boxinfer`)

**Native C++/D3D12 LLM inference engine for Xbox Series X Dev Mode + unified Apple Silicon MLX backend behind a single OpenAI-compatible HTTP API.**

Run **9B dense** models in VRAM at **`20.35 tok/s`** and stream **35B MoE (`16.15 GiB`)** models directly from Xbox NVMe inside a **`4.94 GiB` UWP RAM cap** — or run the identical API on macOS Apple Silicon via MLX (`LiquidAI/LFM3-1.7B-MLX-4bit` + `mlx-lm`).

---

## Measured Benchmarks (`v0.1.100.0`)

All numbers below are measured directly on retail Xbox Series X hardware in Dev Mode (verified via `tools/verify_slot_a.py` and `tools/verify_slot_b.py` against `llama.cpp` ground truth):

| Backend / Slot | Model | Format & Size | Speed (Measured) | Parity / Cache |
|---|---|---|---|---|
| **Xbox Series X — Slot A** | `Qwythos-9B-v2-Q3_K_S` (9B dense GDN+Attn) | `.gguf` (`4.48 GiB`, full GPU `HEAP_TYPE_DEFAULT`) | **`20.18–20.35 tok/s`** decode | Step-0 cosine **`0.9995`**, 1 fence/tok, `0` post-load disk reads |
| **Xbox Series X — Slot B** | `Accio-Lab_occamy-1.0-Q3_K_M` (35B MoE, 40L, 256E, 8+1 active) | `.xmoe` (`16.15 GiB`, 4096B-aligned NVMe streaming) | **`~6.0–6.3 tok/s`** prefill, **`~4.7–5.2 tok/s`** decode | Step-0 cosine **`0.9975`**, **`~61–68%`** LFU-Clock `ExpertCache` hit rate, lossless `cached_self` rollback |
| **macOS Apple Silicon — MLX** | `LiquidAI/LFM3-1.7B-MLX-4bit` + `mlx-lm` checkpoints | MLX unified memory (`mlx-vlm>=0.7.11` / `mlx-lm`) | Native Metal/MLX throughput | Identical `/health`, `/v1/models/*`, `/v1/chat/completions`, `PrefixCacheManager`, `draft_model` |

---

## Architecture Overview

```text
Clients (OpenCode, Brave Page Assist, PocketPal iOS, Agent Runners)
   │  OpenAI HTTP + SSE (:8080, CORS *)
   ├──────────────────────────────────────────┬──────────────────────────────────────────┐
   ▼                                          ▼                                          ▼
Xbox Series X D3D12 (src/)                 .xmoe NVMe Streamer                     macOS MLX (backends/mlx/)
├─ Single-fence compute graph              ├─ 4096-byte aligned expert blobs       ├─ mlx-vlm >= 0.7.11 (LFM3-1.7B)
├─ Wave64 HLSL (dot4add_i8packed)          ├─ 8-worker FILE_FLAG_NO_BUFFERING      ├─ mlx-lm + --draft-model spec
├─ 6/7-thread AVX2 DirectQ6K/Q8_0 lm_head  └─ GPU LFU-Clock ExpertCache (1184/186) └─ Shared PrefixCacheManager
└─ GraphStateSnapshot + cached_self rollback
```

Key design choices in `src/`:
- **`D3D12_HEAP_TYPE_DEFAULT` GPU Residency:** Dense Slot A weights live in GPU local memory (`~3.90 GiB` ceiling), driven by Wave64 HLSL kernels (`q3k_q8k.hlsl`, `q4k_q8k.hlsl`, `q5k_q8k.hlsl`, `q6k_q8k.hlsl`, `op_gdn.hlsl`, `op_moe.hlsl`) using `dot4add_i8packed` and a single command-list fence per token.
- **CPU AVX2/SSE `lm_head` (`src/lmhead/`):** `DirectQ6KHead` (6 threads) and `DirectQ8_0Head` (7 threads) compute vocab projections directly from packed quant blocks without blowing the DXGI budget.
- **`.xmoe` v1 Format (`src/model/xmoe.{h,cpp}`, `tools/pack_xmoe.py`):** 4096-byte aligned expert storage with `10,240 × 24 B` lookup table, embedded GGUF metadata, 8-worker unbuffered NVMe I/O (`ExpertIoPool`), and two-class GPU `ExpertCache` so 16.15 GiB MoE models stream smoothly inside the 4.94 GiB UWP limit.
- **Prompt Boundary Snapshot & `<think>` Fast-Forward:** `CapturePromptState` snapshots KV + GDN recurrent state after prefill for prefix reuse, and non-JSON/real-time turns with `enable_thinking: false` automatically fast-forward empty `<think>\n\n</think>\n\n` blocks without emitting thinking tokens.

See [`docs/COMMUNITY-ARCHITECTURE.md`](docs/COMMUNITY-ARCHITECTURE.md) for the full HTTP, `/health`, and tool-calling specification.

---

## Quickstart

### 1. Xbox Series X (Dev Mode)

1. **Build the UWP package:** Open `src/Engine.sln` / `src/Engine.vcxproj` in Visual Studio 2022 (`x64` Release, Windows 10 SDK `10.0.26100.0`) or use `.github/workflows/build.yml`, and deploy the signed `.appx` via Xbox Device Portal (`https://<XBOX_IP>:11443`).
   - *Note:* `src/Package.appxmanifest` keeps its existing `<Identity>` so in-place Dev Mode updates preserve `LocalState\Models\`.
2. **Upload models** to `LocalState\Models\` (via Device Portal or resumable HTTP streaming):
   ```bash
   XBOX_HOST=<XBOX_IP> bash tools/stream_model_to_xbox.sh
   ```
   For Slot B MoE models, pack `.gguf` to `.xmoe` first with `tools/pack_xmoe.py`.
3. **Verify health & run external verifiers:**
   ```bash
   curl -s http://<XBOX_IP>:8080/health | python3 -m json.tool
   python3 tools/verify_slot_a.py --host <XBOX_IP>
   python3 tools/verify_slot_b.py --host <XBOX_IP>
   ```

### 2. macOS Apple Silicon (MLX)

```bash
cd backends/mlx
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
MLX_MODEL=LiquidAI/LFM3-1.7B-MLX-4bit MLX_PORT=8080 ./start_mlx.sh
```

See [`backends/mlx/README_MAC.md`](backends/mlx/README_MAC.md) for `--draft-model` speculative decoding and `mlx-lm` options.

### 3. Connecting Clients

Both backends expose OpenAI-compatible endpoints on port `8080` with permissive CORS (`*`):

- **OpenCode:** Add a custom OpenAI-compatible provider with `baseURL: "http://<HOST_IP>:8080/v1"`, `apiKey: "local"`, and model ID `Qwythos-9B-v2-Q3_K_S`, `Accio-Lab_occamy-1.0-Q3_K_M`, or `LiquidAI/LFM3-1.7B-MLX-4bit`.
- **Brave Page Assist:** Add an OpenAI-compatible custom endpoint pointing to `http://<HOST_IP>:8080/v1`.
- **PocketPal AI (iOS):** Add a custom remote server at `http://<HOST_IP>:8080/v1` and select the active loaded model from `/v1/models`.

---

## Local Tests

```bash
make -C tests/lmhead lmhead
make -C tests/engine
make -C tests/model
bash tests/server/run_all.sh
python3 -m unittest tests/test_mlx_server.py tests/test_xmoe_pack.py -v
```

*(Optional: set `XMOE_TEST_PATH=/path/to/model.xmoe` to also run the live `.xmoe` file assertion in `tests/model/test_xmoe_loader.cpp`.)*

---

## License

MIT — see [`LICENSE`](LICENSE).
