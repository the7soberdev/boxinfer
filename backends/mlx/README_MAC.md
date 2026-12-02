# BoxInfer — macOS Apple Silicon MLX Backend (`LiquidAI/LFM3-1.7B-MLX-4bit`)

Unified Apple Silicon server exposing the **exact same OpenAI + telemetry HTTP contract** (`GET /health`, `GET /v1/models`, `POST /v1/models/{load,unload}`, `POST /v1/chat/completions`) as the BoxInfer Xbox Series X engine so OpenCode, Brave Page Assist, PocketPal iOS, and agent runners can target either machine seamlessly.

## 1. Setup on Apple Silicon (M1 / M2 / M3 / M4)

```bash
cd backends/mlx
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins **`mlx-vlm>=0.7.11`** for native support of **`LiquidAI/LFM3-1.7B-MLX-4bit`** (plus multimodal `image_url` payloads) and `mlx-lm` as a pure-text fallback for Qwen / Llama / LFM MLX checkpoints.

## 2. Launch the Server

```bash
chmod +x start_mlx.sh
./start_mlx.sh
```

Override defaults with environment variables or CLI flags:

```bash
MLX_MODEL=LiquidAI/LFM3-1.7B-MLX-4bit MLX_PORT=8080 ./start_mlx.sh
# Optional draft-model speculative decoding on mlx-lm text checkpoints:
python3 server.py --model Qwen/Qwen3-8B-MLX-4bit --draft-model Qwen/Qwen3-0.6B-MLX-4bit --spec-mode draft_model
```

Verify health telemetry:

```bash
curl -s http://127.0.0.1:8080/health | python3 -m json.tool
```

## 3. Connecting Clients

- **OpenCode / StealthCode:** Point provider `baseURL` to `http://<mac-lan-ip>:8080/v1` (`apiKey: "local"`, model id `LiquidAI/LFM3-1.7B-MLX-4bit`).
- **MinecraftAI (`ai_player.py`):** Point the LLM endpoint to `http://<mac-lan-ip>:8080` — `enable_thinking: false` / `/no_think` and OpenAI `tools` work identically to Xbox.
- **Brave Page Assist / iOS PocketPal AI:** Add custom OpenAI-compatible server `http://<mac-lan-ip>:8080/v1`.

## 4. Fine-Tuning with Agent Trajectories (`training_data/trajectories.jsonl`)

Recorded JSONL trajectories (`training_data/trajectories.jsonl`) can be converted directly into instruction/response pairs for `mlx_lm.lora` fine-tuning of `LFM3-1.7B`, `Qwythos-9B`, or `Occamy-35B` on Apple Silicon unified memory.
