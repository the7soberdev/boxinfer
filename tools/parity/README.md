# Parity harness — Qwythos-9B-v2 GGUF

## STATUS: BLOCKED (not measured — do not claim parity)

Step-0 top-5 token IDs / logits for the exact GGUF have **not** been captured.
No parity claim is made. Evidence collected 2026-11-24:

| Requirement | Observed |
|---|---|
| Exact GGUF on disk | **absent**. Only the 16 MiB header exists at `/tmp/opencode/gguf/Q3KS_head.bin` (also `assets/Q3KS_head.bin`). `find / -name '*.gguf'` returned nothing. |
| Disk headroom | `df -h /` → 4.9 GB free. The model is 4.81 GB; downloading it would leave <100 MB for llama.cpp/build — refused by disk-caution rule. |
| Download from HuggingFace | `curl -sIL https://huggingface.co/bartowski/empero-ai_Qwythos-9B-v2-Q3_K_S/resolve/main/...gguf` → **HTTP/2 401, `x-error-message: Invalid username or password.`** (gated/removed repo). |
| llama-cpp-python | `import llama_cpp` → `ModuleNotFoundError`. |
| Local llama.cpp runtime | `ollama` + `/usr/local/lib/ollama/libllama.so` exist, but only qwen2.5-3b / qwen3-4b blobs are cached — wrong model. |
| llama.cpp source (reference only) | `/tmp/opencode/ggml/{llama-model.cpp,llama-graph.cpp,qwen35.cpp,ggml.h,ggml-quants.c}` — used to derive the forward-pass math, not to run the model. |

## Ground truth that *was* obtained (from GGUF metadata, not a forward run)

Tokenizer expected IDs in `tests/model/test_tokenizer.cpp` were derived directly
from `tokenizer.ggml.*` in the header using the byte-level BPE algorithm
(`/tmp/opencode/gguf/bpe_ref.py`). These are verified by the local unit test:

```
'hello world'                        -> [14556, 1814]
'The quick brown fox'                -> [760, 3841, 13477, 37550]
'Qwythos'                            -> [48, 21845, 337, 428]
'<|im_start|>user\nHi<|im_end|>'     -> [248045, 846, 198, 12675, 248046]
'Hello, world! 123'                  -> [9419, 11, 1814, 0, 220, 16, 17, 18]
'\n\n'                               -> [271]
'  leading spaces'                   -> [256, 20028, 12258]
'def foo(x):\n    return x+1'        -> [727, 14785, 2007, 1590, 198, 257, 671, 830, 10, 16]
```
Specials: `<|im_start|>=248045`, `<|im_end|>=248046`, `<think>=248068`,
`</think>=248069`, `<tool_call>=248058`, `<|endoftext|>/PAD=248044`.

## IMPORTANT model-file discrepancy (verified from the header)

The task brief describes **Q3_K_S** with a 437 MB Q3_K `token_embd.weight`.
The header actually present contains:

* `general.file_type = 11` (= `MOSTLY_Q3_K_S` in llama.cpp enums) and filename `Q3KS_head.bin`, **but**
* actual tensor records: `token_embd.weight` is **Q5_K**, dims `[4096, 248320]`, **699,269,120 bytes**;
* dominant quant types: Q5_K (161 tensors), Q8_K (24), F32 (232), Q2_K (12), Q4_0 (8), IQ2_XXS (5);
* `output.weight` is IQ2_XXS and has **offset 0** (tied/duplicated alias).

The loader therefore reads quant types from **tensor records**, never from
`general.file_type` or the filename. All 32 layer weights in this file are
~5.12 GiB, not the ~3.264 GiB quoted for Q3_K_S.

## How to capture ground truth when weights become available

1. Obtain the GGUF into a disk with >= 12 GB free:
   ```bash
   curl -L --continue-at - -o /models/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf \
     'https://huggingface.co/bartowski/empero-ai_Qwythos-9B-v2-Q3_K_S/resolve/main/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf?download=true'
   ```
2. Build llama.cpp (a recent checkout with `qwen35` support — the local
   reference sources are in `/tmp/opencode/ggml/`):
   ```bash
   git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
   cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
   cmake --build /tmp/llama.cpp/build -j4 --target llama-cli
   ```
3. Capture fixed-prompt step-0 logits (no sampling, one token):
   ```bash
   /tmp/llama.cpp/build/bin/llama-cli \
     -m /models/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf \
     -p '<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n' \
     --no-warmup -n 1 --logits-all -c 512 --seed 0 \
     > /tmp/xllm-tests/llama_step0.txt
   ```
   (Alternatively `pip install llama-cpp-python` and use
   `model(..., n_ctx=512, logits_all=True).eval(tokens)`.)
4. Run `tools/parity/capture_ground_truth.sh` with `GGUF=... LLAMA_CLI=...` to
   record top-5 IDs+logits into `ground_truth.json`.
5. Feed the same token IDs into `Qwen35Forward::DecodeStep` with a
   weight provider that dequantizes the GGUF, and compare logits. **Only then**
   may the parent report parity.
