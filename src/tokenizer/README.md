# src/tokenizer — native GPT-2 BPE from GGUF metadata

`BpeTokenizer::Load(GgufFile)` reads `tokenizer.ggml.model/tokens/merges/token_type`
directly from the model GGUF — no HuggingFace tokenizer, no JSON config, no
network at runtime.

* `Encode(text, opts)` — byte-level BPE with GPT-2 byte↔unicode mapping,
  merge-rank greedy reduction, and literal special-token matching
  (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, ...).
* `Decode(ids, parseSpecial)` — maps bytes back to UTF-8.
* `EncodeChat(system, user, enableThinking)` — emits the Qwythos chat prefix
  through `<|im_start|>assistant\n<think>\n`.

Special IDs verified from the header: `<|im_start|>=248045`, `<|im_end|>=248046`,
`<|endoftext|>=248044` (PAD/EOS), `<think>=248068`, `</think>=248069`,
`<tool_call>=248058`, `</tool_call>=248059`, `<tool_response>=248066`,
`</tool_response>=248067`.

Expected encode IDs in `tests/model/test_tokenizer.cpp` were derived from the
GGUF metadata itself (see `tools/parity/README.md`); the test passes locally.

**Known limitation:** llama.cpp additionally applies a regex pre-tokenizer for
some `tokenizer.ggml.pre` values. This header declares `pre=qwen35` with
`model=gpt2`; our implementation matches the pure GPT-2 byte-BPE path and the
GGUF-derived ground truth above. HF parity for arbitrary text remains unverified
until an HF tokenizer ground-truth run is available.
