# Subagent 3 report — model / tokenizer / forward / parity

TASK: Build (1) GGUF-native Qwen3.5 BPE tokenizer, (2) GGUF static arena loader,
(3) exact 32-layer Qwen3.5 forward with one D3D12 submission per step,
(4) Linux parity harness. Own dirs only; no push / deploy / forbidden edits.

STATUS: PASS for components 1–3 (local tests); BLOCKED for component 4 (no exact
weights, no HF access, disk insufficient). No parity claim is made.

FILES (all inside owned dirs):
- src/model/{gguf.h,gguf.cpp,model_config.h,model_config.cpp,gguf_arena.h,gguf_arena.cpp,README.md}
- src/tokenizer/{bpe_tokenizer.h,bpe_tokenizer.cpp,README.md}
- src/forward/{math_ops.h,math_ops.cpp,qwen35_forward.h,qwen35_forward.cpp,README.md}
- tests/model/{test_gguf.cpp,test_tokenizer.cpp,test_forward.cpp,Makefile}
- tools/parity/{README.md,capture_ground_truth.sh,ground_truth.json,SUBAGENT3_REPORT.md}

APIs FOR PARENT:
- GgufFile::Open(path) / ModelConfig::FromGguf() / StaticArena::BuildPlan() /
  AllocateCpu() / CopyCpuTensors(); ILmHead::Dispatch for Subagent 2.
- BpeTokenizer::Load/Encode/Decode/EncodeChat.
- Qwen35Forward::DecodeStep(token,pos,seqLen,IComputeBackend,ILmHead,logits,IWeightProvider)
  with IComputeBackend as the D3D12 command-list contract (BeginFrame, one
  FenceBeforeLmHead, one Submit); DecodeResult.ok checks 24 GDN + 8 attn + fences.

TESTS (exact commands / numeric results):
- `make -C tests/model` → GGUF 37/37, Tokenizer 24/24, Forward 17/17 = 78 PASS.
- Header facts verified: 442 tensors, header_end 10969602, 33 blocks → 32 layers,
  vocab 248320, token_embd Q5_K 699269120 B, 0 blk.32/nextn tensors in plan.
- Tokenizer IDs derived from GGUF metadata; 8 encode vectors + 8 decode roundtrips PASS.
- Forward structural gate: 1 BeginFrame, 1 Fence, 1 Submit, 24 GDN, 8 attention.

LIMITATIONS:
- No measured logits parity (exact GGUF absent; HF HTTP 401; 4.9 GB free < 4.81 GB;
  no llama_cpp python; ollama has only wrong models). See tools/parity/README.md.
- Brief says Q3_K_S / 437 MB embedding; header says Q5_K / 699 MB despite file_type=11.
  Loader trusts tensor records. GPU arena is ~5.12 GiB for this file, not 3.264 GiB.
- Per-head QK RMSNorm + attention output gate still host-side; YaRN beta corrections
  not applied. Bit-exact llama.cpp agreement is NOT claimed.

NEXT: When exact weights + >=12 GB disk are available, run tools/parity/
capture_ground_truth.sh, then compare Qwen35Forward logits and finish YaRN/norm
backend parity.
