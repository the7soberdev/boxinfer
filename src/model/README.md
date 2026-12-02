# src/model — GGUF parser + static arena loader

## Files
- `gguf.h/.cpp` — GGUF v2/v3 reader. Memory-maps the file (never loads all 4.8 GB),
  parses all metadata into `GgufValue`, builds a complete tensor index with
  exact byte sizes for F32/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/Q8_K/Q2_K/Q4_0/IQ2_XXS etc.
- `model_config.h/.cpp` — `ModelConfig::FromGguf()` derives the 32-layer geometry
  and tokenizer special IDs from `qwen35.*` metadata (no hardcoded paths).
- `gguf_arena.h/.cpp` — `StaticArena::BuildPlan()` places `token_embd.weight` in a
  CPU arena and `blk.0..blk.31.*` in a GPU arena; **strictly skips `blk.32.*`
  and every `*.nextn.*` tensor**. CPU arena uses `VirtualAllocFromApp` on
  Windows/Xbox and anonymous `mmap` on Linux. `ILmHead` is the placeholder
  interface for Subagent 2's `output.weight` dispatch.

## Parent integration API
```cpp
xllm::GgufFile f; std::string err;
if (!f.Open(modelPath, err)) { /* err */ }
xllm::ModelConfig c;
if (!xllm::ModelConfig::FromGguf(f, c, err)) { /* err */ }
xllm::ArenaPlan plan;
if (!xllm::StaticArena::BuildPlan(f, c, plan, err)) { /* err */ }
xllm::StaticArena arena;
arena.AllocateCpu(plan, err);
arena.CopyCpuTensors(f, plan, err);
uint8_t* cpuEmb = arena.cpuBase();           // token_embd.weight bytes
// plan.entries: GPU_DEFAULT entries carry arenaOffset for the D3D12 DEFAULT heap
// plan.lmHeadName / lmHeadType / lmHeadBytes / lmHeadTiedToEmbedding -> Subagent 2
```

## Verified facts (from the 16 MiB header)
- `block_count=33`, `nextn_predict_layers=1` → 32 real layers.
- `full_attention_interval=4` → attention at blk 3,7,11,15,19,23,27,31; GDN elsewhere.
- GDN: `ssm_group=16`, `ssm_dt_rank=32`, `ssm_state=128`, `conv_kernel=4`,
  `ssm_inner=4096`; attention: 16 Q / 4 KV heads, head_dim 256, RoPE 64 dims,
  freq_base 1e7, YaRN factor 4.0.
- **Quant discrepancy:** this header's `token_embd.weight` is Q5_K (699,269,120 B),
  not Q3_K (437 MB) as the brief says, even though `general.file_type=11`.
  The loader trusts tensor records. See `tools/parity/README.md`.

## Slot B — .xmoe loader / sync reader pool / L0 cache (Subagent 3, storage)

New owned files (no edits to shaders/server/main/engine bridge/tokenizer):
- `xmoe.h/.cpp` — reads the 4 KiB .xmoe header + the 40x256-entry table into
  RAM. `Entry(layer,expert)` is O(1): `table[layer*n_expert+expert]`. The table
  entry holds the absolute file offset and gate/up/down byte counts; one miss
  is one aligned read of `gate+up+down`.
- `expert_io_pool.h/.cpp` — 2–4 workers, each with its **own** synchronous
  handle. Windows flags are `FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING |
  FILE_FLAG_SEQUENTIAL_SCAN`; **`FILE_FLAG_OVERLAPPED` is never set** (UWP
  deadlock). `ReadTripleDirect()` reads straight into a 4096-aligned
  destination (zero copy). `SubmitTripleDirect()` supports a bounded in-flight
  window. `BenchmarkExpertReads()` reports GB/s.
- `expert_cache.h/.cpp` — CUSTOM heap, `CPU_PAGE_PROPERTY_WRITE_BACK`,
  `MEMORY_POOL_L0`, `D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS`, one placed 64 KiB
  aligned buffer per slot. LFU with LRU tie-break, pinning, no DEFAULT mirror.
  `Load()` writes the NVMe triple directly into the CPU-visible L0 slot.
- `mem_wipe.h/.cpp` — `WipeSlotMemory()` (cache -> pool -> GGUF -> arena,
  volatile zeroing, RSS delta vs 32 MiB tolerance) and
  `SnapshotDiskReads()` / `NoPostLoadDiskReads()` for the Slot A invariant.
- `gguf.h/.cpp`, `gguf_arena.h/.cpp` — added `WipeAndClose()` and `Release()`.

### Parent wiring (parent-owned files, NOT done here)
```cpp
// after Slot A load, before first decode:
auto slotAReads = xllm::SnapshotDiskReads(engineGguf);   // then bridge closes it
// assert xllm::NoPostLoadDiskReads(engineGguf, slotAReads) each step
// in main.cpp ModelUnloadHook, alongside existing EngineBridge::UnloadModel():
xllm::WipeTargets t{ /* gguf */, /* arena */, slotBCache, slotBPool };
xllm::WipeReport r = xllm::WipeSlotMemory(t);           // r.withinTolerance
```

### HF Range decision (no 16 GB download)
`python3 tools/repack_moe.py inspect` range-parses all three GGUF headers and
cross-checks the HF layout type manifest. Q3_K_S/M/L: 733 tensors, 40 layers,
256 fused experts, header_end 10,989,635; quant sets are subsets of
{F32,Q3_K,Q4_K,Q5_K,Q6_K,Q8_0} (all verified kernels), zero 2-bit types.
Raw sizes 16.32/17.34/18.27 GB decimal; plus Slot A 4.81 GB all fit in 29.9 GiB
LocalState (19.68/20.63/21.49 GiB). **Highest fidelity: Q3_K_L**, but it needs
the parent to lift the `00-Locked-Facts` Q3_K_S lock. Q3_K_S is the only variant
with all three routed matrices at Q3_K (one miss 1,351,680 B); L promotes
up/down/gate experts to Q4_K/Q5_K (miss 1,900,544 B).

### Offline repack + verification
`tools/repack_moe.py selftest` builds two synthetic GGUFs, repacks to .xmoe
and proves byte-for-byte reconstruction (SHA-256 + full byte compare), O(1)
table, 0 alignment violations, no 2-bit experts, exactly 1,351,680 B per
Accio-shaped miss. Host Linux aligned-read benchmarks with 2/3/4 workers:
0.433/0.527/0.533 GB/s, no deadlock. These are **host numbers**, not the
Xbox NVMe 2.4 GB/s cap; console measurement is still required.
