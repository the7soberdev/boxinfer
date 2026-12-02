# Path B (guard REJECTED on-target — CPU head retained) — 50/50 GPU/CPU lm_head split

**Status:** `verified-rejected / do-not-enable`. Updated 2026-11-25 by Subagent 2
(GPU-Graph-Engineer). No GPU lm_head dispatch was enabled and no Xbox
deployment / Device Portal action was taken (operational HOLD remains).

## Measured budget decision (Phase 1)

| Quantity | Bytes | GiB |
|---|---:|---:|
| All active layer tensors (`4,795,273,216 - 437,043,200 - 834,355,200`) | 3,523,874,816 | 3.283 |
| + token embedding | 437,043,200 | — |
| Worst-case 64 KiB align padding (426 tensors) | 27,920,384 | 0.026 |
| Resident weight heap | ~3,988,838,400 | 3.715 |
| + DEFAULT `outBuf` scratch (recorded DXGI local) | 12,582,912 | 0.012 |
| **Current DXGI local total** | **~4,001,421,312** | **3.727** |
| GPU half of lm_head (124,160 Q6_K rows) | +417,177,600 | +0.389 |
| **With Path B enabled** | **~4,418,598,912** | **4.115** |
| Locked safe ceiling (00-Locked-Facts.md) | 4,187,593,113 | 3.90 |

**Verdict:** Path B exceeds the 3.90 GiB DXGI-local ceiling by ~0.215 GiB.
`D3D12ComputeBackend::canReserveGpuBytes(417177600)` therefore returns false on
the console. Keep the full CPU AVX2 head (locked measured `27.87 ms` at
6 threads / 8 logical cores, within the `<= 28 ms` budget). The GPU half must
NOT be reserved; do not override the guard.

Reproduce locally: `/tmp/opencode/gpu_graph_probe` (header-only fixture, pure
arithmetic from the locked facts) prints the three totals above.

## AppMemory over-cap finding (2026-11-25, external verifier)

`verify_slot_a.py` against live `0.1.28.0` measured
`app_memory_usage_bytes = 5,353,259,008` vs frozen cap `5,239,860,101`
(excess `113,398,907 B` / `108.2 MiB`). Component audit from the real GGUF
header (`/tmp/opencode/gguf/Q3KS_head.bin`, exact `StaticArena::BuildPlan`):

| Component | Bytes | Owner |
|---|---:|---|
| Resident weight heap (426 tensors, 64 KiB aligned) | 3,833,525,248 | D3D12 backend (mine) |
| `q6Weights` Q6_K copy of `token_embd.weight` | 834,355,200 | `src/engine/engine_bridge.cpp` BuildLmHead (NOT mine) |
| `RunBuffers` gdnState + kCache/vCache | ~209,700,000 | `src/forward/qwen35_forward.cpp` (Subagent 1) |
| Scratch + baseline | ~475,000,000 | mixed |

**Concrete reduction delivered in GPU-graph files:** compact scratch packing
(`Q.x` output base in all six `*_full.hlsl` kernels + bind-time exact sizing
from the arena plan) cuts xBuf/outBuf/rbBuf from 3 x 12,582,912 B to
5,111,808 + 2 x 5,767,168 B and the CPU shadow to 5,707,776 B:
**21,041,152 B (20.07 MiB) AppMemory saved**, of which **6,815,744 B
(6.50 MiB) is DXGI local**. The single-submit rewrite removed all per-MatVec
flush allocations.

**Remaining gap (~92 MB) cannot be recovered from my owned files.** The only
large, non-resident duplicate is `q6Weights` (834 MB) in
`src/engine/engine_bridge.cpp::BuildLmHead`, which re-quantizes the already
resident `token_embd.weight` into a second full copy. Options for the engine
owner (in priority order):
1. Replace `Avx2LmHead` with a direct Q3_K x Q8_K head that reads
   `backend.GetWeightView("token_embd.weight").cpu` and drops `q6Weights`
   entirely (saves 834 MB; needs on-target `<=28 ms` benchmark).
2. Reduce `RunBuffers::kCache/vCache` precision or lazy-allocate (Subagent 1).
3. Do NOT relax the frozen RAM gate.

This subagent will not edit `engine_bridge.cpp`; wiring is explicitly the
engine owner's action.

## Why a split exists at all

- Full-vocab Q6_K lm_head buffer: `248320 rows × 16 blocks × 210 B = 834,355,200 B`
  (795.7 MiB).
- The parent measured a 4.00 GiB D3D12 `DEFAULT`-heap ceiling for the probe
  process, so a pure-GPU resident lm_head is rejected once the other model
  tensors are resident alongside it.
- Path A (this module) streams the entire buffer through AVX2 integer dot;
  its hard floor is `834.4 MB / 30.08 GB/s ≈ 27.7 ms`. Target `<= 45 ms`
  requires `>= 62 %` of streaming peak.

## Split geometry (authoritative)

| Partition | Rows | Blocks | Bytes |
|---|---|---|---|
| GPU HLSL `q6k_main` compute | `0 .. 124159` (124,160 rows) | `1,986,560` | `417,177,600` |
| CPU AVX2 (this module) | `124160 .. 248319` (124,160 rows) | `1,986,560` | `417,177,600` |

Both halves use the SAME weight-buffer byte layout (16 consecutive 210-byte
Q6_K blocks per row) and the SAME Q8_K activation (16 blocks, produced once
per token by `lmhead::avx2::quantize_q8_K`).

## Integration sketch (for the parent, later)

1. Upload only the GPU half to a `DEFAULT` buffer (417.2 MiB), leaving the CPU
   half in pinned/readback-friendly host memory.
2. Dispatch HLSL `q6k_main` over `0..124159`; pass the 16 Q8_K blocks (292 B
   each) as a small constant/structured buffer. Each thread group owns one row
   and writes one `float` logit to a GPU output buffer.
3. In parallel, call
   `lmhead::avx2::run_slice(weights_cpu, xq, 248320, 16, t, 8, logits + 124160)`
   for the CPU half. `run_slice` is already partition-agnostic: it computes
   `[rows*t/8, rows*(t+1)/8)`, so with `rows = 248320` and `t = 4..7` it covers
   exactly rows `124160..248319` with **zero atomics and zero synchronization
   inside the row loop**.
4. After GPU fence + CPU join, concatenate the two logit ranges. No
   cross-device reduction is needed because the output is per-row; only the
   optional benchmark scalar sums both halves at the end.

## Risks / open questions

- **PCIe/UMA transfer:** Series X is UMA, so the GPU read of 417 MB competes
  with CPU reads for the same physical memory; the two halves are NOT
  independent bandwidth-wise. Expect the split to help only if the GPU path
  reaches a higher fraction of peak than the AVX2 path.
- **Duplicate activation upload:** 16 × 292 B = 4.7 KB/token, negligible.
- **Fence latency:** must be overlapped with the CPU half; a naïve
  "GPU first, then CPU" sequence loses the parallelism that justifies B.
- **D3D12 DEFAULT residency:** still need to confirm the 417 MB buffer plus
  existing model tensors stay under 4.00 GiB; the earlier ceiling test only
  proved 4.00 GiB is allocatable in isolation.
- **Numerical parity:** GPU HLSL should use the same integer math or a
  dequant-then-FMA reference; validate against `lmhead_test.cpp` before use.

## Decision rule

Keep Path A unless measured on-target Path A is `> 45 ms` **and** an on-target
Path B prototype is measurably faster after fence latency. No code or
deployment action is authorized by this note.
