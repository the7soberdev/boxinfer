// Probe-only Q3_K variant: 112 B aligned block stride (GGUF packs 110 B).
// Compiled to q3k_padded_full.cso and selected by
// D3D12BackendConfig::usePaddedQ3K. The host must pass P.z = 112 (the backend
// does this) and the weight buffer must physically contain the 2 pad bytes per
// block. Until the arena/dequantizer are changed to emit padded rows, parity
// against the CPU reference is intentionally not checked for this probe.
#define Q3K_BLOCK_STRIDE 112u
#include "q3k_full.hlsl"
