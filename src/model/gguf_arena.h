// Static arena planner/loader: maps a GGUF tensor index into a fixed CPU RAM
// region (the distinct Q6_K output.weight lm_head) and a fixed GPU L0 heap
// region (token_embd + 32 decoder layers). output.weight is CPU_RAM ONLY so it
// never duplicates into the DXGI-local-limited GPU heap.
#pragma once
#include "gguf.h"
#include "model_config.h"
#include <cstdint>
#include <string>
#include <vector>

namespace xllm {
namespace slotb { class XmoeFile; }

enum class Placement { CPU_RAM, GPU_DEFAULT, STREAM, LM_HEAD_PLACEHOLDER };

struct PlacementEntry {
    std::string name;
    GgufType type = GgufType::UNKNOWN;
    std::vector<uint64_t> dims;
    uint64_t size = 0;
    uint64_t fileOffset = 0;
    uint64_t arenaOffset = 0;   // offset inside the selected arena
    Placement target = Placement::GPU_DEFAULT;
    int layer = -1;             // -1 for global tensors
};

struct ArenaPlan {
    std::vector<PlacementEntry> entries;
    uint64_t cpuBytes = 0;
    uint64_t gpuBytes = 0;
    // lm_head descriptor. The weight itself is a CPU_RAM PlacementEntry;
    // these fields describe it without requiring a GPU heap allocation.
    std::string lmHeadName = "output.weight";
    GgufType lmHeadType = GgufType::UNKNOWN;
    uint64_t lmHeadBytes = 0;
    bool lmHeadTiedToEmbedding = false;
    uint64_t skippedBytes = 0;  // blk.32.* / nextn tensors excluded
    uint32_t skippedTensors = 0;
};

class StaticArena {
public:
    ~StaticArena();
    // Build a deterministic plan from a parsed GGUF header (Slot A) or .xmoe manifest (Slot B).
    static bool BuildPlan(const GgufFile& f, const ModelConfig& c, ArenaPlan& out, std::string& err);
    static bool BuildXmoePlan(const slotb::XmoeFile& xmoe, const ModelConfig& c, ArenaPlan& out, std::string& err);
    // Reserve CPU arena (VirtualAllocFromApp on Windows, anonymous mmap on Linux).
    bool AllocateCpu(const ArenaPlan& plan, std::string& err);
    // Stream CPU-resident tensors from the mapped GGUF or open .xmoe into the CPU arena.
    bool CopyCpuTensors(const GgufFile& f, const ArenaPlan& plan, std::string& err);
    bool CopyCpuTensorsFromXmoe(const slotb::XmoeFile& xmoe, const ArenaPlan& plan, std::string& err);
    uint8_t* cpuBase() const { return cpu_; }
    uint64_t cpuBytes() const { return cpuBytes_; }
    // Unload wipe: zero the whole arena, then release it. Idempotent.
    void Release();
    uint64_t allocatedBytes() const { return cpu_ ? cpuBytes_ : 0; }
private:
    uint8_t* cpu_ = nullptr;
    uint64_t cpuBytes_ = 0;
#ifdef _WIN32
    void* handle_ = nullptr;
#endif
};

// Exposed for Subagent 2: implement this to dispatch the lm_head matvec.
class ILmHead {
public:
    virtual ~ILmHead() {}
    // hidden: [n_embd] FP32; logits out: [vocab] FP32.
    virtual bool Dispatch(const float* hidden, float* logits, uint32_t vocab) = 0;
};

} // namespace xllm
