// Unload / zero-post-load-read helpers owned by Subagent 3 (src/model only).
// The parent's /v1/models/unload hook (main.cpp, parent-owned) should call
// WipeSlotMemory(); nothing here edits main.cpp or engine_bridge.cpp.
#pragma once
#include "gguf.h"
#include "gguf_arena.h"
#include <cstddef>
#include <cstdint>

namespace xllm {

// Implemented by the expert L0 cache and the NVMe reader pool so unload can
// tear them down in one dependency-ordered call.
class IWipeable {
public:
    virtual ~IWipeable() {}
    virtual void Wipe() = 0;                       // zero + release ownership
    virtual uint64_t residentBytes() const = 0;    // bytes still held
};

// Volatile store so the optimizer cannot elide the wipe.
void SecureZero(void* p, size_t n);

// Process RSS / working set, measured at the unload boundary.
uint64_t ProcessResidentBytes();

struct WipeTargets {
    GgufFile* gguf = nullptr;
    StaticArena* arena = nullptr;
    IWipeable* cache = nullptr;   // CUSTOM WRITE_BACK L0 expert cache
    IWipeable* pool = nullptr;    // synchronous NVMe reader pool
};

struct WipeReport {
    uint64_t rssBefore = 0;
    uint64_t rssAfter = 0;
    uint64_t heldBefore = 0;
    uint64_t heldAfter = 0;
    uint64_t delta = 0;           // rssAfter - rssBefore (wraps to 0 on decrease)
    uint64_t coldDelta = 0;       // rssAfter - coldBaseline (0 if lower)
    bool withinTolerance = false;
};

// Call from /v1/models/unload. Zeroes + frees in dependency order:
// cache -> pool -> gguf mapping -> CPU arena. Returns the RSS delta against
// the measured pre-wipe value; tolerance defaults to 32 MiB (00-Locked-Facts).
// `coldBaseline` is ProcessResidentBytes() measured before any model load;
// pass 0 to compare only against the immediate pre-unload RSS.
WipeReport WipeSlotMemory(const WipeTargets& t, uint64_t toleranceBytes = 32ull << 20,
                          uint64_t coldBaseline = 0);

// Slot A invariant: the GGUF mapping is closed immediately after load, so
// diskReadOps()/diskReadBytes() must not change afterwards. Snapshot right
// after load, then assert NoPostLoadDiskReads() before each decode step.
struct ReadSnapshot { uint64_t ops = 0; uint64_t bytes = 0; };
ReadSnapshot SnapshotDiskReads(const GgufFile& f);
bool NoPostLoadDiskReads(const GgufFile& f, const ReadSnapshot& afterLoad);

} // namespace xllm
