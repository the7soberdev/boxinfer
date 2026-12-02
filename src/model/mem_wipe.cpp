#include "mem_wipe.h"
#include <algorithm>
#include <cstdio>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <cstdlib>
#include <cstring>
#endif

namespace xllm {

void SecureZero(void* p, size_t n) {
    if (!p) return;
    volatile uint8_t* q = static_cast<volatile uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) q[i] = 0;
}

uint64_t ProcessResidentBytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, pmc.cb))
        return (uint64_t)pmc.WorkingSetSize;
    return 0;
#else
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            std::sscanf(line + 6, "%llu", (unsigned long long*)&kb);
            break;
        }
    }
    std::fclose(f);
    return kb * 1024ull;
#endif
}

WipeReport WipeSlotMemory(const WipeTargets& t, uint64_t toleranceBytes,
                          uint64_t coldBaseline) {
    WipeReport r;
    r.rssBefore = ProcessResidentBytes();
    r.heldBefore = (t.arena ? t.arena->allocatedBytes() : 0)
                 + (t.cache ? t.cache->residentBytes() : 0)
                 + (t.pool ? t.pool->residentBytes() : 0)
                 + (t.gguf && t.gguf->IsOpen() ? t.gguf->fileSize() : 0);
    // Dependency order: no new expert reads can start once the pool is gone;
    // the cache references pool memory only transiently during a load.
    if (t.cache) t.cache->Wipe();
    if (t.pool)  t.pool->Wipe();
    if (t.gguf)  t.gguf->WipeAndClose();
    if (t.arena) t.arena->Release();
    r.rssAfter = ProcessResidentBytes();
    r.heldAfter = (t.arena ? t.arena->allocatedBytes() : 0)
                + (t.cache ? t.cache->residentBytes() : 0)
                + (t.pool ? t.pool->residentBytes() : 0)
                + (t.gguf && t.gguf->IsOpen() ? t.gguf->fileSize() : 0);
    r.delta = r.rssAfter >= r.rssBefore ? r.rssAfter - r.rssBefore : 0;
    r.coldDelta = (coldBaseline && r.rssAfter >= coldBaseline)
                ? r.rssAfter - coldBaseline : 0;
    r.withinTolerance = r.heldAfter == 0 &&
        (coldBaseline ? r.coldDelta <= toleranceBytes : r.delta <= toleranceBytes);
    return r;
}

ReadSnapshot SnapshotDiskReads(const GgufFile& f) {
    return ReadSnapshot{ f.diskReadOps(), f.diskReadBytes() };
}

bool NoPostLoadDiskReads(const GgufFile& f, const ReadSnapshot& afterLoad) {
    return f.diskReadOps() == afterLoad.ops && f.diskReadBytes() == afterLoad.bytes;
}

} // namespace xllm
