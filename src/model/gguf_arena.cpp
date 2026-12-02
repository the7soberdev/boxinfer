#include "gguf_arena.h"
#include "xmoe.h"
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace xllm {
namespace {
constexpr uint64_t ARENA_ALIGN = 64ull * 1024; // 64 KiB heap/page alignment
uint64_t Align(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

bool SkipTensor(const std::string& name, uint32_t n_layer) {
    if (name.find(".nextn.") != std::string::npos) return true;
    if (name.compare(0, 4, "blk.") == 0) {
        size_t dot = name.find('.', 4);
        if (dot == std::string::npos) return true;
        int n = std::atoi(name.c_str() + 4);
        if (n < 0 || (uint32_t)n >= n_layer) return true; // skip blk.32.* / MTP
    }
    return false;
}
} // namespace

bool StaticArena::BuildPlan(const GgufFile& f, const ModelConfig& c, ArenaPlan& out, std::string& err) {
    out = ArenaPlan();
    uint64_t cpuOff = 0, gpuOff = 0;
    for (const GgufTensor& t : f.tensors()) {
        if (SkipTensor(t.name, c.n_layer)) {
            out.skippedTensors++;
            out.skippedBytes += t.nbytes;
            continue;
        }
        PlacementEntry e;
        e.name = t.name; e.type = t.type; e.dims = t.dims;
        e.size = t.fileBytes ? t.fileBytes : t.nbytes; e.fileOffset = t.offset;

        if (t.name == "output.weight") {
            // Runtime parity fix: Qwythos-9B-v2-Q3_K_S stores a DISTINCT Q6_K
            // output.weight (248320 x 4096 = 834,355,200 B). llama.cpp b29c606
            // computes logits as Q6_K(output.weight) x Q8_K(hidden), so the
            // engine must read these exact bytes -- not a Q3_K embedding cast.
            // Keep them in CPU_RAM ONLY: the DXGI local heap is already at
            // ~3.839 GiB of its ~3.95 GiB ceiling, while the app has room for
            // ~834 MB more (current ~4.177 GB of the 5 GiB cap). No GPU copy.
            e.target = Placement::CPU_RAM;
            e.arenaOffset = cpuOff;
            cpuOff = Align(cpuOff + e.size, ARENA_ALIGN);
            out.lmHeadType = t.type;
            out.lmHeadBytes = e.size;
            // offset == 0 is NOT a tied alias here: in this GGUF output.weight
            // is the first tensor in the data section (Q6_K, 834,355,200 B)
            // while token_embd.weight starts later at 834,371,584. Detect a
            // real tie by identical byte ranges instead of assuming offset 0.
            const GgufTensor* emb = f.Find("token_embd.weight");
            out.lmHeadTiedToEmbedding = emb && emb->offset == t.offset &&
                (emb->fileBytes ? emb->fileBytes : emb->nbytes) == e.size;
            out.entries.push_back(std::move(e));
            continue;
        }
        // All active weights (including token_embd and every projection/helper)
        // live in one CPU-visible L0 heap that is also GPU-addressable. There
        // are no post-load disk reads and no 3 GB duplicate CPU mirror.
        e.target = Placement::GPU_DEFAULT;
        e.arenaOffset = gpuOff;
        gpuOff = Align(gpuOff + e.size, ARENA_ALIGN);
        if (t.name.compare(0, 4, "blk.") == 0) {
            size_t dot = t.name.find('.', 4);
            if (dot != std::string::npos) e.layer = std::atoi(t.name.c_str() + 4);
            if (e.layer < 0 || (uint32_t)e.layer >= c.n_layer) {
                err = "unexpected layer tensor: " + t.name; return false;
            }
        }
        out.entries.push_back(std::move(e));
    }
    out.cpuBytes = cpuOff;
    out.gpuBytes = gpuOff;
    if (out.gpuBytes == 0) { err = "empty arena"; return false; }
    return true;
}

bool StaticArena::BuildXmoePlan(const slotb::XmoeFile& xmoe, const ModelConfig& c, ArenaPlan& out, std::string& err) {
    out = ArenaPlan();
    if (xmoe.skeleton().empty()) { err = "xmoe metadata not loaded"; return false; }
    uint64_t cpuOff = 0, gpuOff = 0;
    uint64_t embdOff = UINT64_MAX, embdSize = 0;
    for (const slotb::XmoeSkeletonTensor& st : xmoe.skeleton()) {
        if (st.name == "token_embd.weight") { embdOff = st.fileOffset; embdSize = st.bytes; }
    }
    for (const slotb::XmoeSkeletonTensor& st : xmoe.skeleton()) {
        if (SkipTensor(st.name, c.n_layer)) {
            out.skippedTensors++;
            out.skippedBytes += st.bytes;
            continue;
        }
        PlacementEntry e;
        e.name = st.name; e.type = st.type; e.dims = st.dims;
        e.size = st.bytes; e.fileOffset = st.fileOffset;
        e.layer = st.layer;

        // Slot B memory contract: BOTH output.weight AND token_embd.weight stay in
        // CPU RAM (~1.01 GiB Q8_0 total); remaining ~1.36 GiB skeleton weights go
        // to GPU HEAP_TYPE_DEFAULT, leaving ~1.7 GiB DXGI room for ExpertCache.
        if (st.name == "output.weight" || st.name == "token_embd.weight") {
            e.target = Placement::CPU_RAM;
            e.arenaOffset = cpuOff;
            cpuOff = Align(cpuOff + e.size, ARENA_ALIGN);
            if (st.name == "output.weight") {
                out.lmHeadType = st.type;
                out.lmHeadBytes = e.size;
                out.lmHeadTiedToEmbedding = (embdOff == st.fileOffset && embdSize == st.bytes);
            }
            out.entries.push_back(std::move(e));
            continue;
        }
        e.target = Placement::GPU_DEFAULT;
        e.arenaOffset = gpuOff;
        gpuOff = Align(gpuOff + e.size, ARENA_ALIGN);
        if (st.layer >= (int)c.n_layer) {
            err = "unexpected xmoe layer tensor: " + st.name; return false;
        }
        out.entries.push_back(std::move(e));
    }
    out.cpuBytes = cpuOff;
    out.gpuBytes = gpuOff;
    if (out.gpuBytes == 0 || out.cpuBytes == 0) { err = "incomplete xmoe arena"; return false; }
    return true;
}

bool StaticArena::AllocateCpu(const ArenaPlan& plan, std::string& err) {
    if (cpu_) return true;
    cpuBytes_ = plan.cpuBytes;
    if (cpuBytes_ == 0) return true;
#ifdef _WIN32
    // VirtualAllocFromApp is required for UWP/Xbox; PAGE_READWRITE is allowed.
    cpu_ = (uint8_t*)VirtualAllocFromApp(nullptr, (SIZE_T)cpuBytes_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!cpu_) { err = "VirtualAllocFromApp failed"; return false; }
#else
    cpu_ = (uint8_t*)mmap(nullptr, (size_t)cpuBytes_, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (cpu_ == MAP_FAILED) { cpu_ = nullptr; err = "mmap failed"; return false; }
#endif
    return true;
}

bool StaticArena::CopyCpuTensors(const GgufFile& f, const ArenaPlan& plan, std::string& err) {
    if (plan.cpuBytes && !cpu_) { err = "CPU arena not allocated"; return false; }
    for (const PlacementEntry& e : plan.entries) {
        if (e.target != Placement::CPU_RAM) continue;
        const GgufTensor* t = f.Find(e.name);
        if (!t) { err = "missing tensor " + e.name; return false; }
        if (!f.ReadTensor(*t, cpu_ + e.arenaOffset, (size_t)e.size)) {
            err = "tensor read failed: " + e.name; return false;
        }
    }
    return true;
}

bool StaticArena::CopyCpuTensorsFromXmoe(const slotb::XmoeFile& xmoe, const ArenaPlan& plan, std::string& err) {
    if (plan.cpuBytes && !cpu_) { err = "CPU arena not allocated"; return false; }
    for (const PlacementEntry& e : plan.entries) {
        if (e.target != Placement::CPU_RAM) continue;
        if (!xmoe.ReadRange(e.fileOffset, cpu_ + e.arenaOffset, (size_t)e.size, &err)) {
            err = "xmoe tensor read failed (" + e.name + "): " + err;
            return false;
        }
    }
    return true;
}

void StaticArena::Release() {
    if (!cpu_) return;
    // Best-effort zero before unmap: keeps freed model bytes out of the
    // process working set and out of any later heap reuse.
    volatile uint8_t* p = cpu_;
    for (uint64_t i = 0; i < cpuBytes_; ++i) p[i] = 0;
#ifdef _WIN32
    VirtualFree(cpu_, 0, MEM_RELEASE);
#else
    munmap(cpu_, (size_t)cpuBytes_);
#endif
    cpu_ = nullptr; cpuBytes_ = 0;
#ifdef _WIN32
    handle_ = nullptr;  // VirtualAlloc arena has no separate mapping handle
#endif
}

StaticArena::~StaticArena() { Release(); }

} // namespace xllm
