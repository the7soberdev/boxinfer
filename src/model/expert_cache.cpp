#include "expert_cache.h"
#include "mem_wipe.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>
using Microsoft::WRL::ComPtr;
#else
#include <cstdlib>
#endif

namespace xllm { namespace slotb {
namespace {
constexpr uint64_t SLOT_ALIGN = 65536ull;   // D3D12 placed/buffer alignment
constexpr uint64_t PAGE_ALIGN = 4096ull;
uint64_t Align64K(uint64_t x) { return (x + SLOT_ALIGN - 1ull) / SLOT_ALIGN * SLOT_ALIGN; }
uint64_t Align4K(uint64_t x)  { return (x + PAGE_ALIGN - 1ull) / PAGE_ALIGN * PAGE_ALIGN; }
uint32_t MakeKey(uint32_t layer, uint32_t expert, uint32_t nExperts) {
    return layer * nExperts + expert;
}

void* AllocBounce(size_t bytes) {
    if (!bytes) return nullptr;
#ifdef _WIN32
    return VirtualAllocFromApp(nullptr, (SIZE_T)bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void* p = nullptr;
    return (posix_memalign(&p, (size_t)PAGE_ALIGN, bytes) == 0) ? p : nullptr;
#endif
}
void FreeBounce(void* p, size_t bytes) {
    if (!p) return;
    SecureZero(p, bytes);
#ifdef _WIN32
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}
} // namespace

struct ExpertCache::Impl {
    struct Slot {
        uint32_t key = 0xffffffffu;
        uint32_t freq = 0;
        uint64_t lastUse = 0;
        bool pinned = false;
        uint32_t gateBytes = 0, upBytes = 0, downBytes = 0;
        uint64_t offset = 0;       // byte offset in pool buffer
        GpuAddress gpu = 0;
        void* cpu = nullptr;       // host test backing only
    };
    struct Pool {
        uint64_t maxBytes = 0;
        uint64_t stride = 0;       // 64 KiB aligned
        uint64_t totalBytes = 0;
        std::vector<Slot> slots;
        uint32_t clockHand = 0;
        uint32_t resident = 0;
#ifdef _WIN32
        ComPtr<ID3D12Heap> heap;
        ComPtr<ID3D12Resource> buffer; // single HEAP_TYPE_DEFAULT buffer
        GpuAddress baseGpu = 0;
#endif
        uint8_t* hostArena = nullptr;
    };

    Pool pools[3];                 // 0=Small, 1=Med, 2=Large
    // key -> (poolIndex << 29) | slotIndex
    std::unordered_map<uint32_t, uint32_t> index;
    std::mutex mu;
    uint64_t clock = 0;
    uint64_t hits = 0, misses = 0, evictions = 0, bytes = 0;
    uint8_t* bounce = nullptr;
    size_t bounceCap = 0;
    bool host = false;

#ifdef _WIN32
    ID3D12Device* device = nullptr;
    ID3D12CommandQueue* queue = nullptr;
    ComPtr<ID3D12Resource> uploadStage;
    uint8_t* uploadPtr = nullptr;
    ComPtr<ID3D12CommandAllocator> cmdAlloc;
    ComPtr<ID3D12GraphicsCommandList> cmdList;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    UINT64 fenceVal = 0;
#endif

    static uint32_t PackLoc(uint32_t poolIdx, uint32_t slotIdx) {
        return ((poolIdx & 3u) << 29) | (slotIdx & 0x1fffffffu);
    }
    static uint32_t PoolOf(uint32_t packed) { return (packed >> 29) & 3u; }
    static uint32_t SlotOf(uint32_t packed) { return packed & 0x1fffffffu; }

    int SelectPoolForSize(uint32_t n) const {
        for (int pi = 0; pi < 3; ++pi) {
            if (pools[pi].stride > 0 && !pools[pi].slots.empty() && n <= pools[pi].stride)
                return pi;
        }
        return -1;
    }

    // LFU-weighted LRU eviction avoiding pinned / intra-batch locked slots.
    // High-frequency core experts receive a recency cushion so transient single-use
    // misses cannot thrash hot shared routing weights out of VRAM.
    uint32_t PickVictim(Pool& p, const std::vector<bool>& batchLock) {
        size_t victim = p.slots.size();
        uint64_t bestScore = UINT64_MAX;
        const uint64_t freqStep = std::max<uint64_t>(1ull, p.slots.size() / 4ull);
        for (size_t i = 0; i < p.slots.size(); ++i) {
            const Slot& s = p.slots[i];
            if (s.pinned || (i < batchLock.size() && batchLock[i])) continue;
            if (s.key == 0xffffffffu) return (uint32_t)i;
            const uint64_t freqBonus = (uint64_t)std::min<uint32_t>(s.freq, 16u) * freqStep;
            const uint64_t score = s.lastUse + freqBonus;
            if (victim == p.slots.size() || score < bestScore) {
                bestScore = score;
                victim = i;
            }
        }
        return victim < p.slots.size() ? (uint32_t)victim : 0xffffffffu;
    }
};

ExpertCache::ExpertCache() : impl_(new Impl()) {}
ExpertCache::~ExpertCache() { Wipe(); }

bool ExpertCache::initialized() const {
    return !impl_->pools[0].slots.empty() || !impl_->pools[1].slots.empty() ||
           !impl_->pools[2].slots.empty();
}

bool ExpertCache::usingDefaultHeap() const {
#ifdef _WIN32
    return !impl_->host && initialized();
#else
    return false;
#endif
}

bool ExpertCache::Initialize(ID3D12Device* device, uint32_t slotBytes, uint32_t maxSlots,
                             std::string* err, ID3D12CommandQueue* queue) {
    return InitializeTwoClass(device, queue, slotBytes, maxSlots, 0, 0,
                              std::max<uint32_t>(slotBytes, 16u << 20), err);
}

bool ExpertCache::InitializeHost(uint32_t slotBytes, uint32_t maxSlots, std::string* err) {
    return InitializeHostTwoClass(slotBytes, maxSlots, 0, 0,
                                  std::max<uint32_t>(slotBytes, 16u << 20), err);
}

bool ExpertCache::InitializeTwoClass(ID3D12Device* device, ID3D12CommandQueue* queue,
                                     uint32_t smallMaxBytes, uint32_t smallSlots,
                                     uint32_t largeMaxBytes, uint32_t largeSlots,
                                     uint32_t bounceBytes, std::string* err) {
    return InitializeThreeClass(device, queue, smallMaxBytes, smallSlots, 0, 0,
                                largeMaxBytes, largeSlots, bounceBytes, err);
}

bool ExpertCache::InitializeHostTwoClass(uint32_t smallMaxBytes, uint32_t smallSlots,
                                         uint32_t largeMaxBytes, uint32_t largeSlots,
                                         uint32_t bounceBytes, std::string* err) {
    return InitializeHostThreeClass(smallMaxBytes, smallSlots, 0, 0,
                                    largeMaxBytes, largeSlots, bounceBytes, err);
}

bool ExpertCache::InitializeThreeClass(ID3D12Device* device, ID3D12CommandQueue* queue,
                                       uint32_t smallMaxBytes, uint32_t smallSlots,
                                       uint32_t medMaxBytes, uint32_t medSlots,
                                       uint32_t largeMaxBytes, uint32_t largeSlots,
                                       uint32_t bounceBytes, std::string* err) {
#ifndef _WIN32
    (void)device; (void)queue;
    return InitializeHostThreeClass(smallMaxBytes, smallSlots, medMaxBytes, medSlots,
                                    largeMaxBytes, largeSlots, bounceBytes, err);
#else
    Wipe();
    if (!device || !queue) {
        if (err) *err = "ExpertCache requires D3D12 device and command queue";
        return false;
    }
    if ((!smallMaxBytes || !smallSlots) && (!medMaxBytes || !medSlots) &&
        (!largeMaxBytes || !largeSlots)) {
        if (err) *err = "invalid three-class cache parameters";
        return false;
    }
    impl_->host = false;
    impl_->device = device;
    impl_->queue = queue;

    const uint32_t reqMax[3]   = { smallMaxBytes, medMaxBytes, largeMaxBytes };
    const uint32_t reqSlots[3] = { smallSlots, medSlots, largeSlots };
    for (int pi = 0; pi < 3; ++pi) {
        if (!reqMax[pi] || !reqSlots[pi]) continue;
        Impl::Pool& P = impl_->pools[pi];
        P.maxBytes = reqMax[pi];
        P.stride = Align64K(reqMax[pi]);
        P.totalBytes = P.stride * reqSlots[pi];

        D3D12_HEAP_DESC hd{};
        hd.SizeInBytes = P.totalBytes;
        hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
        hd.Properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        hd.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        hd.Properties.CreationNodeMask = 1;
        hd.Properties.VisibleNodeMask = 1;
        hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
        if (FAILED(device->CreateHeap(&hd, IID_PPV_ARGS(&P.heap)))) {
            if (err) *err = "ExpertCache CreateHeap(DEFAULT) failed for " + std::to_string(P.totalBytes);
            Wipe(); return false;
        }
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = P.totalBytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = D3D12_RESOURCE_FLAG_NONE;
        if (FAILED(device->CreatePlacedResource(P.heap.Get(), 0, &rd,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                    IID_PPV_ARGS(&P.buffer)))) {
            if (err) *err = "ExpertCache CreatePlacedResource(DEFAULT) failed";
            Wipe(); return false;
        }
        P.baseGpu = P.buffer->GetGPUVirtualAddress();
        P.slots.resize(reqSlots[pi]);
        for (uint32_t s = 0; s < reqSlots[pi]; ++s) {
            P.slots[s].offset = (uint64_t)s * P.stride;
            P.slots[s].gpu = P.baseGpu + P.slots[s].offset;
        }
    }

    const uint64_t maxSlot = std::max({impl_->pools[0].stride, impl_->pools[1].stride, impl_->pools[2].stride});
    const size_t wantBounce = (size_t)Align64K(std::max<uint64_t>(bounceBytes, 8u * Align4K(maxSlot)));
    impl_->bounce = (uint8_t*)AllocBounce(wantBounce);
    if (!impl_->bounce) {
        if (err) *err = "ExpertCache VirtualAllocFromApp bounce buffer failed";
        Wipe(); return false;
    }
    impl_->bounceCap = wantBounce;

    D3D12_HEAP_PROPERTIES upProps{};
    upProps.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC upDesc{};
    upDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    upDesc.Width = wantBounce; upDesc.Height = 1; upDesc.DepthOrArraySize = 1; upDesc.MipLevels = 1;
    upDesc.Format = DXGI_FORMAT_UNKNOWN; upDesc.SampleDesc.Count = 1;
    upDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; upDesc.Flags = D3D12_RESOURCE_FLAG_NONE;
    if (FAILED(device->CreateCommittedResource(&upProps, D3D12_HEAP_FLAG_NONE, &upDesc,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&impl_->uploadStage)))) {
        if (err) *err = "ExpertCache UPLOAD staging buffer failed";
        Wipe(); return false;
    }
    void* mapped = nullptr;
    if (FAILED(impl_->uploadStage->Map(0, nullptr, &mapped)) || !mapped) {
        if (err) *err = "ExpertCache UPLOAD staging Map failed";
        Wipe(); return false;
    }
    impl_->uploadPtr = (uint8_t*)mapped;

    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&impl_->cmdAlloc))) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, impl_->cmdAlloc.Get(),
                                         nullptr, IID_PPV_ARGS(&impl_->cmdList))) ||
        FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&impl_->fence)))) {
        if (err) *err = "ExpertCache D3D12 command list / fence failed";
        Wipe(); return false;
    }
    impl_->cmdList->Close();
    impl_->event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!impl_->event) {
        if (err) *err = "ExpertCache CreateEvent failed";
        Wipe(); return false;
    }
    return true;
#endif
}

bool ExpertCache::InitializeHostThreeClass(uint32_t smallMaxBytes, uint32_t smallSlots,
                                           uint32_t medMaxBytes, uint32_t medSlots,
                                           uint32_t largeMaxBytes, uint32_t largeSlots,
                                           uint32_t bounceBytes, std::string* err) {
    Wipe();
    if ((!smallMaxBytes || !smallSlots) && (!medMaxBytes || !medSlots) &&
        (!largeMaxBytes || !largeSlots)) {
        if (err) *err = "invalid three-class host cache parameters";
        return false;
    }
    impl_->host = true;
    const uint32_t reqMax[3]   = { smallMaxBytes, medMaxBytes, largeMaxBytes };
    const uint32_t reqSlots[3] = { smallSlots, medSlots, largeSlots };
    for (int pi = 0; pi < 3; ++pi) {
        if (!reqMax[pi] || !reqSlots[pi]) continue;
        Impl::Pool& P = impl_->pools[pi];
        P.maxBytes = reqMax[pi];
        P.stride = Align64K(reqMax[pi]);
        P.totalBytes = P.stride * reqSlots[pi];
        P.hostArena = (uint8_t*)AllocBounce((size_t)P.totalBytes);
        if (!P.hostArena) {
            if (err) *err = "host expert cache allocation failed";
            Wipe(); return false;
        }
        P.slots.resize(reqSlots[pi]);
        for (uint32_t s = 0; s < reqSlots[pi]; ++s) {
            P.slots[s].offset = (uint64_t)s * P.stride;
            P.slots[s].cpu = P.hostArena + P.slots[s].offset;
            P.slots[s].gpu = (GpuAddress)(uintptr_t)P.slots[s].cpu;
        }
    }
    const uint64_t maxSlot = std::max({impl_->pools[0].stride, impl_->pools[1].stride, impl_->pools[2].stride});
    const size_t wantBounce = (size_t)Align64K(std::max<uint64_t>(bounceBytes, 8u * Align4K(maxSlot)));
    impl_->bounce = (uint8_t*)AllocBounce(wantBounce);
    if (!impl_->bounce) {
        if (err) *err = "host bounce allocation failed";
        Wipe(); return false;
    }
    impl_->bounceCap = wantBounce;
    return true;
}

bool ExpertCache::LoadBatch(const uint32_t* layers, const uint32_t* experts, uint32_t count,
                            uint32_t nExperts, const XmoeFile& xmoe, ExpertIoPool& pool,
                            SlotInfo* outInfos, std::string* err,
                            ID3D12GraphicsCommandList* extCmdList) {
    if (!initialized() || !nExperts || !layers || !experts || !outInfos) {
        if (err) *err = "invalid LoadBatch arguments";
        return false;
    }
    if (count == 0) return true;

    struct PendingMiss {
        uint32_t reqIdx = 0;
        uint32_t layer = 0;
        uint32_t expert = 0;
        uint32_t key = 0;
        int poolIdx = 0;
        uint32_t slotIdx = 0;
        uint32_t oldKey = 0xffffffffu;
        uint32_t gate = 0, up = 0, down = 0, triple = 0;
        uint32_t readAligned = 0;
        size_t bounceOff = 0;
        std::future<bool> fut;
    };

    std::vector<PendingMiss> misses;
    misses.reserve(count);

    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<bool> locked[3];
    for (int pi = 0; pi < 3; ++pi) locked[pi].assign(impl_->pools[pi].slots.size(), false);

    // 1. Resolve hits first and pin hit slots for this batch so a miss in the
    //    same layer cannot evict a sibling hit slot needed by the same token!
    std::vector<bool> resolved(count, false);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t key = MakeKey(layers[i], experts[i], nExperts);
        auto it = impl_->index.find(key);
        if (it != impl_->index.end()) {
            uint32_t pi = Impl::PoolOf(it->second);
            uint32_t si = Impl::SlotOf(it->second);
            Impl::Slot& s = impl_->pools[pi].slots[si];
            if (s.freq < 32u) ++s.freq;
            s.lastUse = ++impl_->clock;
            ++impl_->hits;
            locked[pi][si] = true;
            outInfos[i].gpu = s.gpu;
            outInfos[i].cpu = s.cpu;
            outInfos[i].gateBytes = s.gateBytes;
            outInfos[i].upBytes = s.upBytes;
            outInfos[i].downBytes = s.downBytes;
            outInfos[i].poolIndex = pi;
            outInfos[i].slotIndex = si;
            resolved[i] = true;
        }
    }

    // 2. Plan & flush misses in bounce-sized chunks while keeping all batch slots locked.
    auto flushMisses = [&](std::vector<PendingMiss>& chunk, size_t chunkBytes, bool allowExtCmdList) -> bool {
        if (chunk.empty()) return true;
#ifdef _WIN32
        uint8_t* const directStagePtr = !impl_->host ? impl_->uploadPtr : nullptr;
#else
        uint8_t* const directStagePtr = nullptr;
#endif
        std::vector<ExpertIoPool::BatchReadTask> tasks;
        tasks.reserve(chunk.size());
        for (const PendingMiss& pm : chunk) {
            const XmoeEntry* e = xmoe.Entry(pm.layer, pm.expert);
            ExpertIoPool::BatchReadTask bt;
            bt.fileOffset = e->offset;
            bt.readBytes = pm.readAligned;
            bt.copyBytes = directStagePtr ? pm.triple : 0u;
            bt.alignedDst = impl_->bounce + pm.bounceOff;
            bt.stageDst = directStagePtr ? (void*)(directStagePtr + pm.bounceOff) : nullptr;
            tasks.push_back(bt);
        }
        const auto ioStart = std::chrono::steady_clock::now();
        const bool ioOk = pool.RunBatch(tasks.data(), (uint32_t)tasks.size());
        if (!ioOk) {
            if (err) *err = "NVMe expert read failed";
            return false;
        }
        const uint64_t batchNs = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - ioStart).count();
        pool.RecordBatchIo((uint64_t)chunkBytes, std::max<uint64_t>(1ull, batchNs));

#ifdef _WIN32
        if (!impl_->host) {
            if (!directStagePtr) memcpy(impl_->uploadPtr, impl_->bounce, chunkBytes);
            ID3D12GraphicsCommandList* const useExt = allowExtCmdList ? extCmdList : nullptr;
            ID3D12GraphicsCommandList* copyList = useExt ? useExt : impl_->cmdList.Get();
            if (!useExt) {
                if (FAILED(impl_->cmdAlloc->Reset()) ||
                    FAILED(impl_->cmdList->Reset(impl_->cmdAlloc.Get(), nullptr))) {
                    if (err) *err = "ExpertCache Reset command list failed";
                    return false;
                }
            }
            D3D12_RESOURCE_BARRIER bars[3]{};
            UINT nBars = 0;
            for (int pi = 0; pi < 3; ++pi) {
                bool touched = false;
                for (const PendingMiss& pm : chunk) if (pm.poolIdx == pi) { touched = true; break; }
                if (!touched) continue;
                bars[nBars].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                bars[nBars].Transition.pResource = impl_->pools[pi].buffer.Get();
                bars[nBars].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                bars[nBars].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
                bars[nBars].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                ++nBars;
            }
            if (nBars) copyList->ResourceBarrier(nBars, bars);
            for (const PendingMiss& pm : chunk) {
                Impl::Pool& P = impl_->pools[pm.poolIdx];
                copyList->CopyBufferRegion(P.buffer.Get(), P.slots[pm.slotIdx].offset,
                                           impl_->uploadStage.Get(), pm.bounceOff, pm.triple);
            }
            for (UINT b = 0; b < nBars; ++b) {
                std::swap(bars[b].Transition.StateBefore, bars[b].Transition.StateAfter);
            }
            if (nBars) copyList->ResourceBarrier(nBars, bars);
            if (!useExt) {
                if (FAILED(impl_->cmdList->Close())) {
                    if (err) *err = "ExpertCache Close command list failed";
                    return false;
                }
                ID3D12CommandList* lists[] = { impl_->cmdList.Get() };
                impl_->queue->ExecuteCommandLists(1, lists);
                if (FAILED(impl_->queue->Signal(impl_->fence.Get(), ++impl_->fenceVal))) {
                    if (err) *err = "ExpertCache Signal failed";
                    return false;
                }
                if (impl_->fence->GetCompletedValue() < impl_->fenceVal) {
                    impl_->fence->SetEventOnCompletion(impl_->fenceVal, impl_->event);
                    WaitForSingleObject(impl_->event, INFINITE);
                }
            }
        } else
#else
        (void)allowExtCmdList;
#endif
        {
            for (const PendingMiss& pm : chunk) {
                Impl::Slot& s = impl_->pools[pm.poolIdx].slots[pm.slotIdx];
                memcpy(s.cpu, impl_->bounce + pm.bounceOff, pm.triple);
            }
        }

        for (const PendingMiss& pm : chunk) {
            Impl::Pool& P = impl_->pools[pm.poolIdx];
            Impl::Slot& s = P.slots[pm.slotIdx];
            if (pm.oldKey != 0xffffffffu) {
                impl_->index.erase(pm.oldKey);
                ++impl_->evictions;
            } else {
                ++P.resident;
            }
            ++impl_->misses;
            impl_->bytes += pm.triple;
            s.key = pm.key;
            s.freq = 1;
            s.lastUse = ++impl_->clock;
            s.pinned = false;
            s.gateBytes = pm.gate;
            s.upBytes = pm.up;
            s.downBytes = pm.down;
            impl_->index[pm.key] = Impl::PackLoc((uint32_t)pm.poolIdx, pm.slotIdx);
        }
        chunk.clear();
        return true;
    };

    size_t bounceCursor = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (resolved[i]) continue;
        uint32_t key = MakeKey(layers[i], experts[i], nExperts);
        if (impl_->index.find(key) != impl_->index.end()) continue;
        // Handle rare duplicate active ID within current chunk cleanly.
        bool dup = false;
        for (const PendingMiss& pm : misses) {
            if (pm.key == key) { dup = true; break; }
        }
        if (dup) continue;

        const XmoeEntry* e = xmoe.Entry(layers[i], experts[i]);
        if (!e || !(e->flags & 1u)) {
            if (err) *err = "missing .xmoe entry for expert";
            return false;
        }
        uint32_t triple = e->gate + e->up + e->down;
        int pi = impl_->SelectPoolForSize(triple);
        if (pi < 0) {
            if (err) *err = "expert triple exceeds cache pool maxBytes: " + std::to_string(triple);
            return false;
        }
        uint32_t readAligned = (uint32_t)Align4K(triple);
        if (readAligned > impl_->bounceCap) {
            if (err) *err = "single expert exceeds ExpertCache bounce capacity";
            return false;
        }
        if (bounceCursor + readAligned > impl_->bounceCap) {
            if (!flushMisses(misses, bounceCursor, false)) return false;
            bounceCursor = 0;
        }
        uint32_t si = impl_->PickVictim(impl_->pools[pi], locked[pi]);
        if (si == 0xffffffffu) {
            if (err) *err = "all cache slots pinned/locked in pool";
            return false;
        }
        locked[pi][si] = true;
        PendingMiss pm;
        pm.reqIdx = i;
        pm.layer = layers[i];
        pm.expert = experts[i];
        pm.key = key;
        pm.poolIdx = pi;
        pm.slotIdx = si;
        pm.oldKey = impl_->pools[pi].slots[si].key;
        pm.gate = e->gate;
        pm.up = e->up;
        pm.down = e->down;
        pm.triple = triple;
        pm.readAligned = readAligned;
        pm.bounceOff = bounceCursor;
        bounceCursor += readAligned;
        misses.push_back(std::move(pm));
    }

    if (!flushMisses(misses, bounceCursor, true)) return false;

    for (uint32_t i = 0; i < count; ++i) {
        if (!resolved[i]) {
            auto it = impl_->index.find(MakeKey(layers[i], experts[i], nExperts));
            if (it == impl_->index.end()) {
                if (err) *err = "internal LoadBatch index error";
                return false;
            }
            uint32_t pi = Impl::PoolOf(it->second);
            uint32_t si = Impl::SlotOf(it->second);
            const Impl::Slot& s = impl_->pools[pi].slots[si];
            outInfos[i] = {s.gpu, s.cpu, s.gateBytes, s.upBytes, s.downBytes, pi, si};
        }
    }
    return true;
}

bool ExpertCache::Load(uint32_t layer, uint32_t expert, uint32_t nExperts,
                       const XmoeFile& xmoe, ExpertIoPool& pool, SlotInfo* outInfo,
                       std::string* err) {
    SlotInfo tmp;
    SlotInfo* dst = outInfo ? outInfo : &tmp;
    return LoadBatch(&layer, &expert, 1, nExperts, xmoe, pool, dst, err);
}

bool ExpertCache::Pin(uint32_t layer, uint32_t expert, uint32_t nExperts) {
    uint32_t key = MakeKey(layer, expert, nExperts);
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->index.find(key);
    if (it == impl_->index.end()) return false;
    impl_->pools[Impl::PoolOf(it->second)].slots[Impl::SlotOf(it->second)].pinned = true;
    return true;
}

void ExpertCache::Unpin(uint32_t layer, uint32_t expert, uint32_t nExperts) {
    uint32_t key = MakeKey(layer, expert, nExperts);
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->index.find(key);
    if (it != impl_->index.end())
        impl_->pools[Impl::PoolOf(it->second)].slots[Impl::SlotOf(it->second)].pinned = false;
}

const void* ExpertCache::CpuAddress(uint32_t layer, uint32_t expert, uint32_t nExperts) const {
    uint32_t key = MakeKey(layer, expert, nExperts);
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->index.find(key);
    return it == impl_->index.end() ? nullptr
        : impl_->pools[Impl::PoolOf(it->second)].slots[Impl::SlotOf(it->second)].cpu;
}

GpuAddress ExpertCache::GpuAddressOf(uint32_t layer, uint32_t expert, uint32_t nExperts) const {
    uint32_t key = MakeKey(layer, expert, nExperts);
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->index.find(key);
    return it == impl_->index.end() ? 0
        : impl_->pools[Impl::PoolOf(it->second)].slots[Impl::SlotOf(it->second)].gpu;
}

bool ExpertCache::LookupResident(uint32_t layer, uint32_t expert, uint32_t nExperts,
                                 SlotInfo* outInfo) const {
    uint32_t key = MakeKey(layer, expert, nExperts);
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->index.find(key);
    if (it == impl_->index.end()) return false;
    if (outInfo) {
        const uint32_t pi = Impl::PoolOf(it->second);
        const uint32_t si = Impl::SlotOf(it->second);
        const Impl::Slot& s = impl_->pools[pi].slots[si];
        *outInfo = { s.gpu, s.cpu, s.gateBytes, s.upBytes, s.downBytes, pi, si };
    }
    return true;
}

GpuAddress ExpertCache::PoolBufferGpuAddress(uint32_t poolIndex) const {
    if (poolIndex >= 3u) return 0;
#ifdef _WIN32
    return impl_->pools[poolIndex].baseGpu;
#else
    return 0;
#endif
}

void ExpertCache::ExportLayerPoolOffsets(uint32_t layer, uint32_t nExperts, int* outPoolIdx,
                                         uint32_t* outByteOffsets) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (outPoolIdx) *outPoolIdx = -1;
    if (!outByteOffsets || !nExperts) return;
    for (uint32_t e = 0; e < nExperts; ++e) {
        const uint32_t key = MakeKey(layer, e, nExperts);
        auto it = impl_->index.find(key);
        if (it == impl_->index.end()) {
            outByteOffsets[e] = 0xffffffffu;
            continue;
        }
        const uint32_t pi = Impl::PoolOf(it->second);
        const uint32_t si = Impl::SlotOf(it->second);
        const Impl::Slot& s = impl_->pools[pi].slots[si];
        if (outPoolIdx && *outPoolIdx < 0) *outPoolIdx = (int)pi;
        outByteOffsets[e] = (s.offset < 0xffffffffull) ? (uint32_t)s.offset : 0xffffffffu;
    }
}

ExpertCache::Stats ExpertCache::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    Stats s;
    s.hits = impl_->hits; s.misses = impl_->misses;
    s.evictions = impl_->evictions; s.bytes = impl_->bytes;
    s.smallSlots = (uint32_t)impl_->pools[0].slots.size();
    s.smallResident = impl_->pools[0].resident;
    s.medSlots = (uint32_t)impl_->pools[1].slots.size();
    s.medResident = impl_->pools[1].resident;
    s.largeSlots = (uint32_t)impl_->pools[2].slots.size();
    s.largeResident = impl_->pools[2].resident;
    s.slots = s.smallSlots + s.medSlots + s.largeSlots;
    s.resident = (uint32_t)impl_->index.size();
    return s;
}

void ExpertCache::ResetStats() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->hits = impl_->misses = impl_->evictions = impl_->bytes = 0;
}

void ExpertCache::Wipe() {
    std::lock_guard<std::mutex> lk(impl_->mu);
#ifdef _WIN32
    if (impl_->uploadPtr && impl_->uploadStage) {
        impl_->uploadStage->Unmap(0, nullptr);
        impl_->uploadPtr = nullptr;
    }
    impl_->uploadStage.Reset();
    impl_->cmdList.Reset();
    impl_->cmdAlloc.Reset();
    impl_->fence.Reset();
    if (impl_->event) { CloseHandle(impl_->event); impl_->event = nullptr; }
    impl_->device = nullptr;
    impl_->queue = nullptr;
#endif
    for (int pi = 0; pi < 3; ++pi) {
        Impl::Pool& P = impl_->pools[pi];
        if (P.hostArena) {
            FreeBounce(P.hostArena, (size_t)P.totalBytes);
            P.hostArena = nullptr;
        }
#ifdef _WIN32
        P.buffer.Reset();
        P.heap.Reset();
        P.baseGpu = 0;
#endif
        P.slots.clear(); P.slots.shrink_to_fit();
        P.maxBytes = P.stride = P.totalBytes = 0;
        P.clockHand = P.resident = 0;
    }
    if (impl_->bounce) {
        FreeBounce(impl_->bounce, impl_->bounceCap);
        impl_->bounce = nullptr;
    }
    impl_->bounceCap = 0;
    impl_->index.clear();
    impl_->host = false;
    impl_->clock = impl_->hits = impl_->misses = impl_->evictions = impl_->bytes = 0;
}

uint64_t ExpertCache::residentBytes() const {
    return impl_->pools[0].totalBytes + impl_->pools[1].totalBytes + impl_->pools[2].totalBytes;
}

uint64_t ExpertCache::bounceBytes() const {
    return impl_->bounceCap;
}

}} // namespace xllm::slotb
