// Two-size-class GPU LRU/clock expert cache in D3D12_HEAP_TYPE_DEFAULT.
// Miss path: parallel FILE_FLAG_NO_BUFFERING NVMe read into a 4096-aligned CPU
// bounce buffer -> small UPLOAD staging buffer -> CopyBufferRegion into DEFAULT
// cache slot. Never uses HEAP_TYPE_CUSTOM (WRITE_BACK).
#pragma once
#include "expert_io_pool.h"
#include "mem_wipe.h"
#include "xmoe.h"
#include <cstdint>
#include <memory>
#include <string>

#ifdef _WIN32
#include <d3d12.h>
using GpuAddress = D3D12_GPU_VIRTUAL_ADDRESS;
struct ID3D12Device;
struct ID3D12CommandQueue;
struct ID3D12GraphicsCommandList;
#else
using GpuAddress = uint64_t;   // host test build: no D3D12 present
struct ID3D12Device;
struct ID3D12CommandQueue;
struct ID3D12GraphicsCommandList;
#endif

namespace xllm { namespace slotb {

class ExpertCache : public IWipeable {
public:
    ExpertCache();
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    struct SlotInfo {
        GpuAddress gpu = 0;         // GPU base VA of [gate|up|down]
        const void* cpu = nullptr;  // Non-null only on Linux/host unit tests
        uint32_t gateBytes = 0;
        uint32_t upBytes = 0;
        uint32_t downBytes = 0;
        uint32_t poolIndex = 0;     // 0=Small, 1=Large
        uint32_t slotIndex = 0;
    };

    // Single-pool legacy convenience wrapper (delegates to InitializeTwoClass).
    bool Initialize(ID3D12Device* device, uint32_t slotBytes, uint32_t maxSlots,
                    std::string* err, ID3D12CommandQueue* queue = nullptr);
    bool InitializeHost(uint32_t slotBytes, uint32_t maxSlots, std::string* err);

    // Two size-class pools in D3D12_HEAP_TYPE_DEFAULT:
    //   Pool 0 (Small): tripleBytes <= smallMaxBytes (rounded up to 64 KiB)
    //   Pool 1 (Large): tripleBytes <= largeMaxBytes (rounded up to 64 KiB)
    bool InitializeTwoClass(ID3D12Device* device, ID3D12CommandQueue* queue,
                            uint32_t smallMaxBytes, uint32_t smallSlots,
                            uint32_t largeMaxBytes, uint32_t largeSlots,
                            uint32_t bounceBytes, std::string* err);
    bool InitializeHostTwoClass(uint32_t smallMaxBytes, uint32_t smallSlots,
                                uint32_t largeMaxBytes, uint32_t largeSlots,
                                uint32_t bounceBytes, std::string* err);

    // Three size-class pools in D3D12_HEAP_TYPE_DEFAULT (Small, Med, Large).
    bool InitializeThreeClass(ID3D12Device* device, ID3D12CommandQueue* queue,
                              uint32_t smallMaxBytes, uint32_t smallSlots,
                              uint32_t medMaxBytes, uint32_t medSlots,
                              uint32_t largeMaxBytes, uint32_t largeSlots,
                              uint32_t bounceBytes, std::string* err);
    bool InitializeHostThreeClass(uint32_t smallMaxBytes, uint32_t smallSlots,
                                  uint32_t medMaxBytes, uint32_t medSlots,
                                  uint32_t largeMaxBytes, uint32_t largeSlots,
                                  uint32_t bounceBytes, std::string* err);

    // Batch lookup + miss load for up to `k` experts of one layer (or across layers).
    // Parallel NVMe NO_BUFFERING reads -> bounce -> UPLOAD -> CopyBufferRegion.
    // When `extCmdList` is non-null on Windows, records copies+barriers onto it
    // without executing/waiting (caller submits it alongside layer GEMVs).
    bool LoadBatch(const uint32_t* layers, const uint32_t* experts, uint32_t count,
                   uint32_t nExperts, const XmoeFile& xmoe, ExpertIoPool& pool,
                   SlotInfo* outInfos, std::string* err = nullptr,
                   ID3D12GraphicsCommandList* extCmdList = nullptr);

    // Single-expert lookup/load helper.
    bool Load(uint32_t layer, uint32_t expert, uint32_t nExperts,
              const XmoeFile& xmoe, ExpertIoPool& pool, SlotInfo* outInfo,
              std::string* err = nullptr);

    bool Pin(uint32_t layer, uint32_t expert, uint32_t nExperts);
    void Unpin(uint32_t layer, uint32_t expert, uint32_t nExperts);

    // Resource state helper: the GPU pools remain in NON_PIXEL_SHADER_RESOURCE
    // between LoadBatch calls on Windows.
    const void* CpuAddress(uint32_t layer, uint32_t expert, uint32_t nExperts) const;
    GpuAddress GpuAddressOf(uint32_t layer, uint32_t expert, uint32_t nExperts) const;
    bool LookupResident(uint32_t layer, uint32_t expert, uint32_t nExperts,
                        SlotInfo* outInfo = nullptr) const;
    GpuAddress PoolBufferGpuAddress(uint32_t poolIndex) const;
    // Exports byte offsets inside the pool buffer for [0..nExperts-1] of `layer`
    // (0xffffffffu = not resident). Sets *outPoolIdx if any expert in `layer` is cached.
    void ExportLayerPoolOffsets(uint32_t layer, uint32_t nExperts, int* outPoolIdx,
                                uint32_t* outByteOffsets) const;

    struct Stats {
        uint64_t hits = 0, misses = 0, evictions = 0, bytes = 0;
        uint32_t slots = 0, resident = 0;
        uint32_t smallSlots = 0, smallResident = 0;
        uint32_t medSlots = 0, medResident = 0;
        uint32_t largeSlots = 0, largeResident = 0;
    };
    Stats stats() const;
    void ResetStats();

    void Wipe() override;
    uint64_t residentBytes() const override;     // GPU DEFAULT pool bytes
    uint64_t bounceBytes() const;                // CPU bounce bytes
    bool initialized() const;
    bool usingDefaultHeap() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}} // namespace xllm::slotb
