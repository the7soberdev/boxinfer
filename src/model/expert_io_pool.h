// Multi-handle synchronous NVMe reader pool for .xmoe expert triples.
// Each worker owns its own FILE_FLAG_NO_BUFFERING handle. FILE_FLAG_OVERLAPPED
// is NEVER set (deadlocks under UWP -- see 01-Dead-Ends). 2-4 workers.
#pragma once
#include "mem_wipe.h"
#include "xmoe.h"
#include <cstdint>
#include <future>
#include <memory>
#include <string>

namespace xllm { namespace slotb {

class ExpertIoPool : public IWipeable {
public:
    static constexpr uint32_t kMinWorkers = 2;
    static constexpr uint32_t kMaxWorkers = 8;
    ExpertIoPool();
    ~ExpertIoPool();
    ExpertIoPool(const ExpertIoPool&) = delete;
    ExpertIoPool& operator=(const ExpertIoPool&) = delete;

    // Opens `clamp(threads,2,4)` independent synchronous handles. Each worker
    // performs one blocking ReadFile/pread per request; no overlapped I/O,
    // no completion ports, no file mapping of the 16 GB payload.
    bool Start(const XmoeFile& xmoe, uint32_t threads, std::string* err);
    void Stop();                       // joins all workers, closes all handles
    bool running() const;

    // Copies a triple into caller memory (worker staging buffer).
    bool ReadTriple(uint32_t layer, uint32_t expert, uint8_t* dst,
                    uint32_t dstCap, uint32_t* bytesOut);
    // Direct sector-aligned read into caller 4096-aligned `alignedDst`
    // (rounds read length up to 4096 B for FILE_FLAG_NO_BUFFERING contract).
    bool ReadTripleDirect(uint32_t layer, uint32_t expert, void* alignedDst,
                          uint32_t dstCap, uint32_t* bytesOut);
    // Zero-allocation parallel batch read over pre-validated sector-aligned tasks.
    struct BatchReadTask {
        uint64_t fileOffset = 0;
        uint32_t readBytes = 0;   // 4096-aligned NVMe read size
        uint32_t copyBytes = 0;   // raw bytes to copy to stageDst (<= readBytes)
        void* alignedDst = nullptr;
        void* stageDst = nullptr; // optional direct UPLOAD copy target
    };
    bool RunBatch(const BatchReadTask* tasks, uint32_t count);

    // Non-blocking variant used for parallel batch misses and benchmarks.
    // Optional `stageDst` receives the raw `n` expert bytes on the worker thread
    // immediately after NVMe completion (overlaps UPLOAD heap copies).
    std::future<bool> SubmitTripleDirect(uint32_t layer, uint32_t expert,
                                         void* alignedDst, uint32_t dstCap,
                                         void* stageDst = nullptr);

    struct Stats {
        uint64_t reads = 0, bytes = 0, errors = 0, shortReads = 0;
        uint64_t readNs = 0;           // cumulative blocking read nanoseconds
        uint64_t batchBytes = 0, batchWallNs = 0;
        uint32_t workers = 0, maxInFlight = 0;
        bool unbuffered = false;       // true when the NO_BUFFERING path is active
        double measuredMbs() const {
            if (batchWallNs > 0) return (double)batchBytes * 1e3 / (double)batchWallNs;
            return readNs > 0 ? (double)bytes * 1e3 / (double)readNs : 0.0;
        }
    };
    void RecordBatchIo(uint64_t alignedBytes, uint64_t wallNs);
    Stats stats() const;
    void ResetStats();

    // IWipeable: stop + zero staging buffers + drop all handles.
    void Wipe() override;
    uint64_t residentBytes() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Self-contained benchmark: N triples, `threads` workers, bounded in-flight
// window. Returns GB/s. Does not commit, deploy, or depend on the server.
double BenchmarkExpertReads(const std::string& xmoePath, uint32_t threads,
                            uint32_t count, std::string* err);

}} // namespace xllm::slotb
