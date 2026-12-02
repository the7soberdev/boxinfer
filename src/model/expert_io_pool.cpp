#include "expert_io_pool.h"
#include "mem_wipe.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <malloc.h>   // _aligned_malloc / _aligned_free (MSVC)
#else
#include <fcntl.h>    // POSIX only: guarded, never seen by MSVC
#include <unistd.h>   // POSIX only: guarded, never seen by MSVC
#endif

namespace xllm { namespace slotb {
namespace {
constexpr uint64_t SECTOR = 4096;
bool IsAligned(const void* p, uintptr_t a = SECTOR) {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0;
}
uint64_t Align4K(uint64_t x) { return (x + SECTOR - 1ull) & ~(SECTOR - 1ull); }
uint64_t Align64K(uint64_t x) { return (x + 65535ull) & ~65535ull; }

void* AllocAligned(size_t n) {
#ifdef _WIN32
    return _aligned_malloc(n, (size_t)SECTOR);
#else
    void* p = nullptr;
    return (posix_memalign(&p, (size_t)SECTOR, n) == 0) ? p : nullptr;
#endif
}
void FreeAligned(void* p, size_t n) {
    if (!p) return;
    SecureZero(p, n);
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void CloseHandlePortable(void* h) {
    if (!h) return;
#ifdef _WIN32
    CloseHandle((HANDLE)h);
#else
    ::close((int)(intptr_t)h);
#endif
}

bool PositionedRead(void* h, uint64_t off, void* dst, uint32_t n) {
#ifdef _WIN32
    LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)off;
    if (!SetFilePointerEx((HANDLE)h, li, nullptr, FILE_BEGIN)) return false;
    DWORD got = 0;
    return ReadFile((HANDLE)h, dst, n, &got, nullptr) && got == n;
#else
    return ::pread((int)(intptr_t)h, dst, (size_t)n, (off_t)off) == (ssize_t)n;
#endif
}
} // namespace

struct ExpertIoPool::Impl {
    const XmoeFile* xmoe = nullptr;
    struct Worker {
        void* handle = nullptr;
        uint8_t* staging = nullptr;
        size_t stagingBytes = 0;
        std::thread thread;
    };
    std::vector<Worker> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool(size_t)>> queue;
    std::atomic<uint32_t> queueSize{0};
    const ExpertIoPool::BatchReadTask* batchPtr = nullptr;
    uint32_t batchCount = 0;
    std::atomic<uint32_t> batchNext{0};
    std::atomic<uint32_t> batchDone{0};
    std::atomic<uint32_t> batchErrors{0};
    std::atomic<uint64_t> batchEpoch{0};
    std::atomic<bool> stop{false};
    size_t stageBytes = 0;
    std::atomic<uint64_t> reads{0}, bytes{0}, errors{0}, shortReads{0}, readNs{0};
    std::atomic<uint64_t> batchBytes{0}, batchWallNs{0};
    std::atomic<uint32_t> inFlight{0}, maxInFlight{0};
    bool unbuffered = false;

    void ExecuteBatchForWorker(size_t index) {
        for (;;) {
            const uint32_t ti = batchNext.fetch_add(1, std::memory_order_relaxed);
            if (ti >= batchCount) break;
            const auto& t = batchPtr[ti];
            uint32_t flight = inFlight.fetch_add(1, std::memory_order_relaxed) + 1;
            uint32_t prev = maxInFlight.load(std::memory_order_relaxed);
            while (flight > prev && !maxInFlight.compare_exchange_weak(prev, flight)) {}
            auto t0 = std::chrono::steady_clock::now();
            const bool ok = PositionedRead(workers[index].handle, t.fileOffset,
                                           t.alignedDst, t.readBytes);
            uint64_t dt = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (!ok) {
                errors.fetch_add(1, std::memory_order_relaxed);
                batchErrors.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (t.stageDst && t.copyBytes) std::memcpy(t.stageDst, t.alignedDst, t.copyBytes);
                reads.fetch_add(1, std::memory_order_relaxed);
                bytes.fetch_add(t.readBytes, std::memory_order_relaxed);
                readNs.fetch_add(dt, std::memory_order_relaxed);
            }
            inFlight.fetch_sub(1, std::memory_order_relaxed);
            batchDone.fetch_add(1, std::memory_order_release);
        }
    }

    void WorkerLoop(size_t index) {
        uint64_t seenEpoch = batchEpoch.load(std::memory_order_acquire);
        for (;;) {
            bool gotWork = false;
            std::packaged_task<bool(size_t)> task;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] {
                    return stop.load(std::memory_order_acquire) || !queue.empty() ||
                           batchEpoch.load(std::memory_order_acquire) != seenEpoch;
                });
                if (stop.load(std::memory_order_acquire) && queue.empty() &&
                    batchEpoch.load(std::memory_order_acquire) == seenEpoch) return;
                if (batchEpoch.load(std::memory_order_acquire) != seenEpoch) {
                    seenEpoch = batchEpoch.load(std::memory_order_acquire);
                    gotWork = true;
                } else if (!queue.empty()) {
                    task = std::move(queue.front());
                    queue.pop_front();
                    queueSize.fetch_sub(1, std::memory_order_release);
                }
            }
            if (gotWork) {
                ExecuteBatchForWorker(index);
                continue;
            }
            if (!task.valid()) continue;
            uint32_t flight = inFlight.fetch_add(1) + 1;
            uint32_t prev = maxInFlight.load();
            while (flight > prev && !maxInFlight.compare_exchange_weak(prev, flight)) {}
            try { task(index); } catch (...) { errors.fetch_add(1); }
            inFlight.fetch_sub(1);
        }
    }

    std::future<bool> Submit(std::packaged_task<bool(size_t)> task) {
        std::future<bool> f = task.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            queue.push_back(std::move(task));
            queueSize.fetch_add(1, std::memory_order_release);
        }
        cv.notify_one();
        return f;
    }
};

ExpertIoPool::ExpertIoPool() : impl_(new Impl()) {}
ExpertIoPool::~ExpertIoPool() { Stop(); }

bool ExpertIoPool::running() const { return !impl_->workers.empty(); }

bool ExpertIoPool::Start(const XmoeFile& xmoe, uint32_t threads, std::string* err) {
    Stop();
    threads = std::max(kMinWorkers, std::min(kMaxWorkers, threads));
    uint64_t maxTriple = 0;
    for (uint64_t i = 0; i < xmoe.header().tableEntries; ++i) {
        const XmoeEntry* e = xmoe.Entry((uint32_t)(i / xmoe.header().experts),
                                        (uint32_t)(i % xmoe.header().experts));
        if (e) maxTriple = std::max<uint64_t>(maxTriple, (uint64_t)e->gate + e->up + e->down);
    }
    if (!maxTriple || maxTriple > (1ull << 32)) {
        if (err) *err = "empty or oversized expert table";
        return false;
    }
    impl_->xmoe = &xmoe;
    impl_->unbuffered = false;
    impl_->stageBytes = (size_t)Align64K(maxTriple);
    for (uint32_t i = 0; i < threads; ++i) {
        Impl::Worker w;
#ifdef _WIN32
        // FILE_FLAG_NO_BUFFERING, FILE_FLAG_SEQUENTIAL_SCAN.
        // FILE_FLAG_OVERLAPPED is deliberately ABSENT: it deadlocks in UWP.
        DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING |
                      FILE_FLAG_RANDOM_ACCESS;
        w.handle = CreateFileA(xmoe.path().c_str(), GENERIC_READ, FILE_SHARE_READ,
                               nullptr, OPEN_EXISTING, flags, nullptr);
        if (w.handle == INVALID_HANDLE_VALUE) {
            w.handle = nullptr;
            if (err) *err = "CreateFileA(NO_BUFFERING) failed";
            Stop();
            return false;
        }
        impl_->unbuffered = true;
#else
        w.handle = (void*)(intptr_t)::open(xmoe.path().c_str(), O_RDONLY | O_DIRECT);
        if ((int)(intptr_t)w.handle < 0) {
            w.handle = (void*)(intptr_t)::open(xmoe.path().c_str(), O_RDONLY);
            if ((int)(intptr_t)w.handle < 0) {
                if (err) *err = "open xmoe failed";
                Stop();
                return false;
            }
        } else {
            impl_->unbuffered = true;
        }
#endif
        w.staging = nullptr; // Allocated lazily in ReadTriple() only; SubmitTripleDirect writes caller buffer.
        w.stagingBytes = 0;
        impl_->workers.push_back(std::move(w));
    }
    impl_->stop = false;
    for (size_t i = 0; i < impl_->workers.size(); ++i)
        impl_->workers[i].thread = std::thread(&Impl::WorkerLoop, impl_.get(), i);
    return true;
}

void ExpertIoPool::Stop() {
    if (impl_->workers.empty()) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop = true;
    }
    impl_->cv.notify_all();
    for (auto& w : impl_->workers) if (w.thread.joinable()) w.thread.join();
    for (auto& w : impl_->workers) {
        CloseHandlePortable(w.handle);
        w.handle = nullptr;
        if (w.staging) FreeAligned(w.staging, w.stagingBytes);
        w.staging = nullptr; w.stagingBytes = 0;
    }
    impl_->workers.clear();
    impl_->stop = false;
}

bool ExpertIoPool::ReadTriple(uint32_t layer, uint32_t expert, uint8_t* dst,
                              uint32_t dstCap, uint32_t* bytesOut) {
    if (!running() || !impl_->xmoe || !dst) return false;
    const XmoeEntry* e = impl_->xmoe->Entry(layer, expert);
    if (!e || !(e->flags & 1u)) return false;
    uint64_t n64 = (uint64_t)e->gate + e->up + e->down;
    uint64_t nAligned = Align4K(n64);
    if (n64 == 0 || n64 > dstCap || nAligned > (1ull << 31) ||
        (e->offset & (SECTOR - 1)) != 0 ||
        e->offset + nAligned > impl_->xmoe->header().fileSize)
        return false;
    uint32_t n = (uint32_t)n64;
    uint32_t nRead = (uint32_t)nAligned;
    auto task = std::packaged_task<bool(size_t)>([this, e, n, nRead, dst](size_t idx) {
        Impl::Worker& w = impl_->workers[idx];
        if (!w.staging && impl_->stageBytes > 0) {
            w.staging = (uint8_t*)AllocAligned(impl_->stageBytes);
            if (w.staging) w.stagingBytes = impl_->stageBytes;
        }
        auto t0 = std::chrono::steady_clock::now();
        if (!w.staging || nRead > w.stagingBytes || !PositionedRead(w.handle, e->offset, w.staging, nRead)) {
            impl_->errors.fetch_add(1); return false;
        }
        uint64_t dt = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        std::memcpy(dst, w.staging, n);
        impl_->reads.fetch_add(1);
        impl_->bytes.fetch_add(nRead);
        impl_->readNs.fetch_add(dt);
        return true;
    });
    bool ok = impl_->Submit(std::move(task)).get();
    if (ok && bytesOut) *bytesOut = n;
    else if (!ok) impl_->shortReads.fetch_add(1);
    return ok;
}

bool ExpertIoPool::ReadTripleDirect(uint32_t layer, uint32_t expert, void* alignedDst,
                                    uint32_t dstCap, uint32_t* bytesOut) {
    if (!running() || !impl_->xmoe || !alignedDst || !IsAligned(alignedDst)) return false;
    const XmoeEntry* e = impl_->xmoe->Entry(layer, expert);
    if (!e || !(e->flags & 1u)) return false;
    uint64_t n64 = (uint64_t)e->gate + e->up + e->down;
    uint64_t nAligned = Align4K(n64);
    if (!n64 || (e->offset & (SECTOR - 1)) || nAligned > dstCap ||
        e->offset + nAligned > impl_->xmoe->header().fileSize)
        return false;
    uint32_t nRead = (uint32_t)nAligned;
    auto task = std::packaged_task<bool(size_t)>([this, e, nRead, alignedDst](size_t idx) {
        auto t0 = std::chrono::steady_clock::now();
        if (!PositionedRead(impl_->workers[idx].handle, e->offset, alignedDst, nRead)) {
            impl_->errors.fetch_add(1); return false;
        }
        uint64_t dt = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        impl_->reads.fetch_add(1);
        impl_->bytes.fetch_add(nRead);
        impl_->readNs.fetch_add(dt);
        return true;
    });
    bool ok = impl_->Submit(std::move(task)).get();
    if (ok && bytesOut) *bytesOut = (uint32_t)n64;
    else if (!ok) impl_->shortReads.fetch_add(1);
    return ok;
}

std::future<bool> ExpertIoPool::SubmitTripleDirect(uint32_t layer, uint32_t expert,
                                                    void* alignedDst, uint32_t dstCap,
                                                    void* stageDst) {
    if (!running() || !impl_->xmoe || !alignedDst || !IsAligned(alignedDst))
        return std::future<bool>();
    const XmoeEntry* e = impl_->xmoe->Entry(layer, expert);
    if (!e || !(e->flags & 1u)) return std::future<bool>();
    uint64_t n64 = (uint64_t)e->gate + e->up + e->down;
    uint64_t nAligned = Align4K(n64);
    if (!n64 || (e->offset & (SECTOR - 1)) || nAligned > dstCap ||
        e->offset + nAligned > impl_->xmoe->header().fileSize)
        return std::future<bool>();
    uint32_t n = (uint32_t)n64;
    uint32_t nRead = (uint32_t)nAligned;
    auto task = std::packaged_task<bool(size_t)>([this, e, n, nRead, alignedDst, stageDst](size_t idx) {
        auto t0 = std::chrono::steady_clock::now();
        if (!PositionedRead(impl_->workers[idx].handle, e->offset, alignedDst, nRead)) {
            impl_->errors.fetch_add(1); return false;
        }
        uint64_t dt = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        if (stageDst) std::memcpy(stageDst, alignedDst, n);
        impl_->reads.fetch_add(1);
        impl_->bytes.fetch_add(nRead);
        impl_->readNs.fetch_add(dt);
        return true;
    });
    return impl_->Submit(std::move(task));
}

bool ExpertIoPool::RunBatch(const BatchReadTask* tasks, uint32_t count) {
    if (!running() || !tasks) return false;
    if (count == 0) return true;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& t = tasks[i];
        if (!t.readBytes || (t.fileOffset & (SECTOR - 1)) || (t.readBytes & (SECTOR - 1)) ||
            !t.alignedDst || !IsAligned(t.alignedDst) ||
            t.fileOffset + t.readBytes > impl_->xmoe->header().fileSize)
            return false;
    }
    impl_->batchPtr = tasks;
    impl_->batchCount = count;
    impl_->batchNext.store(0, std::memory_order_release);
    impl_->batchDone.store(0, std::memory_order_release);
    impl_->batchErrors.store(0, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->batchEpoch.fetch_add(1, std::memory_order_release);
    }
    impl_->cv.notify_all();
    while (impl_->batchDone.load(std::memory_order_acquire) < count) {
        std::this_thread::yield();
    }
    impl_->batchPtr = nullptr;
    impl_->batchCount = 0;
    return impl_->batchErrors.load(std::memory_order_acquire) == 0;
}

void ExpertIoPool::RecordBatchIo(uint64_t alignedBytes, uint64_t wallNs) {
    impl_->batchBytes.fetch_add(alignedBytes);
    impl_->batchWallNs.fetch_add(wallNs);
}

ExpertIoPool::Stats ExpertIoPool::stats() const {
    Stats s;
    s.reads = impl_->reads.load(); s.bytes = impl_->bytes.load();
    s.errors = impl_->errors.load(); s.shortReads = impl_->shortReads.load();
    s.readNs = impl_->readNs.load();
    s.batchBytes = impl_->batchBytes.load(); s.batchWallNs = impl_->batchWallNs.load();
    s.workers = (uint32_t)impl_->workers.size();
    s.maxInFlight = impl_->maxInFlight.load();
    s.unbuffered = impl_->unbuffered;
    return s;
}

void ExpertIoPool::ResetStats() {
    impl_->reads = 0; impl_->bytes = 0; impl_->errors = 0;
    impl_->shortReads = 0; impl_->readNs = 0;
    impl_->batchBytes = 0; impl_->batchWallNs = 0;
    impl_->maxInFlight = 0;
}

void ExpertIoPool::Wipe() {
    Stop();
    impl_->xmoe = nullptr;
    impl_->unbuffered = false;
    ResetStats();
}

uint64_t ExpertIoPool::residentBytes() const {
    uint64_t n = 0;
    for (const auto& w : impl_->workers) n += w.stagingBytes;
    return n;
}

double BenchmarkExpertReads(const std::string& path, uint32_t threads, uint32_t count,
                            std::string* err) {
    XmoeFile x;
    if (!x.Open(path, err)) return 0.0;
    ExpertIoPool pool;
    if (!pool.Start(x, threads, err)) return 0.0;
    const uint32_t nEntry = (uint32_t)x.header().tableEntries;
    size_t bufBytes = (size_t)Align64K(std::max<uint64_t>(2ull << 20, x.maxTripleBytes()));
    std::vector<void*> bufs;
    for (uint32_t i = 0; i < threads * 2; ++i) {
        void* b = AllocAligned(bufBytes);
        if (!b) { if (err) *err = "benchmark buffer allocation failed"; return 0.0; }
        bufs.push_back(b);
    }
    std::vector<std::future<bool>> flight;
    uint64_t bytesDone = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t idx = i % nEntry;
        uint32_t layer = idx / (uint32_t)x.header().experts;
        uint32_t expert = idx % (uint32_t)x.header().experts;
        const XmoeEntry* e = x.Entry(layer, expert);
        if (!e) continue;
        uint32_t n = e->gate + e->up + e->down;
        if (flight.size() >= threads * 2) {
            bool ok = flight.front().get();
            flight.erase(flight.begin());
            if (!ok) { if (err) *err = "benchmark read failed"; break; }
        }
        if ((e->offset & (SECTOR - 1)) != 0) continue;
        void* buf = bufs[i % bufs.size()];
        auto f = pool.SubmitTripleDirect(layer, expert, buf, (uint32_t)bufBytes);
        if (!f.valid()) continue;
        flight.push_back(std::move(f));
        bytesDone += n;
    }
    for (auto& f : flight) f.get();
    double sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    for (void* b : bufs) FreeAligned(b, bufBytes);
    pool.Wipe();
    return sec > 0 ? (double)bytesDone / sec / 1e9 : 0.0;
}

}} // namespace xllm::slotb
