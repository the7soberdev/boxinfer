#include "verify.h"
#include "quant.h"
#include "lmhead/lmhead_avx2.h"

#include <windows.h>
#include <winrt/base.h>
#include <winrt/Windows.ApplicationModel.h>
#include <winrt/Windows.Storage.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <fstream>
#include <iterator>
#include <sstream>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

void VLog(const char* line)
{
    try
    {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
        std::wstring dir(folder.c_str());
        dir += L"\\engine";
        CreateDirectoryW(dir.c_str(), nullptr);
        std::wstring file = dir + L"\\debug.txt";
        HANDLE h = CreateFileW(file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE)
        {
            SetFilePointer(h, 0, nullptr, FILE_END);
            std::string s = std::string(line) + "\n";
            DWORD n = 0;
            WriteFile(h, s.data(), (DWORD)s.size(), &n, nullptr);
            CloseHandle(h);
        }
    }
    catch (...) {}
}

struct Gpu
{
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    uint64_t value = 0;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12Resource> params;

    ~Gpu() { if (event) CloseHandle(event); }

    void Wait()
    {
        queue->Signal(fence.Get(), ++value);
        if (fence->GetCompletedValue() < value)
        {
            fence->SetEventOnCompletion(value, event);
            WaitForSingleObject(event, INFINITE);
        }
    }

    bool Init()
    {
        ComPtr<IDXGIFactory4> factory;
        if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return false;
        ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(factory->EnumAdapters1(0, &adapter))) return false;
        if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) return false;

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)))) return false;
        if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&alloc)))) return false;
        if (FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), nullptr, IID_PPV_ARGS(&list)))) return false;
        list->Close();
        if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return false;
        event = CreateEvent(nullptr, FALSE, FALSE, nullptr);

        D3D12_ROOT_PARAMETER p[4]{};
        p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[0].Descriptor.ShaderRegister = 0; p[0].Descriptor.RegisterSpace = 0;
        p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[1].Descriptor.ShaderRegister = 1; p[1].Descriptor.RegisterSpace = 0;
        p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        p[2].Descriptor.ShaderRegister = 0; p[2].Descriptor.RegisterSpace = 0;
        p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        p[3].Descriptor.ShaderRegister = 0; p[3].Descriptor.RegisterSpace = 0;
        D3D12_ROOT_SIGNATURE_DESC rd{};
        rd.NumParameters = 4; rd.pParameters = p;
        ComPtr<ID3DBlob> blob, err;
        if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) return false;
        if (FAILED(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)))) return false;
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC pd{}; pd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        pd.Width = 16; pd.Height = 1; pd.DepthOrArraySize = 1; pd.MipLevels = 1;
        pd.Format = DXGI_FORMAT_UNKNOWN; pd.SampleDesc.Count = 1;
        pd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &pd,
                                                 D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                 IID_PPV_ARGS(&params)))) return false;
        return true;
    }

    void SetParams(ID3D12GraphicsCommandList* cl, uint32_t rows, uint32_t blockBytes, uint32_t debug = 0)
    {
        void* p = nullptr;
        if (SUCCEEDED(params->Map(0, nullptr, &p))) {
            uint32_t* q = (uint32_t*)p;
            q[0] = rows; q[1] = 48; q[2] = blockBytes; q[3] = debug;
            params->Unmap(0, nullptr);
        }
        cl->SetComputeRootConstantBufferView(3, params->GetGPUVirtualAddress());
    }

    ComPtr<ID3D12Resource> DefaultBuffer(const std::vector<uint8_t>& data, D3D12_RESOURCE_FLAGS flags, bool upload)
    {
        size_t bytes = (data.size() + 3) & ~size_t(3);
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = flags;
        ComPtr<ID3D12Resource> r;
        D3D12_RESOURCE_STATES initial = upload ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initial, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
        if (!upload) return r;

        D3D12_HEAP_PROPERTIES uh{};
        uh.Type = D3D12_HEAP_TYPE_UPLOAD;
        rd.Flags = D3D12_RESOURCE_FLAG_NONE;
        ComPtr<ID3D12Resource> up;
        if (FAILED(dev->CreateCommittedResource(&uh, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up)))) return nullptr;
        void* ptr = nullptr;
        if (SUCCEEDED(up->Map(0, nullptr, &ptr))) { memcpy(ptr, data.data(), data.size()); up->Unmap(0, nullptr); }

        list->Reset(alloc.Get(), nullptr);
        list->CopyBufferRegion(r.Get(), 0, up.Get(), 0, bytes);
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = r.Get(); b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        list->ResourceBarrier(1, &b);
        list->Close();
        ID3D12CommandList* lists[] = { list.Get() };
        queue->ExecuteCommandLists(1, lists);
        Wait();
        return r;
    }
};

std::vector<char> ReadShaderBytes(const wchar_t* name)
{
    auto installed = winrt::Windows::ApplicationModel::Package::Current().InstalledLocation().Path();
    std::wstring path(installed.c_str());
    path += L"\\shaders\\";
    path += name;
    std::ifstream f(path.c_str(), std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

ComPtr<ID3D12PipelineState> MakePipeline(Gpu& g, const wchar_t* name)
{
    auto cso = ReadShaderBytes(name);
    if (cso.empty()) return nullptr;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
    d.pRootSignature = g.root.Get();
    d.CS.pShaderBytecode = cso.data();
    d.CS.BytecodeLength = cso.size();
    ComPtr<ID3D12PipelineState> pso;
    if (FAILED(g.dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso;
}

struct Result { double gpu_sum = 0; double cpu_sum = 0; double err = 0; double rel = 0; double gbs = 0; bool ok = false; };

Result TestOne(Gpu& g, const std::string& type, const wchar_t* shader)
{
    Result r;
    size_t bb = quant::BlockBytes(type);
    const int blocks = 64;
    auto input = quant::MakeInput(256);
    std::vector<uint8_t> wbytes;
    std::vector<float> cpuOut(256);
    double cpuSum = 0;
    for (int i = 0; i < blocks; ++i)
    {
        auto blk = quant::MakeBlock(type, (uint64_t)(i + 1) * 7919, bb);
        wbytes.insert(wbytes.end(), blk.begin(), blk.end());
        quant::Dequant(type, blk.data(), cpuOut.data());
        cpuSum += (type == "Q8_0")
            ? quant::DotAVX2(cpuOut.data(), input.data(), 32)
            : quant::DotAVX2(cpuOut.data(), input.data(), 256);
    }
    r.cpu_sum = cpuSum;

    std::vector<uint8_t> ibytes(input.size() * 4);
    memcpy(ibytes.data(), input.data(), ibytes.size());
    auto wbuf = g.DefaultBuffer(wbytes, D3D12_RESOURCE_FLAG_NONE, true);
    auto ibuf = g.DefaultBuffer(ibytes, D3D12_RESOURCE_FLAG_NONE, true);
    auto obuf = g.DefaultBuffer(std::vector<uint8_t>(64), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, false);

    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = 64; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb;
    if (FAILED(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) return r;

    auto pso = MakePipeline(g, shader);
    if (!pso) return r;

    auto cl = g.list.Get();
    cl->Reset(g.alloc.Get(), nullptr);
    cl->SetComputeRootSignature(g.root.Get());
    cl->SetPipelineState(pso.Get());
    cl->SetComputeRootShaderResourceView(0, wbuf->GetGPUVirtualAddress());
    cl->SetComputeRootShaderResourceView(1, ibuf->GetGPUVirtualAddress());
    cl->SetComputeRootUnorderedAccessView(2, obuf->GetGPUVirtualAddress());
    g.SetParams(cl, blocks, 110, 1);
    D3D12_RESOURCE_BARRIER b0{};
    b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b0.Transition.pResource = obuf.Get(); b0.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    b0.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    cl->ResourceBarrier(1, &b0);
    const int iters = 100;
    for (int it = 0; it < iters; ++it)
    {
        cl->Dispatch(1, 1, 1);
        D3D12_RESOURCE_BARRIER ub{};
        ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        ub.UAV.pResource = obuf.Get();
        cl->ResourceBarrier(1, &ub);
    }
    D3D12_RESOURCE_BARRIER b1{};
    b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b1.Transition.pResource = obuf.Get(); b1.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b1.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    cl->ResourceBarrier(1, &b1);
    cl->CopyBufferRegion(rb.Get(), 0, obuf.Get(), 0, 64);
    cl->Close();

    LARGE_INTEGER f0{}, f1{}, freq{};
    QueryPerformanceCounter(&f0);
    ID3D12CommandList* lists[] = { cl };
    g.queue->ExecuteCommandLists(1, lists);
    g.Wait();
    QueryPerformanceCounter(&f1);
    QueryPerformanceFrequency(&freq);
    double sec = double(f1.QuadPart - f0.QuadPart) / double(freq.QuadPart);

    float out = 0;
    void* ptr = nullptr;
    D3D12_RANGE range{0, 64};
    if (SUCCEEDED(rb->Map(0, &range, &ptr)))
    {
        if (ptr) out = *(float*)ptr;
        D3D12_RANGE empty{64, 0};
        rb->Unmap(0, &empty);
    }
    r.gpu_sum = out;
    r.err = fabs(out - (float)cpuSum);
    r.rel = r.err / (fabs(cpuSum) + 1e-6);
    r.gbs = sec > 0 ? (double)(blocks * bb * 100) / sec / 1e9 : 0;
    r.ok = r.rel < 0.02;
    return r;
}

struct FullResult { double gbs = 0; double ms = 0; double err = 0; double gpu = 0; double cpu = 0; double d0 = 0, d1 = 0, acc0 = 0, acc1 = 0; bool ok = false; };

FullResult TestFullCU(Gpu& g)
{
    FullResult r;
    const int rows = 4096, blocksPerRow = 48;
    auto input = quant::MakeInput(12288);
    std::vector<uint8_t> wbytes;
    wbytes.reserve((size_t)rows * blocksPerRow * 110);
    for (int i = 0; i < rows * blocksPerRow; ++i)
    {
        auto b = quant::MakeBlock("Q3_K", (uint64_t)(i + 1) * 7919, 110);
        wbytes.insert(wbytes.end(), b.begin(), b.end());
    }
    std::vector<float> ref(256);
    double cpu0 = 0;
    for (int k = 0; k < blocksPerRow; ++k)
    {
        quant::Dequant("Q3_K", wbytes.data() + (size_t)k * 110, ref.data());
        cpu0 += quant::DotAVX2(ref.data(), input.data() + k * 256, 256);
    }

    std::vector<uint8_t> ibytes(input.size() * 4);
    memcpy(ibytes.data(), input.data(), ibytes.size());
    auto wbuf = g.DefaultBuffer(wbytes, D3D12_RESOURCE_FLAG_NONE, true);
    auto ibuf = g.DefaultBuffer(ibytes, D3D12_RESOURCE_FLAG_NONE, true);
    auto obuf = g.DefaultBuffer(std::vector<uint8_t>((rows + 16) * 4), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, false);
    auto pso = MakePipeline(g, L"q3k_full.cso");
    if (!pso) return r;

    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = (rows + 16) * 4; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb;
    if (FAILED(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) return r;

    // Warm-up dispatch (not timed).
    {
        auto wc = g.list.Get();
        wc->Reset(g.alloc.Get(), nullptr);
        wc->SetComputeRootSignature(g.root.Get());
        wc->SetPipelineState(pso.Get());
        wc->SetComputeRootShaderResourceView(0, wbuf->GetGPUVirtualAddress());
        wc->SetComputeRootShaderResourceView(1, ibuf->GetGPUVirtualAddress());
        wc->SetComputeRootUnorderedAccessView(2, obuf->GetGPUVirtualAddress());
        g.SetParams(wc, rows, 110, 1);
        D3D12_RESOURCE_BARRIER wb{};
        wb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        wb.Transition.pResource = obuf.Get(); wb.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        wb.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        wc->ResourceBarrier(1, &wb);
        wc->Dispatch(rows, 1, 1);
        D3D12_RESOURCE_BARRIER wb2{};
        wb2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        wb2.Transition.pResource = obuf.Get(); wb2.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        wb2.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        wc->ResourceBarrier(1, &wb2);
        wc->Close();
        ID3D12CommandList* wl[] = { wc };
        g.queue->ExecuteCommandLists(1, wl);
        g.Wait();
    }

    auto cl = g.list.Get();
    cl->Reset(g.alloc.Get(), nullptr);
    cl->SetComputeRootSignature(g.root.Get());
    cl->SetPipelineState(pso.Get());
    cl->SetComputeRootShaderResourceView(0, wbuf->GetGPUVirtualAddress());
    cl->SetComputeRootShaderResourceView(1, ibuf->GetGPUVirtualAddress());
    cl->SetComputeRootUnorderedAccessView(2, obuf->GetGPUVirtualAddress());
    g.SetParams(cl, rows, 110, 1);
    D3D12_RESOURCE_BARRIER b0{};
    b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b0.Transition.pResource = obuf.Get(); b0.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    b0.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    cl->ResourceBarrier(1, &b0);
    const int iters = 100;
    for (int it = 0; it < iters; ++it)
    {
        cl->Dispatch(rows, 1, 1);
        D3D12_RESOURCE_BARRIER ub{};
        ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub.UAV.pResource = obuf.Get();
        cl->ResourceBarrier(1, &ub);
    }
    D3D12_RESOURCE_BARRIER b1{};
    b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b1.Transition.pResource = obuf.Get(); b1.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b1.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    cl->ResourceBarrier(1, &b1);
    cl->CopyBufferRegion(rb.Get(), 0, obuf.Get(), 0, (rows + 16) * 4);
    cl->Close();

    LARGE_INTEGER a{}, b{}, freq{};
    QueryPerformanceCounter(&a);
    ID3D12CommandList* lists[] = { cl };
    g.queue->ExecuteCommandLists(1, lists);
    g.Wait();
    QueryPerformanceCounter(&b);
    QueryPerformanceFrequency(&freq);
    double sec = double(b.QuadPart - a.QuadPart) / double(freq.QuadPart);
    float first = 0;
    void* ptr = nullptr;
    D3D12_RANGE range{0, (UINT64)(rows + 16) * 4};
    if (SUCCEEDED(rb->Map(0, &range, &ptr)))
    {
        if (ptr)
        {
            first = ((float*)ptr)[0];
            r.d0 = ((float*)ptr)[4096]; r.d1 = ((float*)ptr)[4097];
            r.acc0 = ((float*)ptr)[4104]; r.acc1 = ((float*)ptr)[4105];
        }
        D3D12_RANGE empty{ (UINT64)(rows + 16) * 4, 0 };
        rb->Unmap(0, &empty);
    }
    r.gbs = sec > 0 ? (double)wbytes.size() * iters / sec / 1e9 : 0;
    r.ms = sec * 1000.0 / iters;
    r.gpu = first; r.cpu = cpu0;
    r.err = fabs((double)first - cpu0);
    r.ok = r.err / (fabs(cpu0) + 1e-6) < 1e-4;
    return r;
}

static double DotFMA(const float* a, const float* b, int n)
{
    __m256 s = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(a+i), _mm256_loadu_ps(b+i), s);
    alignas(32) float t[8]; _mm256_store_ps(t, s);
    double total = 0; for (int k=0;k<8;++k) total += t[k];
    for (; i<n; ++i) total += (double)a[i]*b[i];
    return total;
}

struct VocabResult { double ms1 = 0, ms4 = 0, ms6 = 0, ms8 = 0; double gbs6 = 0; int cores = 0; bool ok = false; bool avx2 = false; bool debug = false; double raw_gbs = 0; };

VocabResult TestFullVocabLmHead()
{
    VocabResult r;
    r.cores = (int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    const int vocab = 248320, dim = 4096, blocksPerRow = 16;
    const size_t bytes = (size_t)vocab * blocksPerRow * 210;
    uint8_t* data = (uint8_t*)VirtualAllocFromApp(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!data) return r;
    auto one = quant::MakeBlock("Q6_K", 424242, 210);
    for (size_t off = 0; off < bytes; off += 210) memcpy(data + off, one.data(), 210);
    auto input = quant::MakeInput(dim);
    r.avx2 =
#ifdef __AVX2__
        true;
#else
        false;
#endif
    r.debug =
#ifdef _DEBUG
        true;
#else
        false;
#endif

    LARGE_INTEGER a{}, b{}, freq{};
    QueryPerformanceFrequency(&freq);

    // Raw CPU RAM bandwidth over the exact 834 MB buffer, 6 threads, AVX2 256-bit loads.
    {
        const int nth = 6;
        std::atomic<int> done{0};
        uint64_t sums[8] = {};
        std::vector<std::thread> ths;
        for (int t = 0; t < nth; ++t)
            ths.emplace_back([&, t]()
            {
                uint64_t begin = (bytes / nth / 32) * t * 32;
                uint64_t end = (bytes / nth / 32) * (t + 1) * 32;
                __m256i acc = _mm256_setzero_si256();
                for (uint64_t p = begin; p < end; p += 32)
                    acc = _mm256_add_epi64(acc, _mm256_loadu_si256((const __m256i*)(data + p)));
                alignas(32) uint64_t tmp[4]; _mm256_store_si256((__m256i*)tmp, acc);
                sums[t] = tmp[0] + tmp[1] + tmp[2] + tmp[3];
                done.fetch_add(1);
            });
        QueryPerformanceCounter(&a);
        while (done.load() < nth) std::this_thread::yield();
        QueryPerformanceCounter(&b);
        for (auto& th : ths) th.join();
        double sec = double(b.QuadPart - a.QuadPart) / double(freq.QuadPart);
        volatile uint64_t sink = sums[0]; (void)sink;
        r.raw_gbs = sec > 0 ? (double)bytes / sec / 1e9 : 0;
    }

    std::vector<lmhead::avx2::block_q8_K> xq(dim / 256);
    lmhead::avx2::quantize_q8_K(input.data(), xq.data(), dim);
    auto timed = [&](int n) -> double
    {
        lmhead::avx2::Dispatch pool(n);
        for (int i = 0; i < 10; ++i)
        {
            volatile double sink = pool.run(data, xq.data(), vocab, blocksPerRow, nullptr);
            (void)sink;
        }
        QueryPerformanceCounter(&a);
        volatile double sink = pool.run(data, xq.data(), vocab, blocksPerRow, nullptr);
        QueryPerformanceCounter(&b);
        (void)sink;
        return double(b.QuadPart - a.QuadPart) * 1000.0 / double(freq.QuadPart);
    };
    r.ms1 = timed(1);
    r.ms4 = timed(4);
    r.ms6 = timed(6);
    r.ms8 = timed(8);
    r.gbs6 = r.ms6 > 0 ? (double)bytes / (r.ms6 / 1000.0) / 1e9 : 0;
    r.ok = std::min(r.ms6, r.ms8) <= 45.0;
    VirtualFree(data, 0, MEM_RELEASE);
    return r;
}

struct CeilResult { double max_gib = 0; bool ok = false; };

CeilResult TestGpuCeiling(Gpu& g)
{
    CeilResult r;
    void* cpu = VirtualAllocFromApp(nullptr, 437u * 1024u * 1024u, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (cpu) memset(cpu, 0x5a, 1024);
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    std::vector<ComPtr<ID3D12Resource>> held;
    const uint64_t step = 256ull * 1024 * 1024;
    for (uint64_t total = step; total <= (uint64_t)(4.35 * 1024 * 1024 * 1024); total += step)
    {
        rd.Width = step;
        ComPtr<ID3D12Resource> res;
        HRESULT hr = g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
        if (FAILED(hr)) break;
        held.push_back(res);
        r.max_gib = (double)held.size() * 256.0 / 1024.0;
    }
    held.clear();
    if (cpu) VirtualFree(cpu, 0, MEM_RELEASE);
    r.ok = r.max_gib >= 3.90; // mission cap: 3.90 GiB with scratch included
    return r;
}

struct RawResult { double gbs = 0; double ms = 0; };

RawResult TestRawBW(Gpu& g)
{
    RawResult r;
    const int rows = 4096;
    std::vector<uint8_t> wbytes((size_t)(rows + 16) * 48 * 110);
    auto blk = quant::MakeBlock("Q3_K", 99991, 110);
    for (size_t i = 0; i < wbytes.size(); i += 110) memcpy(wbytes.data() + i, blk.data(), 110);
    auto wbuf = g.DefaultBuffer(wbytes, D3D12_RESOURCE_FLAG_NONE, true);
    auto obuf = g.DefaultBuffer(std::vector<uint8_t>((rows + 16) * 4), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, false);
    auto pso = MakePipeline(g, L"raw_bw_probe.cso");
    if (!pso) return r;

    auto cl = g.list.Get();
    cl->Reset(g.alloc.Get(), nullptr);
    cl->SetComputeRootSignature(g.root.Get());
    cl->SetPipelineState(pso.Get());
    cl->SetComputeRootShaderResourceView(0, wbuf->GetGPUVirtualAddress());
    cl->SetComputeRootUnorderedAccessView(2, obuf->GetGPUVirtualAddress());
    g.SetParams(cl, rows, 110, 1);
    D3D12_RESOURCE_BARRIER b0{};
    b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b0.Transition.pResource = obuf.Get(); b0.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    b0.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    cl->ResourceBarrier(1, &b0);
    const int iters = 100;
    for (int i = 0; i < iters; ++i) cl->Dispatch(rows, 1, 1); // no inter-dispatch UAV barriers
    D3D12_RESOURCE_BARRIER b1{};
    b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b1.Transition.pResource = obuf.Get(); b1.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b1.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    cl->ResourceBarrier(1, &b1);
    cl->Close();

    LARGE_INTEGER a{}, b{}, freq{};
    QueryPerformanceCounter(&a);
    ID3D12CommandList* lists[] = { cl };
    g.queue->ExecuteCommandLists(1, lists);
    g.Wait();
    QueryPerformanceCounter(&b);
    QueryPerformanceFrequency(&freq);
    double sec = double(b.QuadPart - a.QuadPart) / double(freq.QuadPart);
    r.gbs = sec > 0 ? (double)wbytes.size() * iters / sec / 1e9 : 0;
    r.ms = sec * 1000.0 / iters;
    return r;
}

FullResult TestFullCUGeneric(Gpu& g, const std::string& type, const wchar_t* shader, uint32_t blockBytes)
{
    FullResult r;
    const int rows = 4096, blocksPerRow = 48, outSlots = rows + 16;
    const size_t wsize = (size_t)rows * blocksPerRow * blockBytes;
    auto input = quant::MakeInput(blocksPerRow * 256);
    std::vector<uint8_t> wbytes(wsize);
    for (size_t i = 0; i < wbytes.size() / blockBytes; ++i)
    {
        auto b = quant::MakeBlock(type, (uint64_t)(i + 1) * 7919, blockBytes);
        memcpy(wbytes.data() + i * blockBytes, b.data(), blockBytes);
    }
    std::vector<float> ref(256);
    double cpu0 = 0;
    const int elemsPerBlock = (type == "Q8_0") ? 32 : 256;
    for (int k = 0; k < blocksPerRow; ++k)
    {
        std::fill(ref.begin(), ref.end(), 0.0f);
        quant::Dequant(type, wbytes.data() + (size_t)k * blockBytes, ref.data());
        cpu0 += quant::DotAVX2(ref.data(), input.data() + k * 256, elemsPerBlock);
    }
    r.cpu = cpu0;

    std::vector<uint8_t> ibytes(input.size() * 4);
    memcpy(ibytes.data(), input.data(), ibytes.size());
    auto wbuf = g.DefaultBuffer(wbytes, D3D12_RESOURCE_FLAG_NONE, true);
    auto ibuf = g.DefaultBuffer(ibytes, D3D12_RESOURCE_FLAG_NONE, true);
    auto obuf = g.DefaultBuffer(std::vector<uint8_t>(outSlots * 4), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, false);
    auto pso = MakePipeline(g, shader);
    if (!pso) return r;

    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = (UINT64)outSlots * 4; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> rb;
    if (FAILED(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) return r;

    auto build_list = [&]()
    {
        auto cl = g.list.Get();
        cl->Reset(g.alloc.Get(), nullptr);
        cl->SetComputeRootSignature(g.root.Get());
        cl->SetPipelineState(pso.Get());
        cl->SetComputeRootShaderResourceView(0, wbuf->GetGPUVirtualAddress());
        cl->SetComputeRootShaderResourceView(1, ibuf->GetGPUVirtualAddress());
        cl->SetComputeRootUnorderedAccessView(2, obuf->GetGPUVirtualAddress());
        g.SetParams(cl, rows, blockBytes, 1);
        D3D12_RESOURCE_BARRIER b0{};
        b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b0.Transition.pResource = obuf.Get(); b0.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
        b0.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        cl->ResourceBarrier(1, &b0);
        const int iters = 100;
        for (int i = 0; i < iters; ++i) cl->Dispatch(rows, 1, 1);
        D3D12_RESOURCE_BARRIER b1{};
        b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b1.Transition.pResource = obuf.Get(); b1.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        b1.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        cl->ResourceBarrier(1, &b1);
        cl->CopyBufferRegion(rb.Get(), 0, obuf.Get(), 0, (UINT64)outSlots * 4);
        cl->Close();
    };
    VLog("verify build list");
    build_list();
    ID3D12CommandList* wl[] = { g.list.Get() };
    g.queue->ExecuteCommandLists(1, wl); g.Wait(); // warm-up
    VLog("verify warmup done");

    build_list();
    LARGE_INTEGER a{}, b{}, freq{};
    QueryPerformanceCounter(&a);
    g.queue->ExecuteCommandLists(1, wl);
    g.Wait();
    VLog("verify timed done");
    QueryPerformanceCounter(&b);
    QueryPerformanceFrequency(&freq);
    double sec = double(b.QuadPart - a.QuadPart) / double(freq.QuadPart);
    void* ptr = nullptr;
    D3D12_RANGE range{0, (UINT64)outSlots * 4};
    if (SUCCEEDED(rb->Map(0, &range, &ptr)))
    {
        if (ptr)
        {
            float* f = (float*)ptr;
            r.gpu = f[0]; r.d0 = f[4096]; r.d1 = f[4097]; r.acc0 = f[4104]; r.acc1 = f[4105];
        }
        D3D12_RANGE empty{ (UINT64)outSlots * 4, 0 };
        rb->Unmap(0, &empty);
    }
    r.ms = sec * 1000.0 / 100.0;
    r.gbs = sec > 0 ? (double)wsize * 100 / sec / 1e9 : 0;
    r.err = fabs(r.gpu - cpu0);
    r.ok = r.err / (fabs(cpu0) + 1e-6) < 1e-6;
    return r;
}

void AppendResult(std::ostringstream& os, const char* name, const Result& r, bool first)
{
    if (!first) os << ",";
    os << "\"" << name << "\":{\"gpu\":" << r.gpu_sum
       << ",\"cpu\":" << r.cpu_sum
       << ",\"max_abs_err\":" << r.err
       << ",\"rel_l2_err\":" << r.rel
       << ",\"gbs\":" << r.gbs
       << ",\"pass\":" << (r.ok ? "true" : "false") << "}";
}

}

std::string RunKernelVerification()
{
    VLog("verify begin");
    std::ostringstream os;
    Gpu g;
    if (!g.Init())
    {
        os << "{\"error\":\"D3D12 init failed\"}";
        return os.str();
    }
    struct Case { const char* name; const char* type; const wchar_t* shader; };
    const Case cases[] = {
        {"Q3_K","Q3_K",L"q3k_gemv.cso"},
        {"Q4_K","Q4_K",L"q4k_gemv.cso"},
        {"Q5_K","Q5_K",L"q5k_gemv.cso"},
        {"Q6_K","Q6_K",L"q6k_gemv.cso"},
        {"Q8_0","Q8_0",L"q8_0_gemv.cso"},
        {"F32","F32",L"f32_gemv.cso"},
    };
    os << "{\"shaders\":{";
    bool first = true;
    for (const auto& c : cases)
    {
        std::string m = std::string("verify ") + c.name + " begin";
        VLog(m.c_str());
        auto r = TestOne(g, c.type, c.shader);
        m = std::string("verify ") + c.name + " done pass=" + (r.ok ? "1" : "0");
        VLog(m.c_str());
        AppendResult(os, c.name, r, first);
        first = false;
    }
    os << "},";

    VLog("verify CPU tests begin");
    VLog("verify q3 embedding begin");
    auto input = quant::MakeInput(256);
    auto q3 = quant::MakeBlock("Q3_K", 12345, quant::BlockBytes("Q3_K"));
    LARGE_INTEGER a{}, b{}, freq{};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&a);
    double emb = 0;
    for (int i = 0; i < 10000; ++i) emb += quant::Q3KRowDotAVX2(q3.data(), input.data(), 256);
    QueryPerformanceCounter(&b);
    double emb_ms = double(b.QuadPart - a.QuadPart) * 1000.0 / double(freq.QuadPart) / 10000.0;
    VLog("verify q6 pool begin");

    std::vector<uint8_t> q6rows;
    for (int i = 0; i < 1024; ++i)
    {
        auto blk = quant::MakeBlock("Q6_K", (uint64_t)(i + 1) * 104729, quant::BlockBytes("Q6_K"));
        q6rows.insert(q6rows.end(), blk.begin(), blk.end());
    }
    double lm_ms = 0;
    double lm = quant::Q6KMatVecPoolMT(q6rows.data(), input.data(), 1024, 256, &lm_ms);

    os << "\"cpu\":{\"q3k_embedding_ms\":" << emb_ms
       << ",\"q6k_lm_head_ms_per_row\":" << lm_ms
       << ",\"lm_sample_sum\":" << lm << "},";
    VLog("verify full-CU begin");
    struct FullCase { const char* name; const char* type; const wchar_t* shader; uint32_t bb; };
    const FullCase fcases[] = {
        {"Q3_K","Q3_K",L"q3k_full.cso",110},
        {"Q4_K","Q4_K",L"q4k_full.cso",144},
        {"Q5_K","Q5_K",L"q5k_full.cso",176},
        {"Q6_K","Q6_K",L"q6k_full.cso",210},
        {"Q8_0","Q8_0",L"q8_0_full.cso",34},
        {"F32","F32",L"f32_full.cso",1024},
    };
    os << "\"full_cu\":{";
    bool ff = true;
    for (const auto& fc : fcases)
    {
        std::string msg = std::string("verify full-CU ") + fc.name + " begin";
        VLog(msg.c_str());
        auto fr = TestFullCUGeneric(g, fc.type, fc.shader, fc.bb);
        if (!ff) os << ","; ff = false;
        os << "\"" << fc.name << "\":{\"gbs\":" << fr.gbs
           << ",\"ms_per_dispatch\":" << fr.ms
           << ",\"gpu\":" << fr.gpu << ",\"cpu\":" << fr.cpu
           << ",\"max_abs_err\":" << fr.err
           << ",\"rel_l2_err\":" << (fr.err / (fabs(fr.cpu) + 1e-6))
           << ",\"pass\":" << (fr.ok ? "true" : "false") << "}";
    }
    os << "},";
    VLog("verify raw bw begin");
    auto rr = TestRawBW(g);
    os << "\"raw_bw_probe\":{\"gbs\":" << rr.gbs << ",\"ms_per_dispatch\":" << rr.ms << "},";
    VLog("verify full vocab lm_head begin");
    auto vr = TestFullVocabLmHead();
    os << "\"lm_head_full\":{\"cores\":" << vr.cores
       << ",\"avx2\":" << (vr.avx2 ? "true" : "false")
       << ",\"debug\":" << (vr.debug ? "true" : "false")
       << ",\"raw_gbs\":" << vr.raw_gbs
       << ",\"ms_1\":" << vr.ms1 << ",\"ms_4\":" << vr.ms4 << ",\"ms_6\":" << vr.ms6 << ",\"ms_8\":" << vr.ms8
       << ",\"gbs_6\":" << vr.gbs6
       << ",\"pass\":" << (vr.ok ? "true" : "false") << "},";
    auto cr = TestGpuCeiling(g);
    os << "\"gpu_ceiling\":{\"max_gib\":" << cr.max_gib
       << ",\"pass\":" << (cr.ok ? "true" : "false") << "}";
    VLog("verify done");
    os << "}";
    return os.str();
}
