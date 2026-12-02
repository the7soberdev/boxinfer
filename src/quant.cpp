#include "quant.h"
#include <windows.h>
#include <immintrin.h>
#include <algorithm>

namespace quant {

size_t BlockBytes(const std::string& type)
{
    if (type == "Q3_K") return 110;
    if (type == "Q4_K") return 144;
    if (type == "Q5_K") return 176;
    if (type == "Q6_K") return 210;
    if (type == "Q8_0") return 34;
    if (type == "F32") return 1024;
    return 0;
}

std::vector<float> MakeInput(int n)
{
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) v[i] = (float)(0.01 * ((i * 37) % 101) - 0.5);
    return v;
}

std::vector<uint8_t> MakeBlock(const std::string& type, uint64_t seed, size_t bytes)
{
    std::vector<uint8_t> b(bytes);
    uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (size_t i = 0; i < bytes; ++i) { x = x * 6364136223846793005ull + 1442695040888963407ull; b[i] = (uint8_t)(x >> 33); }
    // Replace random half scales (often NaN/Inf) with a finite 0.25.
    auto set_half = [&](size_t off) { if (off + 2 <= b.size()) { b[off] = 0x00; b[off + 1] = 0x38; } };
    if (type == "Q3_K") set_half(108);
    else if (type == "Q4_K" || type == "Q5_K") { set_half(0); set_half(2); }
    else if (type == "Q6_K") set_half(208);
    else if (type == "Q8_0") set_half(0);
    else if (type == "F32")
    {
        for (int i = 0; i < 256; ++i)
        {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            float v = (float)((x % 2001) - 1000) / 1000.0f;
            uint32_t bits; memcpy(&bits, &v, 4);
            memcpy(b.data() + i * 4, &bits, 4);
        }
    }
    return b;
}

size_t Dequant(const std::string& type, const uint8_t* p, float* out)
{
    if (type == "F32") { memcpy(out, p, 1024); return 1024; }
    if (type == "Q8_0")
    {
        float d = HalfToFloat(RD16(p));
        const int8_t* q = (const int8_t*)(p + 2);
        for (int i = 0; i < QK; ++i) out[i] = (float)q[i] * d;
        return 34;
    }
    if (type == "Q3_K")
    {
        const uint8_t* hm = p;
        const uint8_t* q = p + 32;
        uint32_t aux[4] = {0,0,0,0};
        memcpy(aux, p + 96, 12);
        const int8_t* sc = (const int8_t*)aux;
        float d_all = HalfToFloat(RD16(p + 108));
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        int is = 0;
        uint8_t m = 1;
        for (int n = 0; n < QK; n += 128)
        {
            int shift = 0;
            for (int j = 0; j < 4; ++j)
            {
                float dl = d_all * (float)(sc[is++] - 32);
                for (int l = 0; l < 16; ++l)
                {
                    int v = (int)((q[l + 0] >> shift) & 3);
                    out[n + j * 32 + l] = dl * ((float)v - ((hm[l + 0] & m) ? 0.f : 4.f));
                }
                dl = d_all * (float)(sc[is++] - 32);
                for (int l = 0; l < 16; ++l)
                {
                    int v = (int)((q[l + 16] >> shift) & 3);
                    out[n + j * 32 + 16 + l] = dl * ((float)v - ((hm[l + 16] & m) ? 0.f : 4.f));
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
        return 110;
    }
    if (type == "Q4_K" || type == "Q5_K")
    {
        float d = HalfToFloat(RD16(p));
        float mn = HalfToFloat(RD16(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qh = (type == "Q5_K") ? (p + 16) : nullptr;
        const uint8_t* qs = (type == "Q5_K") ? (p + 48) : (p + 16);
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK; j += 64)
        {
            uint8_t sc, m;
            GetScaleMin(is + 0, scales, sc, m);
            float d1 = d * (float)sc, m1 = mn * (float)m;
            GetScaleMin(is + 1, scales, sc, m);
            float d2 = d * (float)sc, m2 = mn * (float)m;
            for (int l = 0; l < 32; ++l)
            {
                float q0 = (float)(qs[l] & 0xF);
                float q1 = (float)(qs[l] >> 4);
                if (qh) { q0 += (qh[l] & u1) ? 16.f : 0.f; q1 += (qh[l] & u2) ? 16.f : 0.f; }
                out[j + l] = d1 * q0 - m1;
                out[j + 32 + l] = d2 * q1 - m2;
            }
            qs += 32;
            is += 2;
            u1 <<= 2; u2 <<= 2;
        }
        return type == "Q4_K" ? 144 : 176;
    }
    if (type == "Q6_K")
    {
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* sc = (const int8_t*)(p + 192);
        float d = HalfToFloat(RD16(p + 208));
        for (int n = 0; n < QK; n += 128)
        {
            for (int l = 0; l < 32; ++l)
            {
                int is = l / 16;
                int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[n + l + 0] = d * (float)sc[is + 0] * (float)q1;
                out[n + l + 32] = d * (float)sc[is + 2] * (float)q2;
                out[n + l + 64] = d * (float)sc[is + 4] * (float)q3;
                out[n + l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
        return 210;
    }
    return 0;
}

double DotAVX2(const float* a, const float* b, int n)
{
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, sum);
    double total = 0;
    for (int k = 0; k < 8; ++k) total += tmp[k];
    for (; i < n; ++i) total += (double)a[i] * b[i];
    return total;
}

double Q3KRowDotAVX2(const uint8_t* block, const float* input, int n)
{
    alignas(64) float row[QK];
    Dequant("Q3_K", block, row);
    return DotAVX2(row, input, n);
}

double Q6KMatVecAVX2(const uint8_t* blocks, const float* input, int rows, int n, double* ms)
{
    double total = 0;
    for (int r = 0; r < rows; ++r)
    {
        alignas(64) float row[QK];
        Dequant("Q6_K", blocks + (size_t)r * 210, row);
        total += DotAVX2(row, input, n);
    }
    if (ms) *ms = 0;
    return total;
}

class LmHeadPool
{
public:
    static constexpr int THREADS = 6;
    LmHeadPool() : done(THREADS)
    {
        for (int t = 0; t < THREADS; ++t)
            threads.emplace_back([this, t]() { Worker(t); });
    }
    ~LmHeadPool()
    {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        for (auto& th : threads) if (th.joinable()) th.join();
    }

    double Run(const uint8_t* blocks_, const float* input_, int rows_, int n_)
    {
        blocks = blocks_; input = input_; rows = rows_; n = n_;
        done.store(0, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < THREADS) std::this_thread::yield();
        double total = 0;
        for (double v : partials) total += v;
        return total;
    }

private:
    void Worker(int t)
    {
        int seen = 0;
        while (!stop.load(std::memory_order_acquire))
        {
            int g = gen.load(std::memory_order_acquire);
            if (g == seen) { std::this_thread::yield(); continue; }
            seen = g;
            int begin = (rows * t) / THREADS;
            int end = (rows * (t + 1)) / THREADS;
            double sum = 0;
            const uint8_t* b = blocks;
            const float* inp = input;
            int nn = n;
            for (int r = begin; r < end; ++r)
            {
                alignas(64) float row[QK];
                Dequant("Q6_K", b + (size_t)r * 210, row);
                sum += DotAVX2(row, inp, nn);
            }
            partials[t] = sum;
            done.fetch_add(1, std::memory_order_release);
        }
    }

    std::vector<std::thread> threads;
    std::atomic<bool> stop{ false };
    std::atomic<int> gen{ 0 };
    std::atomic<int> done;
    int rows = 0, n = 0;
    const uint8_t* blocks = nullptr;
    const float* input = nullptr;
    double partials[THREADS]{};
};

double Q6KMatVecPoolMT(const uint8_t* blocks, const float* input, int rows, int n, double* ms)
{
    static LmHeadPool pool;
    LARGE_INTEGER a{}, b{}, freq{};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&a);
    double total = pool.Run(blocks, input, rows, n);
    QueryPerformanceCounter(&b);
    if (ms) *ms = double(b.QuadPart - a.QuadPart) * 1000.0 / double(freq.QuadPart) / (double)rows;
    return total;
}

}
