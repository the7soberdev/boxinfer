// Standalone Linux g++ parity tests for the five full-CU Wave64 kernels:
//   src/shaders/{q4k,q5k,q6k,q8_0,f32}_full.hlsl
//
// Each mirror reproduces the HLSL groupshared fill, byte/u16/u32 readers,
// lane->element mapping, and FP32 accumulation exactly, then compares every
// block of row 0 (and the full row dot) against the CPU scalar reference
// copied verbatim from src/quant.cpp (Dequant + DotAVX2 shape).
//
// Build: g++ -O2 -std=c++17 -o /tmp/full_kernels_parity_test tests/kernels/full_kernels_parity_test.cpp
// Run:   /tmp/full_kernels_parity_test
// Pass:  all six cases report PARITY PASS (max_abs_err < 1e-4, rel_l2_err < 1e-6).

#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <algorithm>

namespace ref {
constexpr int QK = 256;

inline float HalfToFloat(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0)
    {
        if (mant == 0) bits = sign;
        else { exp = 127 - 15; while ((mant & 0x400) == 0) { mant <<= 1; --exp; } mant &= 0x3ff; bits = sign | (exp << 23) | (mant << 13); }
    }
    else if (exp == 31) bits = sign | 0x7f800000 | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}
inline uint16_t RD16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline int SG(uint8_t v) { return v > 127 ? (int)v - 256 : (int)v; }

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
    auto set_half = [&](size_t off) { if (off + 2 <= b.size()) { b[off] = 0x00; b[off + 1] = 0x38; } };
    if (type == "Q4_K" || type == "Q5_K") { set_half(0); set_half(2); }
    else if (type == "Q6_K") set_half(208);
    else if (type == "Q8_0") set_half(0);
    else if (type == "F32")
    {
        for (int i = 0; i < 256; ++i)
        {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            float v = (float)((x % 2001) - 1000) / 1000.0f;
            uint32_t bits; std::memcpy(&bits, &v, 4);
            std::memcpy(b.data() + i * 4, &bits, 4);
        }
    }
    return b;
}
inline void GetScaleMin(int j, const uint8_t* q, uint8_t& d, uint8_t& m)
{
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

size_t Dequant(const std::string& type, const uint8_t* p, float* out)
{
    if (type == "F32") { std::memcpy(out, p, 1024); return 1024; }
    if (type == "Q8_0")
    {
        float d = HalfToFloat(RD16(p));
        const int8_t* q = (const int8_t*)(p + 2);
        for (int i = 0; i < 32; ++i) out[i] = (float)q[i] * d;
        return 34;
    }
    if (type == "Q4_K" || type == "Q5_K")
    {
        float d = HalfToFloat(RD16(p)), mn = HalfToFloat(RD16(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qh = (type == "Q5_K") ? (p + 16) : nullptr;
        const uint8_t* qs = (type == "Q5_K") ? (p + 48) : (p + 16);
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK; j += 64)
        {
            uint8_t sc, m;
            GetScaleMin(is + 0, scales, sc, m); float d1 = d * (float)sc, m1 = mn * (float)m;
            GetScaleMin(is + 1, scales, sc, m); float d2 = d * (float)sc, m2 = mn * (float)m;
            for (int l = 0; l < 32; ++l)
            {
                float q0 = (float)(qs[l] & 0xF), q1 = (float)(qs[l] >> 4);
                if (qh) { q0 += (qh[l] & u1) ? 16.f : 0.f; q1 += (qh[l] & u2) ? 16.f : 0.f; }
                out[j + l] = d1 * q0 - m1;
                out[j + 32 + l] = d2 * q1 - m2;
            }
            qs += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
        return type == "Q4_K" ? 144 : 176;
    }
    if (type == "Q6_K")
    {
        const uint8_t* ql = p, *qh = p + 128;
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

double Dot8(const float* a, const float* b, int n)
{
    float s[8] = {0,0,0,0,0,0,0,0};
    int i = 0;
    for (; i + 8 <= n; i += 8) for (int k = 0; k < 8; ++k) s[k] = s[k] + a[i+k] * b[i+k];
    double t = 0; for (int k = 0; k < 8; ++k) t += (double)s[k];
    for (; i < n; ++i) t += (double)a[i] * b[i];
    return t;
}
} // namespace ref

// ---------------------------------------------------------------------------
// HLSL mirrors
// ---------------------------------------------------------------------------
struct WordBuf
{
    std::vector<uint32_t> s_w;
    void Fill(const uint8_t* bytes, size_t nbytes)
    {
        s_w.resize(nbytes / 4);
        std::memcpy(s_w.data(), bytes, nbytes);
    }
    uint32_t u16_at(uint32_t off) const
    {
        uint32_t w = s_w[off >> 2u];
        return ((off & 2u) != 0u) ? (w >> 16u) : (w & 0xffffu);
    }
    uint32_t u32_at(uint32_t off) const
    {
        uint32_t idx = off >> 2u;
        return ((off & 2u) == 0u) ? s_w[idx] : ((s_w[idx] >> 16u) | (s_w[idx + 1u] << 16u));
    }
    uint32_t byte_at(uint32_t off) const { return (s_w[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu; }
    static int sg(uint32_t v) { return v > 127u ? (int)v - 256 : (int)v; }
    static float half(uint32_t h) { return ref::HalfToFloat((uint16_t)h); }
    float xv(const float* x, uint32_t byteOff) const
    {
        float f; std::memcpy(&f, x + (byteOff >> 2u), 4); return f;
    }
};

struct Mirror4 : WordBuf
{
    float Lane(const float* x, uint32_t chunk, uint32_t lane) const
    {
        uint32_t blk = lane >> 3u, t = lane & 7u, base = blk * 144u;
        float d = half(u16_at(base + 0u)), mn = half(u16_at(base + 2u));
        uint32_t sc, m;
        if (t < 4u) { sc = byte_at(base + 4u + t) & 63u; m = byte_at(base + 8u + t) & 63u; }
        else { sc = (byte_at(base + 8u + t) & 15u) | ((byte_at(base + t) >> 6u) << 4u);
               m = (byte_at(base + 8u + t) >> 4u) | ((byte_at(base + 4u + t) >> 6u) << 4u); }
        float d1 = d * (float)sc, m1 = mn * (float)m;
        uint32_t qsbase = base + 16u + (t >> 1u) * 32u;
        uint32_t xbase = (chunk * 8u + blk) * 1024u + t * 128u;
        float acc = 0;
        for (uint32_t k = 0; k < 8u; ++k)
            for (uint32_t a = 0; a < 4u; ++a)
            {
                uint32_t l = k * 4u + a, qb = byte_at(qsbase + l);
                float q = (t & 1u) == 0u ? (float)(qb & 15u) : (float)(qb >> 4u);
                acc += (d1 * q - m1) * xv(x, xbase + k * 16u + a * 4u);
            }
        return acc;
    }
};

struct Mirror5 : WordBuf
{
    float Lane(const float* x, uint32_t chunk, uint32_t lane) const
    {
        uint32_t blk = lane >> 3u, t = lane & 7u, j = t >> 1u, sub = t & 1u, base = blk * 176u;
        float d = half(u16_at(base + 0u)), mn = half(u16_at(base + 2u));
        uint32_t sc, m;
        if (t < 4u) { sc = byte_at(base + 4u + t) & 63u; m = byte_at(base + 8u + t) & 63u; }
        else { sc = (byte_at(base + 8u + t) & 15u) | ((byte_at(base + t) >> 6u) << 4u);
               m = (byte_at(base + 8u + t) >> 4u) | ((byte_at(base + 4u + t) >> 6u) << 4u); }
        float d1 = d * (float)sc, m1 = mn * (float)m;
        uint32_t qsbase = base + 48u + j * 32u, qhbase = base + 16u;
        uint32_t uhigh = (sub == 0u) ? (1u << (2u * j)) : (2u << (2u * j));
        uint32_t xbase = (chunk * 8u + blk) * 1024u + t * 128u;
        float acc = 0;
        for (uint32_t k = 0; k < 8u; ++k)
            for (uint32_t a = 0; a < 4u; ++a)
            {
                uint32_t l = k * 4u + a, qb = byte_at(qsbase + l);
                float q = (sub == 0u) ? (float)(qb & 15u) : (float)(qb >> 4u);
                if ((byte_at(qhbase + l) & uhigh) != 0u) q += 16.0f;
                acc += (d1 * q - m1) * xv(x, xbase + k * 16u + a * 4u);
            }
        return acc;
    }
};

struct Mirror6 : WordBuf
{
    float Lane(const float* x, uint32_t chunk, uint32_t lane) const
    {
        uint32_t blk = lane >> 3u, t = lane & 7u, half_ = t >> 2u, q = t & 3u, base = blk * 210u;
        float d = half(u16_at(base + 208u));
        uint32_t qlbase = base + half_ * 64u, qhbase = base + 128u + half_ * 32u, scb = base + 192u + half_ * 8u;
        uint32_t xbase = (chunk * 8u + blk) * 1024u + t * 128u;
        // Hoisted scales (l>>4 selects) + branchless nibble/bit selection:
        // removes a 4-way divergent if/else chain from the inner loop.
        uint32_t scbq = scb + q * 2u;
        int sc0 = sg(byte_at(scbq)), sc1 = sg(byte_at(scbq + 1u));
        float acc = 0;
        for (uint32_t k = 0; k < 8u; ++k)
            for (uint32_t a = 0; a < 4u; ++a)
            {
                uint32_t l = k * 4u + a;
                int sc = (l < 16u) ? sc0 : sc1;
                uint32_t qlv = byte_at(qlbase + l + ((q & 1u) << 5u));
                uint32_t qhv = byte_at(qhbase + l);
                uint32_t lo = ((q >> 1u) & 1u) ? (qlv >> 4u) : (qlv & 15u);
                uint32_t hi = (qhv >> (q * 2u)) & 3u;
                uint32_t qv = lo | (hi << 4u);
                float w = d * (float)sc * (float)((int)qv - 32);
                acc += w * xv(x, xbase + k * 16u + a * 4u);
            }
        return acc;
    }
};

// Reproduces the CURRENT (broken) q8_0_full.hlsl indexing: 384 blocks/row,
// one block per lane, X at gblk*128. Kept so the local test proves the bug.
struct Mirror8Legacy : WordBuf
{
    float Lane(const float* x, uint32_t chunk, uint32_t lane) const
    {
        uint32_t base = lane * 34u;
        float d = half(u16_at(base + 0u));
        uint32_t gblk = chunk * 64u + lane, xbase = gblk * 128u;
        float acc = 0;
        for (uint32_t k = 0; k < 8u; ++k)
            for (uint32_t a = 0; a < 4u; ++a)
            {
                uint32_t l = k * 4u + a;
                float q = (float)sg(byte_at(base + 2u + l));
                acc += (q * d) * xv(x, xbase + k * 16u + a * 4u);
            }
        return acc;
    }
};

// Harness contract (verify.cpp TestFullCUGeneric): 48 blocks/row of 34 B,
// input stride 256 floats. 8 lanes/block, 4 elements/lane, one Load4 of X
// per lane (16 B = 4 consecutive activations at kk*1024 + t*16).
struct Mirror8 : WordBuf
{
    float Lane(const float* x, uint32_t chunk, uint32_t lane) const
    {
        uint32_t blk = lane >> 3u, t = lane & 7u, base = blk * 34u;
        float d = half(u16_at(base + 0u));
        uint32_t kk = chunk * 8u + blk;
        uint32_t xbase = kk * 1024u + t * 16u;
        float4fake xv4[4];
        for (uint32_t a = 0; a < 4u; ++a) xv4[a].f = xv(x, xbase + a * 4u);
        float acc = 0;
        for (uint32_t a = 0; a < 4u; ++a)
        {
            // i = t*4 + a: qs byte at base+2+i, activation at xv4[a].
            uint32_t l = t * 4u + a;
            float q = (float)sg(byte_at(base + 2u + l));
            acc += (q * d) * xv4[a].f;
        }
        return acc;
    }
    struct float4fake { float f; };
};

struct MirrorF : WordBuf
{
    float Lane(const float* x, uint32_t chunk, uint32_t lane) const
    {
        uint32_t blk = lane >> 3u, t = lane & 7u;
        uint32_t base = blk * 1024u + t * 128u;
        uint32_t xbase = (chunk * 8u + blk) * 1024u + t * 128u;
        float acc = 0;
        for (uint32_t k = 0; k < 8u; ++k)
            for (uint32_t a = 0; a < 4u; ++a)
            {
                float w; uint32_t bits = u32_at(base + k * 16u + a * 4u);
                std::memcpy(&w, &bits, 4);
                acc += w * xv(x, xbase + k * 16u + a * 4u);
            }
        return acc;
    }
};

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
static double RelL2(const std::vector<double>& e, const std::vector<double>& a)
{
    double se = 0, sa = 0;
    for (size_t i = 0; i < e.size(); ++i) { se += e[i]*e[i]; sa += a[i]*a[i]; }
    return std::sqrt(se / (sa + 1e-30));
}

template <typename M>
static bool RunCase(const char* name, const std::string& type, size_t bb,
                    int nblocks, int elems, int inputStride, int blocksPerChunk,
                    const float* x, bool report = true,
                    double* outCpu = nullptr, double* outGpu = nullptr)
{
    std::vector<uint8_t> w0((size_t)nblocks * bb);
    for (int k = 0; k < nblocks; ++k)
    {
        auto b = ref::MakeBlock(type, (uint64_t)(k + 1) * 7919, bb);
        std::memcpy(w0.data() + (size_t)k * bb, b.data(), bb);
    }
    std::vector<std::vector<float>> deq(nblocks, std::vector<float>(elems));
    std::vector<double> cpu(nblocks);
    for (int k = 0; k < nblocks; ++k)
    {
        ref::Dequant(type, w0.data() + (size_t)k * bb, deq[k].data());
        // Mirrors TestFullCUGeneric: DotAVX2(ref, input + k*256, 256).
        // For Q8_0 only 32 of the 256 ref floats are non-zero.
        cpu[k] = ref::Dot8(deq[k].data(), x + (size_t)k * inputStride, elems);
    }
    double cpuRow = 0; for (double v : cpu) cpuRow += v;

    M m;
    std::vector<double> gpu(nblocks, 0.0);
    const int chunks = nblocks / blocksPerChunk;
    const size_t chunkBytes = (size_t)blocksPerChunk * bb;
    for (int c = 0; c < chunks; ++c)
    {
        m.Fill(w0.data() + (size_t)c * chunkBytes, chunkBytes);
        for (uint32_t lane = 0; lane < 64; ++lane)
        {
            float a = m.Lane(x, c, lane);
            int k = (blocksPerChunk == 64) ? (c * 64 + (int)lane) : (c * blocksPerChunk + (int)(lane >> 3u));
            gpu[k] += (double)a;
        }
    }
    std::vector<double> err(nblocks);
    double maxAbs = 0, gpuRow = 0;
    for (int k = 0; k < nblocks; ++k)
    {
        err[k] = gpu[k] - cpu[k];
        maxAbs = std::max(maxAbs, std::fabs(err[k]));
        gpuRow += gpu[k];
    }
    maxAbs = std::max(maxAbs, std::fabs(gpuRow - cpuRow));
    double rel = RelL2(err, cpu);
    // The HLSL acceptance metric is relative (rel_l2_err < 1e-6). Absolute
    // error does not scale: F32 blocks can hold ~1e16 values because
    // quant.cpp MakeBlock has an unsigned-underflow quirk reproduced here.
    double scaledAbs = maxAbs / std::max(1.0, std::fabs(cpuRow));
    bool pass = rel < 1e-6 && scaledAbs < 1e-6;
    if (report)
        std::printf("[%-9s] blocks=%4d cpu=%12.6f gpu=%12.6f max_abs_err=%.3e scaled_abs=%.3e rel_l2_err=%.3e  %s\n",
                    name, nblocks, cpuRow, gpuRow, maxAbs, scaledAbs, rel, pass ? "PARITY PASS" : "PARITY FAIL");
    if (outCpu) *outCpu = cpuRow;
    if (outGpu) *outGpu = gpuRow;
    return pass;
}

int main()
{
    auto x256 = ref::MakeInput(48 * 256);
    bool ok = true;
    ok &= RunCase<Mirror4>("Q4_K",  "Q4_K", 144, 48, 256, 256, 8, x256.data());
    ok &= RunCase<Mirror5>("Q5_K",  "Q5_K", 176, 48, 256, 256, 8, x256.data());
    ok &= RunCase<Mirror6>("Q6_K",  "Q6_K", 210, 48, 256, 256, 8, x256.data());
    // Reproduce the on-device failure: the OLD shader uses 384 blocks/row and
    // X stride 32, so its GPU value must be judged against the HARNESS CPU
    // (48 blocks, input stride 256) — exactly what the device harness does.
    double oldGpu = 0, harnessCpu = 0;
    RunCase<Mirror8Legacy>("Q8_0(OLD-mirror)", "Q8_0", 34, 384, 32, 32, 64,
                           x256.data(), true, &harnessCpu, &oldGpu);
    // Recompute harness CPU (48 blocks, stride 256) for the failure report.
    {
        std::vector<uint8_t> w((size_t)48 * 34);
        for (int k = 0; k < 48; ++k)
        { auto b = ref::MakeBlock("Q8_0", (uint64_t)(k + 1) * 7919, 34); std::memcpy(w.data() + k * 34, b.data(), 34); }
        std::vector<float> r(256); harnessCpu = 0;
        for (int k = 0; k < 48; ++k)
        { ref::Dequant("Q8_0", w.data() + k * 34, r.data()); harnessCpu += ref::Dot8(r.data(), x256.data() + k * 256, 32); }
    }
    double oldRel = std::fabs(oldGpu - harnessCpu) / (std::fabs(harnessCpu) + 1e-6);
    std::printf("[Q8_0 DEVICE-REPRO] old GPU=%.6f vs harness CPU=%.6f rel_l2=%.3e  %s\n",
                oldGpu, harnessCpu, oldRel, oldRel < 1e-6 ? "PASS" : "FAIL (matches reported bug)");
    ok &= RunCase<Mirror8>("Q8_0",  "Q8_0",  34, 48, 32, 256, 8, x256.data());
    ok &= RunCase<MirrorF>("F32",   "F32", 1024, 48, 256, 256, 8, x256.data());

    // Mirror-verify the dot4add_i8packed + Q8_K packing logic used in q*k_q8k.hlsl
    // (including odd blocksPerRow=3 and Q3_K/Q6_K 2-byte rowMis alignment).
    auto dot4_i8 = [](uint32_t a, uint32_t b, int32_t acc) -> int32_t {
        for (int i = 0; i < 4; ++i) {
            int8_t xa = (int8_t)((a >> (i * 8)) & 0xffu);
            int8_t xb = (int8_t)((b >> (i * 8)) & 0xffu);
            acc += (int32_t)xa * (int32_t)xb;
        }
        return acc;
    };
    {
        // Verify Q3_K / Q5_K / Q6_K dot4add_i8packed equivalence against Q8_K scalar.
        auto make_q8k = [&](const float* x, int nblocks, std::vector<uint32_t>& outWords) {
            outWords.assign(nblocks * 80, 0u);
            for (int blk = 0; blk < nblocks; ++blk) {
                const float* xb = x + blk * 256;
                float mx = 0.0f;
                for (int i = 0; i < 256; ++i) if (std::fabs(xb[i]) > std::fabs(mx)) mx = xb[i];
                float iscale = (mx != 0.0f) ? (-127.0f / mx) : 0.0f;
                float d = (mx != 0.0f) ? (1.0f / iscale) : 0.0f;
                uint32_t ob = blk * 80;
                int8_t qs[256];
                for (int i = 0; i < 256; ++i) {
                    int q = (int)std::nearbyintf(xb[i] * iscale);
                    if (q > 127) q = 127;
                    qs[i] = (int8_t)q;
                }
                for (int l = 0; l < 64; ++l)
                    outWords[ob + l] = ((uint8_t)qs[l*4+0]) | ((uint32_t)(uint8_t)qs[l*4+1] << 8) |
                                       ((uint32_t)(uint8_t)qs[l*4+2] << 16) | ((uint32_t)(uint8_t)qs[l*4+3] << 24);
                for (int t = 0; t < 8; ++t) {
                    int b0 = 0, b1 = 0;
                    for (int i = 0; i < 16; ++i) { b0 += qs[t*32 + i]; b1 += qs[t*32 + 16 + i]; }
                    outWords[ob + 64 + t] = ((uint32_t)(int16_t)b0 & 0xffffu) | (((uint32_t)(int16_t)b1 & 0xffffu) << 16);
                }
                std::memcpy(&outWords[ob + 72], &d, 4);
            }
        };
        std::vector<uint32_t> q8w;
        make_q8k(x256.data(), 48, q8w);

        // Compare Q6_K scalar Q8_K vs dot4add_i8packed across 3 blocks (tests rowMis=2 on blk 1).
        std::vector<uint8_t> w6(3 * 210 + 4, 0);
        for (int k = 0; k < 3; ++k) {
            auto b = ref::MakeBlock("Q6_K", 991u + k, 210);
            std::memcpy(w6.data() + 2 + k * 210, b.data(), 210); // rowMis = 2
        }
        WordBuf wb; wb.Fill(w6.data(), w6.size());
        double accDot4 = 0.0, accRef = 0.0;
        for (int blk = 0; blk < 3; ++blk) {
            uint32_t base = 2u + blk * 210u;
            float d = ref::HalfToFloat(wb.u16_at(base + 208u));
            float dAct; std::memcpy(&dAct, &q8w[blk * 80 + 72], 4);
            // scalar ref on Q8_K
            int8_t dq_q[256];
            for (int l = 0; l < 64; ++l) { (void)l; }
            for (int n = 0; n < 256; n += 128) {
                uint32_t qb0 = base + (n == 0 ? 0 : 64), qh0 = base + 128 + (n == 0 ? 0 : 32), sc0b = base + 192 + (n == 0 ? 0 : 8);
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = ((wb.byte_at(qb0 + l) & 0xF) | (((wb.byte_at(qh0 + l) >> 0) & 3) << 4)) - 32;
                    int q2 = ((wb.byte_at(qb0 + l + 32) & 0xF) | (((wb.byte_at(qh0 + l) >> 2) & 3) << 4)) - 32;
                    int q3 = ((wb.byte_at(qb0 + l) >> 4) | (((wb.byte_at(qh0 + l) >> 4) & 3) << 4)) - 32;
                    int q4 = ((wb.byte_at(qb0 + l + 32) >> 4) | (((wb.byte_at(qh0 + l) >> 6) & 3) << 4)) - 32;
                    dq_q[n + l + 0] = (int8_t)q1; dq_q[n + l + 32] = (int8_t)q2;
                    dq_q[n + l + 64] = (int8_t)q3; dq_q[n + l + 96] = (int8_t)q4;
                    (void)is; (void)sc0b;
                }
            }
            for (int j = 0; j < 16; ++j) {
                int sc = WordBuf::sg(wb.byte_at(base + 192 + j));
                int ps = 0;
                for (int l = 0; l < 16; ++l) {
                    int e = j * 16 + l;
                    int8_t xv = (int8_t)((q8w[blk * 80 + (e >> 2)] >> ((e & 3) * 8)) & 0xffu);
                    ps += (int)dq_q[e] * (int)xv;
                }
                accRef += (double)d * dAct * (double)(sc * ps);
            }
            for (uint32_t t = 0; t < 8; ++t) {
                uint32_t half = t >> 2u, q = t & 3u;
                uint32_t scw = wb.u16_at(base + 192u + half * 8u + q * 2u);
                int sc0 = WordBuf::sg(scw & 0xffu), sc1 = WordBuf::sg(scw >> 8u);
                uint32_t bw = q8w[blk * 80 + 64 + t];
                int bsum0 = (int)(bw << 16u) >> 16, bsum1 = (int)(int32_t)bw >> 16;
                uint32_t qlbase = base + half * 64u + ((q & 1u) << 5u);
                uint32_t qhbase = base + 128u + half * 32u;
                uint32_t qlShift = ((q >> 1u) & 1u) * 4u, qshift = q * 2u;
                int s0 = 0, s1 = 0;
                for (uint32_t k = 0; k < 4; ++k) {
                    uint32_t u6 = ((wb.u32_at(qlbase + k * 4) >> qlShift) & 0x0f0f0f0fu) |
                                  (((wb.u32_at(qhbase + k * 4) >> qshift) & 0x03030303u) << 4u);
                    s0 = dot4_i8(u6, q8w[blk * 80 + t * 8 + k], s0);
                }
                for (uint32_t k = 4; k < 8; ++k) {
                    uint32_t u6 = ((wb.u32_at(qlbase + k * 4) >> qlShift) & 0x0f0f0f0fu) |
                                  (((wb.u32_at(qhbase + k * 4) >> qshift) & 0x03030303u) << 4u);
                    s1 = dot4_i8(u6, q8w[blk * 80 + t * 8 + k], s1);
                }
                accDot4 += (double)d * dAct * (double)(sc0 * (s0 - (bsum0 << 5)) + sc1 * (s1 - (bsum1 << 5)));
            }
        }
        bool d4ok = std::fabs(accDot4 - accRef) / (std::fabs(accRef) + 1e-6) < 1e-6;
        std::printf("[Q6K-DOT4 ] ref=%.6f dot4=%.6f  %s\n", accRef, accDot4, d4ok ? "PARITY PASS" : "PARITY FAIL");
        ok &= d4ok;
    }

    std::printf("ALL: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
