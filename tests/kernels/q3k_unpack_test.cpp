// Standalone Linux g++ parity mirror for src/shaders/q3k_full.hlsl.
//
// Mirrors, bit-for-bit, the HLSL path:
//   * s_w[220] groupshared fill via 55 coalesced Load4 (880 B chunk)
//   * u16_at / u32_at / byte_at unaligned reads
//   * Q3_K 6-bit scale transform (KMASK1=0x03030303, KMASK2=0x0f0f0f0f,
//     int8 reinterpret then -32)
//   * qs 2-bit shift, hmask bit progression, X byte offsets,
//     8-lanes-per-block (half=t>>2, qj=t&3) mapping for ALL 48 blocks of row 0
// and compares each block + the full row dot against the CPU scalar reference
// copied verbatim from src/quant.cpp (Dequant("Q3_K") + DotAVX2 shape).
//
// Build:  g++ -O2 -std=c++17 -o /tmp/q3k_unpack_test tests/kernels/q3k_unpack_test.cpp
// Run:    /tmp/q3k_unpack_test
// Pass:   max_abs_err < 1e-4 and rel_l2_err < 1e-6 for the FIXED variant.

#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>

// ---------------------------------------------------------------------------
// CPU reference -- exact copy of the relevant parts of src/quant.{h,cpp}
// ---------------------------------------------------------------------------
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
        else
        {
            exp = 127 - 15;
            while ((mant & 0x400) == 0) { mant <<= 1; --exp; }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    }
    else if (exp == 31) bits = sign | 0x7f800000 | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t RD16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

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
    if (type == "Q3_K") set_half(108);
    else if (type == "Q4_K" || type == "Q5_K") { set_half(0); set_half(2); }
    else if (type == "Q6_K") set_half(208);
    else if (type == "Q8_0") set_half(0);
    return b;
}

// Verbatim port of quant::Dequant("Q3_K", ...).
size_t DequantQ3K(const uint8_t* p, float* out)
{
    const uint8_t* hm = p;
    const uint8_t* q = p + 32;
    uint32_t aux[4] = {0,0,0,0};
    std::memcpy(aux, p + 96, 12);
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

// Mirrors quant::DotAVX2: eight float lanes accumulated in float32, horizontal
// sum in double (no FMA contraction at -O2 without -mfma).
double Dot8(const float* a, const float* b, int n)
{
    float s[8] = {0,0,0,0,0,0,0,0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; ++k) s[k] = s[k] + a[i + k] * b[i + k];
    double total = 0;
    for (int k = 0; k < 8; ++k) total += (double)s[k];
    for (; i < n; ++i) total += (double)a[i] * b[i];
    return total;
}

} // namespace ref

// ---------------------------------------------------------------------------
// HLSL mirror -- exact instruction-level copy of q3k_full.hlsl
// ---------------------------------------------------------------------------
enum Variant { FIXED, LEGACY };

struct Q3Mirror
{
    uint32_t s_w[220];

    // W.Load4 coalesced fill: 55 lanes x 16 B = 880 B.
    void Fill(const uint8_t* chunkBytes)
    {
        std::memcpy(s_w, chunkBytes, 880);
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
    uint32_t byte_at(uint32_t off) const
    {
        // FIX: read the word at off>>2 directly. Routing through u32_at() is
        // wrong for off%4==2/3 because u32_at's unaligned path returns a word
        // whose byte 0 is at off-2, so the subsequent (off&3)*8 shift skips a byte.
        return (s_w[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
    }
    uint32_t byte_at_legacy(uint32_t off) const
    {
        return (u32_at(off) >> ((off & 3u) * 8u)) & 0xffu;
    }
    static int sg(uint32_t v) { return v > 127u ? (int)v - 256 : (int)v; }
    static uint32_t scale_at(uint32_t i, uint32_t a, uint32_t b, uint32_t c, uint32_t d)
    {
        uint32_t w = (i >> 2u) == 0u ? a : ((i >> 2u) == 1u ? b : ((i >> 2u) == 2u ? c : d));
        return (w >> ((i & 3u) * 8u)) & 0xffu;
    }

    // Returns the per-lane accumulator for one (chunk, lane) of row 0.
    // Also writes the debug d/acc values when row==0, chunk==0, lane<2.
    float LaneAcc(const float* x, uint32_t chunk, uint32_t lane, Variant v,
                  float* dbgD = nullptr, float* dbgAcc = nullptr) const
    {
        uint32_t blk = lane >> 3u;
        uint32_t t   = lane & 7u;
        uint32_t base = blk * 110u;
        float d = HalfToFloatBits(u16_at(base + 108u));

        uint32_t aux0 = u32_at(base + 96u);
        uint32_t aux1 = u32_at(base + 100u);
        uint32_t aux2 = u32_at(base + 104u);
        const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        uint32_t sw0 = (aux0 & km2) | (((aux2 >> 0u) & km1) << 4u);
        uint32_t sw1 = (aux1 & km2) | (((aux2 >> 2u) & km1) << 4u);
        uint32_t sw2 = ((aux0 >> 4u) & km2) | (((aux2 >> 4u) & km1) << 4u);
        uint32_t sw3 = ((aux1 >> 4u) & km2) | (((aux2 >> 6u) & km1) << 4u);

        uint32_t half  = t >> 2u;
        uint32_t qj    = t & 3u;
        uint32_t qshift = qj * 2u;
        // CPU m = 1 << (j + half*4): m is initialised once and shifted only in
        // the j loop, so it carries into the n=128 half. This is correct in
        // both variants; the legacy bugs are the X offset and float->uint cast.
        uint32_t hmbit = half * 4u + qj;
        uint32_t scBase = half * 8u + qj * 2u;
        uint32_t qbase = base + 32u + half * 32u;
        uint32_t hbase = base;
        uint32_t krow = chunk * 8u + blk;
        // FIXED: byte offset of input[krow*256 + half*128 + qj*32 + sub*16 + l].
        // LEGACY: old (row*48 + krow)*256 + t*32 with float->uint truncation.
        uint32_t xbase = (v == FIXED)
            ? (krow * 1024u + t * 128u)
            : (krow * 256u + t * 32u);

        float acc = 0.0f;
        for (uint32_t sub = 0; sub < 2u; ++sub)
        {
            float sc = (float)(sg(scale_at(scBase + sub, sw0, sw1, sw2, sw3)) - 32);

            float xv[16];
            for (uint32_t k = 0; k < 4u; ++k)
            {
                uint32_t xb = xbase + sub * 64u + k * 16u;
                for (uint32_t j = 0; j < 4u; ++j)
                {
                    float raw;
                    std::memcpy(&raw, x + (xb >> 2u) + j, 4);
                    if (v == FIXED)
                        xv[k * 4u + j] = raw;
                    else
                    {
                        // HLSL did `uint4 xv = asfloat(Load4(...))`: the
                        // float4->uint4 numeric conversion truncates |x|<1 to 0.
                        uint32_t trunc = (raw >= 0.0f) ? (uint32_t)raw : 0u;
                        xv[k * 4u + j] = (float)trunc;
                    }
                }
            }
            for (uint32_t l = 0; l < 16u; ++l)
            {
                uint32_t qb = (v == FIXED) ? byte_at(qbase + sub * 16u + l)
                                           : byte_at_legacy(qbase + sub * 16u + l);
                uint32_t hm = (v == FIXED) ? byte_at(hbase + sub * 16u + l)
                                           : byte_at_legacy(hbase + sub * 16u + l);
                float q = (float)((qb >> qshift) & 3u) - (((hm >> hmbit) & 1u) ? 0.0f : 4.0f);
                float xv_ = xv[l];
                acc = acc + d * sc * q * xv_;
            }
        }
        if (dbgD)   *dbgD   = d;
        if (dbgAcc) *dbgAcc = acc;
        return acc;
    }

    static float HalfToFloatBits(uint32_t h)
    {
        return ref::HalfToFloat((uint16_t)h);
    }
};

// ---------------------------------------------------------------------------
// Test driver
// ---------------------------------------------------------------------------
static double RelL2(const std::vector<double>& e, const std::vector<double>& a)
{
    double se = 0, sa = 0;
    for (size_t i = 0; i < e.size(); ++i) { se += e[i] * e[i]; sa += a[i] * a[i]; }
    return std::sqrt(se / (sa + 1e-30));
}

int main()
{
    const int rows = 4096, blocksPerRow = 48, chunks = 6, blocksPerChunk = 8;
    auto input = ref::MakeInput(blocksPerRow * ref::QK);

    // Row 0 weight bytes: 48 blocks x 110 B.
    std::vector<uint8_t> w0(blocksPerRow * 110);
    for (int k = 0; k < blocksPerRow; ++k)
    {
        auto b = ref::MakeBlock("Q3_K", (uint64_t)(k + 1) * 7919, 110);
        std::memcpy(w0.data() + (size_t)k * 110, b.data(), 110);
    }

    // CPU reference: dequant each block, dot with input[k*256 ..].
    std::vector<std::vector<float>> deq(blocksPerRow, std::vector<float>(256));
    std::vector<double> cpuBlock(blocksPerRow);
    for (int k = 0; k < blocksPerRow; ++k)
    {
        ref::DequantQ3K(w0.data() + (size_t)k * 110, deq[k].data());
        cpuBlock[k] = ref::Dot8(deq[k].data(), input.data() + k * 256, 256);
    }
    double cpuRow = 0;
    for (double v : cpuBlock) cpuRow += v;

    struct Outcome { double d0, d1, acc0, acc1, row; double maxAbs, relL2; std::vector<double> blocks; };
    auto Run = [&](Variant v) -> Outcome
    {
        Q3Mirror m;
        Outcome o{};
        std::vector<double> gpuBlock(blocksPerRow, 0.0);
        for (uint32_t c = 0; c < chunks; ++c)
        {
            m.Fill(w0.data() + (size_t)c * 880);
            for (uint32_t lane = 0; lane < 64; ++lane)
            {
                uint32_t blk = lane >> 3u;
                float dbgD = 0, dbgAcc = 0;
                float a = m.LaneAcc(input.data(), c, lane, v,
                                    (c == 0 && lane < 2) ? &dbgD : nullptr,
                                    (c == 0 && lane < 2) ? &dbgAcc : nullptr);
                gpuBlock[c * blocksPerChunk + blk] += (double)a;
                if (c == 0 && lane == 0) { o.d0 = dbgD; o.acc0 = dbgAcc; }
                if (c == 0 && lane == 1) { o.d1 = dbgD; o.acc1 = dbgAcc; }
            }
        }
        o.row = 0;
        for (double x : gpuBlock) o.row += x;
        std::vector<double> err(blocksPerRow);
        o.maxAbs = 0;
        for (int k = 0; k < blocksPerRow; ++k)
        {
            err[k] = gpuBlock[k] - cpuBlock[k];
            o.maxAbs = std::max(o.maxAbs, std::fabs(err[k]));
        }
        o.maxAbs = std::max(o.maxAbs, std::fabs(o.row - cpuRow));
        o.relL2 = RelL2(err, cpuBlock);
        o.blocks = gpuBlock;
        return o;
    };

    // Element-level dequant cross-check for block 0 (isolates unpack from X).
    {
        Q3Mirror m;
        m.Fill(w0.data());
        uint32_t base = 0;
        float d = Q3Mirror::HalfToFloatBits(m.u16_at(base + 108u));
        uint32_t a0 = m.u32_at(base + 96u), a1 = m.u32_at(base + 100u), a2 = m.u32_at(base + 104u);
        const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu, tmp = a2;
        uint32_t sw0 = (a0 & km2) | (((tmp >> 0u) & km1) << 4u);
        uint32_t sw1 = (a1 & km2) | (((tmp >> 2u) & km1) << 4u);
        uint32_t sw2 = ((a0 >> 4u) & km2) | (((tmp >> 4u) & km1) << 4u);
        uint32_t sw3 = ((a1 >> 4u) & km2) | (((tmp >> 6u) & km1) << 4u);
        int mism = 0;
        float worst = 0;
        for (uint32_t lane = 0; lane < 8; ++lane)
        {
            uint32_t half = lane >> 2u, qj = lane & 3u;
            for (uint32_t sub = 0; sub < 2; ++sub)
            {
                float sc = (float)(Q3Mirror::sg(Q3Mirror::scale_at(half*8u+qj*2u+sub, sw0,sw1,sw2,sw3)) - 32);
                for (uint32_t l = 0; l < 16; ++l)
                {
                    uint32_t qb = m.byte_at(base + 32u + half*32u + sub*16u + l);
                    uint32_t hm = m.byte_at(base + sub*16u + l);
                    float q = (float)((qb >> (qj*2u)) & 3u) - (((hm >> (half*4u+qj)) & 1u) ? 0.0f : 4.0f);
                    uint32_t i = half*128u + qj*32u + sub*16u + l;
                    float got = d * sc * q;
                    float expected = deq[0][i];
                    float e = std::fabs(got - expected);
                    if (e > 1e-5f) { ++mism; worst = std::max(worst, e); }
                }
            }
        }
        std::printf("[dequant check blk0] mismatches=%d worst=%.3e (d=%.3f)\n", mism, worst, d);
    }

    Outcome fixed = Run(FIXED);
    Outcome legacy = Run(LEGACY);

    auto Print = [&](const char* name, const Outcome& o)
    {
        std::printf("[%s] d0=%.6f d1=%.6f acc0=%.6f acc1=%.6f row=%.6f (cpu=%.6f) max_abs_err=%.3e rel_l2_err=%.3e\n",
                    name, o.d0, o.d1, o.acc0, o.acc1, o.row, cpuRow, o.maxAbs, o.relL2);
    };
    std::printf("cpu reference row0 sum = %.9f\n", cpuRow);
    Print("LEGACY (buggy HLSL)", legacy);
    Print("FIXED  (new HLSL)   ", fixed);


    bool pass = (fixed.maxAbs < 1e-4) && (fixed.relL2 < 1e-6);
    std::printf("PARITY: %s  (max_abs_err < 1e-4 && rel_l2_err < 1e-6)\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
