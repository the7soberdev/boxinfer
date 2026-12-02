#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace quant {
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
    memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t RD16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

inline void GetScaleMin(int j, const uint8_t* q, uint8_t& d, uint8_t& m)
{
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Dequantize one block into 256 floats. Returns bytes consumed.
size_t Dequant(const std::string& type, const uint8_t* p, float* out);

size_t BlockBytes(const std::string& type);
std::vector<float> MakeInput(int n = QK);
std::vector<uint8_t> MakeBlock(const std::string& type, uint64_t seed, size_t bytes);
double DotAVX2(const float* a, const float* b, int n);
double Q3KRowDotAVX2(const uint8_t* block, const float* input, int n);
double Q6KMatVecAVX2(const uint8_t* blocks, const float* input, int rows, int n, double* ms);
double Q6KMatVecPoolMT(const uint8_t* blocks, const float* input, int rows, int n, double* ms);
}
