// GGUF v3 reader - header/metadata/tensor-index only (no weight decompression).
// Cross-platform: Linux (mmap) and Windows (CreateFileMappingA).
// Subagent 3 / Xbox Inference Phase 2.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <memory>

namespace xllm {

// llama.cpp b10964 / ggml type IDs (verified from ggml.h at b10964).
enum class GgufType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7,
    Q8_0 = 8, Q8_1 = 9, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13,
    Q6_K = 14, Q8_K = 15, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18,
    IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
    I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29,
    BF16 = 30, TQ1_0 = 34, TQ2_0 = 35, UNKNOWN = 0xffffffff,
};

const char* GgufTypeName(GgufType t);

// Bytes per block for quant types we may encounter. 0 == unhandled.
uint32_t GgufBlockBytes(GgufType t);

struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dims;   // GGUF order: fastest-changing first
    GgufType type = GgufType::UNKNOWN;
    uint64_t offset = 0;          // relative to start of tensor data section
    uint64_t nbytes = 0;          // computed from dims+type (0 if unknown)
    uint64_t fileBytes = 0;       // real byte span derived from tensor offsets
    uint64_t nelements() const;
};

// Lightweight typed metadata value. Arrays are homogeneous by GGUF spec.
struct GgufValue {
    enum Kind { EMPTY, U8, I8, U16, I16, U32, I32, F32, U64, I64, F64, BOOL, STR,
                ARR_U32, ARR_I32, ARR_F32, ARR_U64, ARR_STR, ARR_BOOL } kind = EMPTY;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0;
    bool b = false;
    std::string s;
    std::vector<uint32_t> au32;
    std::vector<int32_t> ai32;
    std::vector<float> af32;
    std::vector<uint64_t> au64;
    std::vector<std::string> as;
    std::vector<bool> ab;

    bool isStringArray() const { return kind == ARR_STR; }
    bool isIntArray() const { return kind == ARR_I32 || kind == ARR_U32 || kind == ARR_U64; }
    bool isFloatArray() const { return kind == ARR_F32; }
    size_t arraySize() const;
    std::string stringAt(size_t i) const;
    int64_t intAt(size_t i) const;
};

class MappedFile {
public:
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    ~MappedFile();
    bool Open(const std::string& path, std::string& err);
    bool ReadAt(uint64_t offset, void* dst, size_t n) const;
    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    size_t headerViewBytes() const { return header_view_bytes_; }
    uint32_t& lastError() const { return last_error_; }
    uint64_t readOps() const { return read_ops_; }
    uint64_t readBytes() const { return read_bytes_; }
private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t header_view_bytes_ = 0;
    mutable uint32_t last_error_ = 0;
    mutable uint64_t read_ops_ = 0;
    mutable uint64_t read_bytes_ = 0;
#ifdef _WIN32
    void* handle_ = nullptr;
    void* map_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// Parsed GGUF file. `Open()` maps the file and parses the header only.
class GgufFile {
public:
    bool Open(const std::string& path, std::string& err);
    bool OpenMemory(const uint8_t* data, size_t size, std::string& err);

    uint32_t version() const { return version_; }
    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const GgufTensor* Find(const std::string& name) const;

    const GgufValue* Meta(const std::string& key) const;

    // Absolute pointer to tensor payload (valid while mapped memory alive).
    const uint8_t* TensorData(const GgufTensor& t) const;
    bool ReadTensor(const GgufTensor& t, uint8_t* dst, size_t dstBytes) const;
    bool ReadTensorAt(const GgufTensor& t, uint64_t offset, void* dst, size_t n) const;

    // Unload wipe helper: zero typed metadata, release the mapping/handle and
    // clear every index vector. Called by WipeSlotMemory() on unload; idempotent.
    void WipeAndClose();
    bool IsOpen() const { return mapped_.data() != nullptr; }

    uint64_t headerEnd() const { return header_end_; }
    uint64_t dataStart() const { return data_start_; }
    uint64_t fileSize() const { return mapped_size_; }
    const MappedFile& mapped() const { return mapped_; }
    uint64_t diskReadOps() const { return mapped_.readOps(); }
    uint64_t diskReadBytes() const { return mapped_.readBytes(); }

    // Convenience metadata getters.
    bool GetU32(const std::string& key, uint32_t& out) const;
    bool GetI32(const std::string& key, int32_t& out) const;
    bool GetF32(const std::string& key, float& out) const;
    bool GetString(const std::string& key, std::string& out) const;
    bool GetStringArray(const std::string& key, std::vector<std::string>& out) const;
    bool GetIntArray(const std::string& key, std::vector<int64_t>& out) const;

private:
    MappedFile mapped_;
    const uint8_t* base_ = nullptr;
    size_t mapped_size_ = 0;
    uint32_t version_ = 0;
    uint64_t header_end_ = 0;
    uint64_t data_start_ = 0;
    std::vector<GgufTensor> tensors_;
    std::vector<std::pair<std::string, GgufValue>> meta_;
};

} // namespace xllm
