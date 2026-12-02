#include "gguf.h"
#include <cstring>
#include <cstdio>
#include <algorithm>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace xllm {

const char* GgufTypeName(GgufType t) {
    switch (t) {
    case GgufType::F32: return "F32"; case GgufType::F16: return "F16";
    case GgufType::Q4_0: return "Q4_0"; case GgufType::Q4_1: return "Q4_1";
    case GgufType::Q5_0: return "Q5_0"; case GgufType::Q5_1: return "Q5_1";
    case GgufType::Q8_0: return "Q8_0"; case GgufType::Q8_1: return "Q8_1";
    case GgufType::Q2_K: return "Q2_K"; case GgufType::Q3_K: return "Q3_K";
    case GgufType::Q4_K: return "Q4_K"; case GgufType::Q5_K: return "Q5_K";
    case GgufType::Q6_K: return "Q6_K"; case GgufType::Q8_K: return "Q8_K";
    case GgufType::IQ2_XXS: return "IQ2_XXS"; case GgufType::IQ2_XS: return "IQ2_XS";
    case GgufType::IQ3_XXS: return "IQ3_XXS"; case GgufType::IQ1_S: return "IQ1_S";
    case GgufType::IQ4_NL: return "IQ4_NL"; case GgufType::IQ3_S: return "IQ3_S";
    case GgufType::IQ2_S: return "IQ2_S"; case GgufType::IQ4_XS: return "IQ4_XS";
    case GgufType::I8: return "I8"; case GgufType::I16: return "I16";
    case GgufType::I32: return "I32"; case GgufType::I64: return "I64";
    case GgufType::F64: return "F64"; case GgufType::IQ1_M: return "IQ1_M";
    case GgufType::BF16: return "BF16";
    default: return "UNKNOWN";
    }
}

uint32_t GgufBlockBytes(GgufType t) {
    switch (t) {
    case GgufType::F32: case GgufType::I32: return 4;
    case GgufType::F16: case GgufType::BF16: case GgufType::I16: return 2;
    case GgufType::I8: return 1;
    case GgufType::I64: case GgufType::F64: return 8;
    case GgufType::Q4_0: return 18; case GgufType::Q4_1: return 20;
    case GgufType::Q5_0: return 22; case GgufType::Q5_1: return 24;
    case GgufType::Q8_0: return 34; case GgufType::Q8_1: return 40;
    case GgufType::Q2_K: return 84;  case GgufType::Q3_K: return 110;
    case GgufType::Q4_K: return 144; case GgufType::Q5_K: return 176;
    case GgufType::Q6_K: return 210; case GgufType::Q8_K: return 292;
    case GgufType::IQ2_XXS: return 18; case GgufType::IQ2_XS: return 18;
    case GgufType::IQ3_XXS: return 18; case GgufType::IQ1_S: return 18;
    case GgufType::IQ4_NL: return 18; case GgufType::IQ3_S: return 20;
    case GgufType::IQ2_S: return 18; case GgufType::IQ4_XS: return 20;
    case GgufType::IQ1_M: return 20;
    default: return 0;
    }
}

uint64_t GgufTensor::nelements() const {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
}

size_t GgufValue::arraySize() const {
    switch (kind) {
    case ARR_U32: return au32.size(); case ARR_I32: return ai32.size();
    case ARR_F32: return af32.size(); case ARR_U64: return au64.size();
    case ARR_STR: return as.size(); case ARR_BOOL: return ab.size();
    default: return 0;
    }
}
std::string GgufValue::stringAt(size_t i) const { return (kind == ARR_STR && i < as.size()) ? as[i] : std::string(); }
int64_t GgufValue::intAt(size_t i) const {
    if (kind == ARR_I32 && i < ai32.size()) return ai32[i];
    if (kind == ARR_U32 && i < au32.size()) return au32[i];
    if (kind == ARR_U64 && i < au64.size()) return (int64_t)au64[i];
    return i;
}

// ---------------------------------------------------------------- MappedFile
MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_), size_(other.size_), header_view_bytes_(other.header_view_bytes_),
      last_error_(other.last_error_)
{
#ifdef _WIN32
    handle_ = other.handle_; map_ = other.map_;
    other.handle_ = nullptr; other.map_ = nullptr;
#else
    fd_ = other.fd_; other.fd_ = -1;
#endif
    other.data_ = nullptr; other.size_ = 0; other.header_view_bytes_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this == &other) return *this;
    if (data_) {
#ifdef _WIN32
        UnmapViewOfFile(map_); CloseHandle(handle_);
#else
        munmap((void*)data_, size_); if (fd_ >= 0) close(fd_);
#endif
    }
    data_ = other.data_; size_ = other.size_;
    header_view_bytes_ = other.header_view_bytes_; last_error_ = other.last_error_;
#ifdef _WIN32
    handle_ = other.handle_; map_ = other.map_;
    other.handle_ = nullptr; other.map_ = nullptr;
#else
    fd_ = other.fd_; other.fd_ = -1;
#endif
    other.data_ = nullptr; other.size_ = 0; other.header_view_bytes_ = 0;
    return *this;
}

MappedFile::~MappedFile() {
    if (data_) {
#ifdef _WIN32
        UnmapViewOfFile(map_); CloseHandle(handle_);
#else
        munmap((void*)data_, size_); if (fd_ >= 0) close(fd_);
#endif
        data_ = nullptr;
    }
}

bool MappedFile::Open(const std::string& path, std::string& err) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "CreateFileA failed"; return false; }
    LARGE_INTEGER sz; if (!GetFileSizeEx(h, &sz)) { CloseHandle(h); err = "GetFileSizeEx failed"; return false; }
    if (sz.QuadPart <= 0) { CloseHandle(h); err = "empty file"; return false; }
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { CloseHandle(h); err = "CreateFileMappingA failed"; return false; }
    constexpr uint64_t HEADER_VIEW = 16ull * 1024 * 1024;
    uint64_t view = std::min<uint64_t>((uint64_t)sz.QuadPart, HEADER_VIEW);
    const uint8_t* p = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, (SIZE_T)view);
    if (!p) { CloseHandle(m); CloseHandle(h); err = "MapViewOfFile failed"; return false; }
    handle_ = h; map_ = m; data_ = p; size_ = (size_t)sz.QuadPart; header_view_bytes_ = (size_t)view;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "open failed: " + path; return false; }
    struct stat st; if (fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); err = "fstat failed"; return false; }
    const uint8_t* p = (const uint8_t*)mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { ::close(fd); err = "mmap failed"; return false; }
    fd_ = fd; data_ = p; size_ = (size_t)st.st_size;
    header_view_bytes_ = size_;
#endif
    return true;
}

bool MappedFile::ReadAt(uint64_t offset, void* dst, size_t n) const {
    if (!dst || offset > size_ || n > size_ - offset) { last_error_ = 87; return false; }
#ifdef _WIN32
    if (handle_ == nullptr || handle_ == INVALID_HANDLE_VALUE) { last_error_ = 6; return false; }
    LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)offset;
    if (!SetFilePointerEx(handle_, li, nullptr, FILE_BEGIN)) { last_error_ = GetLastError(); return false; }
    // Large synchronous reads in the AppContainer can fail with
    // ERROR_NO_SYSTEM_RESOURCES. Cap each ReadFile at 16 MiB.
    size_t done = 0;
    while (done < n) {
        DWORD chunk = (DWORD)std::min<size_t>(n - done, 16ull * 1024 * 1024);
        DWORD got = 0;
        if (!ReadFile(handle_, (uint8_t*)dst + done, chunk, &got, nullptr)) {
            last_error_ = GetLastError(); return false;
        }
        if (got != chunk) { last_error_ = 31; return false; }
        done += got;
    }
    read_ops_++; read_bytes_ += n;
    return true;
#else
    if (fd_ < 0) return false;
    const uint8_t* p = (const uint8_t*)data_;
    if (p && offset + n <= header_view_bytes_) { memcpy(dst, p + offset, n); return true; }
    return pread(fd_, dst, n, (off_t)offset) == (ssize_t)n;
#endif
}

// ---------------------------------------------------------------- Cursor
namespace {
struct Cursor {
    const uint8_t* p; size_t n; size_t o = 0; std::string* err;
    bool need(size_t k) const { return o + k <= n; }
    bool u8(uint8_t& v) { if (!need(1)) return bad(); v = p[o++]; return true; }
    bool i8(int8_t& v) { if (!need(1)) return bad(); v = (int8_t)p[o++]; return true; }
    bool u16(uint16_t& v) { if (!need(2)) return bad(); memcpy(&v, p + o, 2); o += 2; return true; }
    bool i16(int16_t& v) { if (!need(2)) return bad(); memcpy(&v, p + o, 2); o += 2; return true; }
    bool u32(uint32_t& v) { if (!need(4)) return bad(); memcpy(&v, p + o, 4); o += 4; return true; }
    bool i32(int32_t& v) { if (!need(4)) return bad(); memcpy(&v, p + o, 4); o += 4; return true; }
    bool u64(uint64_t& v) { if (!need(8)) return bad(); memcpy(&v, p + o, 8); o += 8; return true; }
    bool i64(int64_t& v) { if (!need(8)) return bad(); memcpy(&v, p + o, 8); o += 8; return true; }
    bool f32(float& v) { if (!need(4)) return bad(); memcpy(&v, p + o, 4); o += 4; return true; }
    bool f64(double& v) { if (!need(8)) return bad(); memcpy(&v, p + o, 8); o += 8; return true; }
    bool str(std::string& v) {
        uint64_t len = 0; if (!u64(len) || !need((size_t)len)) return bad();
        v.assign((const char*)p + o, (size_t)len); o += (size_t)len; return true;
    }
    bool bad() const { if (err) *err = "GGUF truncated at byte " + std::to_string(o); return false; }
};

bool SkipValue(Cursor& c, uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: { uint8_t v; return c.u8(v); }
    case 2: case 3: { uint16_t v; return c.u16(v); }
    case 4: case 5: case 6: { uint32_t v; return c.u32(v); }
    case 8: { std::string v; return c.str(v); }
    case 10: case 11: case 12: { uint64_t v; return c.u64(v); }
    case 9: {
        uint32_t et = 0; uint64_t n = 0;
        if (!c.u32(et) || !c.u64(n)) return false;
        for (uint64_t i = 0; i < n; ++i) if (!SkipValue(c, et)) return false;
        return true;
    }
    default: if (c.err) *c.err = "bad GGUF value type " + std::to_string(t); return false;
    }
}

bool ReadValue(Cursor& c, uint32_t t, GgufValue& v) {
    switch (t) {
    case 0: { uint8_t x; if (!c.u8(x)) return false; v.kind = GgufValue::U8; v.u = x; return true; }
    case 1: { int8_t x; if (!c.i8(x)) return false; v.kind = GgufValue::I8; v.i = x; return true; }
    case 2: { uint16_t x; if (!c.u16(x)) return false; v.kind = GgufValue::U16; v.u = x; return true; }
    case 3: { int16_t x; if (!c.i16(x)) return false; v.kind = GgufValue::I16; v.i = x; return true; }
    case 4: { uint32_t x; if (!c.u32(x)) return false; v.kind = GgufValue::U32; v.u = x; return true; }
    case 5: { int32_t x; if (!c.i32(x)) return false; v.kind = GgufValue::I32; v.i = x; return true; }
    case 6: { float x; if (!c.f32(x)) return false; v.kind = GgufValue::F32; v.f = x; return true; }
    case 7: { uint8_t x; if (!c.u8(x)) return false; v.kind = GgufValue::BOOL; v.b = x != 0; return true; }
    case 8: { std::string x; if (!c.str(x)) return false; v.kind = GgufValue::STR; v.s = x; return true; }
    case 10: { uint64_t x; if (!c.u64(x)) return false; v.kind = GgufValue::U64; v.u = x; return true; }
    case 11: { int64_t x; if (!c.i64(x)) return false; v.kind = GgufValue::I64; v.i = x; return true; }
    case 12: { double x; if (!c.f64(x)) return false; v.kind = GgufValue::F64; v.f = x; return true; }
    case 9: {
        uint32_t et = 0; uint64_t n = 0;
        if (!c.u32(et) || !c.u64(n)) return false;
        if (n > (1ull << 28)) { if (c.err) *c.err = "insane array length"; return false; }
        if (et == 8) {
            v.kind = GgufValue::ARR_STR; v.as.reserve((size_t)n);
            for (uint64_t i = 0; i < n; ++i) { std::string s; if (!c.str(s)) return false; v.as.push_back(std::move(s)); }
        } else if (et == 4 || et == 5) {
            v.kind = et == 4 ? GgufValue::ARR_U32 : GgufValue::ARR_I32;
            for (uint64_t i = 0; i < n; ++i) { uint32_t x; if (!c.u32(x)) return false;
                if (et == 4) v.au32.push_back(x); else v.ai32.push_back((int32_t)x); }
        } else if (et == 10) {
            v.kind = GgufValue::ARR_U64;
            for (uint64_t i = 0; i < n; ++i) { uint64_t x; if (!c.u64(x)) return false; v.au64.push_back(x); }
        } else if (et == 6) {
            v.kind = GgufValue::ARR_F32;
            for (uint64_t i = 0; i < n; ++i) { float x; if (!c.f32(x)) return false; v.af32.push_back(x); }
        } else if (et == 7) {
            v.kind = GgufValue::ARR_BOOL;
            for (uint64_t i = 0; i < n; ++i) { uint8_t x; if (!c.u8(x)) return false; v.ab.push_back(x != 0); }
        } else {
            for (uint64_t i = 0; i < n; ++i) if (!SkipValue(c, et)) return false;
            v.kind = GgufValue::EMPTY;
        }
        return true;
    }
    default: if (c.err) *c.err = "bad GGUF value type " + std::to_string(t); return false;
    }
}
} // namespace

bool GgufFile::Open(const std::string& path, std::string& err) {
    MappedFile mf;
    if (!mf.Open(path, err)) return false;
    const uint8_t* data = mf.data(); size_t size = mf.size();
    if (!OpenMemory(data, size, err)) return false;
    mapped_ = std::move(mf);
    base_ = mapped_.data(); mapped_size_ = mapped_.size();
    return true;
}

bool GgufFile::OpenMemory(const uint8_t* data, size_t size, std::string& err) {
    Cursor c{ data, size, 0, &err };
    if (size < 24) { err = "too small for GGUF header"; return false; }
    if (data[0] != 'G' || data[1] != 'G' || data[2] != 'U' || data[3] != 'F') { err = "bad GGUF magic"; return false; }
    c.o = 4;
    uint64_t n_tensors, n_kv;
    if (!c.u32(version_) || !c.u64(n_tensors) || !c.u64(n_kv)) return false;
    if (version_ != 2 && version_ != 3) { err = "unsupported GGUF version"; return false; }

    meta_.clear(); meta_.reserve(n_kv);
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key; uint32_t t = 0;
        if (!c.str(key) || !c.u32(t)) return false;
        GgufValue v; if (!ReadValue(c, t, v)) return false;
        meta_.emplace_back(std::move(key), std::move(v));
    }

    tensors_.clear(); tensors_.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        uint32_t nd = 0, ty = 0;
        if (!c.str(t.name) || !c.u32(nd)) return false;
        for (uint32_t d = 0; d < nd; ++d) { uint64_t x; if (!c.u64(x)) return false; t.dims.push_back(x); }
        if (!c.u32(ty) || !c.u64(t.offset)) return false;
        t.type = (ty <= (uint32_t)GgufType::BF16 || ty == 29) ? (GgufType)ty : GgufType::UNKNOWN;
        uint32_t bb = GgufBlockBytes(t.type);
        if (bb) {
            uint64_t ne = t.nelements();
            // Elements per block: 1 for scalar types, 32 for legacy quants, 256 for K-quants.
            uint32_t be = 1;
            switch (t.type) {
            case GgufType::Q4_0: case GgufType::Q4_1: case GgufType::Q5_0:
            case GgufType::Q5_1: case GgufType::Q8_0: case GgufType::Q8_1: be = 32; break;
            default:
                if (bb >= 18 && bb <= 292 && (int)t.type >= 8 && (int)t.type <= 21) be = 256;
                break;
            }
            t.nbytes = ((ne + be - 1) / be) * bb;
        }
        tensors_.push_back(std::move(t));
    }
    header_end_ = c.o;
    // GGUF default data alignment (llama.cpp LLAMA_DEFAULT_ALIGNMENT).
    constexpr uint64_t ALIGN = 32;
    data_start_ = (header_end_ + ALIGN - 1) / ALIGN * ALIGN;
    base_ = data; mapped_size_ = size;

    // Derive real tensor byte spans from consecutive offsets. The `nbytes`
    // computed from dims/type is wrong for several I/K quant types; GGUF
    // tensor data is stored contiguously, so the next offset is authoritative.
    std::vector<size_t> order(tensors_.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return tensors_[a].offset < tensors_[b].offset;
    });
    for (size_t i = 0; i < order.size(); ++i) {
        GgufTensor& t = tensors_[order[i]];
        uint64_t end = (i + 1 < order.size())
            ? tensors_[order[i + 1]].offset
            : (mapped_size_ > data_start_ ? (uint64_t)mapped_size_ - data_start_ : 0);
        uint64_t span = (end > t.offset) ? end - t.offset : 0;
        t.fileBytes = (span && span < (1ull << 32)) ? span : t.nbytes;
    }
    return true;
}

const GgufTensor* GgufFile::Find(const std::string& name) const {
    for (const auto& t : tensors_) if (t.name == name) return &t;
    return nullptr;
}

const GgufValue* GgufFile::Meta(const std::string& key) const {
    for (const auto& kv : meta_) if (kv.first == key) return &kv.second;
    return nullptr;
}

static uint64_t TensorBytes(const GgufTensor& t) {
    return t.fileBytes ? t.fileBytes : t.nbytes;
}

const uint8_t* GgufFile::TensorData(const GgufTensor& t) const {
    if (!base_) return nullptr;
    uint64_t abs = data_start_ + t.offset;
    uint64_t nb = TensorBytes(t);
    if (abs + nb > mapped_.headerViewBytes()) return nullptr;
    return base_ + abs;
}

bool GgufFile::ReadTensor(const GgufTensor& t, uint8_t* dst, size_t dstBytes) const {
    uint64_t nb = TensorBytes(t);
    if (!dst || dstBytes < nb) { mapped_.lastError() = 87; return false; }
    const uint8_t* inView = TensorData(t);
    if (inView) { memcpy(dst, inView, (size_t)nb); return true; }
    return mapped_.ReadAt(data_start_ + t.offset, dst, (size_t)nb);
}

bool GgufFile::ReadTensorAt(const GgufTensor& t, uint64_t offset, void* dst, size_t n) const {
    uint64_t nb = TensorBytes(t);
    if (!dst || offset > nb || n > nb - offset) { mapped_.lastError() = 87; return false; }
    return mapped_.ReadAt(data_start_ + t.offset + offset, dst, n);
}

void GgufFile::WipeAndClose() {
    // Overwrite metadata before releasing it so no stale tensor names/tokens
    // survive in freed heap pages (unload must return memory near baseline).
    for (auto& kv : meta_) {
        std::fill(kv.first.begin(), kv.first.end(), '\0');
        GgufValue& v = kv.second;
        std::fill(v.s.begin(), v.s.end(), '\0');
        std::fill(v.as.begin(), v.as.end(), std::string());
        std::fill(v.au32.begin(), v.au32.end(), 0u);
        std::fill(v.ai32.begin(), v.ai32.end(), 0);
        std::fill(v.af32.begin(), v.af32.end(), 0.0f);
        std::fill(v.au64.begin(), v.au64.end(), 0ull);
    }
    meta_.clear(); meta_.shrink_to_fit();
    for (GgufTensor& t : tensors_) std::fill(t.name.begin(), t.name.end(), '\0');
    tensors_.clear(); tensors_.shrink_to_fit();
    mapped_ = MappedFile();  // explicit move: implicit copy closed a handle (dead-end)
    base_ = nullptr; mapped_size_ = 0; header_end_ = 0; data_start_ = 0;
}

bool GgufFile::GetU32(const std::string& k, uint32_t& out) const {
    const GgufValue* v = Meta(k); if (!v) return false;
    if (v->kind == GgufValue::U32 || v->kind == GgufValue::U8 || v->kind == GgufValue::U16) { out = (uint32_t)v->u; return true; }
    return false;
}
bool GgufFile::GetI32(const std::string& k, int32_t& out) const {
    const GgufValue* v = Meta(k); if (!v) return false;
    if (v->kind == GgufValue::I32 || v->kind == GgufValue::I8 || v->kind == GgufValue::I16) { out = (int32_t)v->i; return true; }
    return false;
}
bool GgufFile::GetF32(const std::string& k, float& out) const {
    const GgufValue* v = Meta(k); if (!v) return false;
    if (v->kind == GgufValue::F32 || v->kind == GgufValue::F64) { out = (float)v->f; return true; }
    return false;
}
bool GgufFile::GetString(const std::string& k, std::string& out) const {
    const GgufValue* v = Meta(k); if (!v || v->kind != GgufValue::STR) return false;
    out = v->s; return true;
}
bool GgufFile::GetStringArray(const std::string& k, std::vector<std::string>& out) const {
    const GgufValue* v = Meta(k); if (!v || v->kind != GgufValue::ARR_STR) return false;
    out = v->as; return true;
}
bool GgufFile::GetIntArray(const std::string& k, std::vector<int64_t>& out) const {
    const GgufValue* v = Meta(k); if (!v || !v->isIntArray()) return false;
    out.clear(); for (size_t i = 0; i < v->arraySize(); ++i) out.push_back(v->intAt(i)); return true;
}

} // namespace xllm
