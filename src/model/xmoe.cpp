#include "xmoe.h"
#include "../server/json.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>    // POSIX only: guarded, never seen by MSVC
#include <unistd.h>   // POSIX only: guarded, never seen by MSVC
#endif

namespace xllm { namespace slotb {
namespace {
constexpr char kMagic[8] = { 'X','M','O','E','v','1','\0','\0' };
bool aligned(uint64_t x) { return (x & (kXmoePage - 1)) == 0; }

bool ReadExact(void* h, uint64_t off, void* dst, size_t n) {
#ifdef _WIN32
    LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)off;
    HANDLE file = (HANDLE)h;
    if (!SetFilePointerEx(file, li, nullptr, FILE_BEGIN)) return false;
    size_t done = 0;
    while (done < n) {
        DWORD want = (DWORD)std::min<size_t>(n - done, 16u << 20);
        DWORD got = 0;
        if (!ReadFile(file, (uint8_t*)dst + done, want, &got, nullptr) || got != want)
            return false;
        done += got;
    }
    return true;
#else
    size_t done = 0;
    while (done < n) {
        ssize_t got = ::pread((int)(intptr_t)h, (uint8_t*)dst + done, n - done, (off_t)(off + done));
        if (got <= 0) return false;
        done += (size_t)got;
    }
    return true;
#endif
}

GgufType ParseTypeStr(const std::string& s) {
    if (s == "F32")  return GgufType::F32;
    if (s == "F16")  return GgufType::F16;
    if (s == "Q4_0") return GgufType::Q4_0;
    if (s == "Q4_1") return GgufType::Q4_1;
    if (s == "Q5_0") return GgufType::Q5_0;
    if (s == "Q5_1") return GgufType::Q5_1;
    if (s == "Q8_0") return GgufType::Q8_0;
    if (s == "Q8_1") return GgufType::Q8_1;
    if (s == "Q2_K") return GgufType::Q2_K;
    if (s == "Q3_K") return GgufType::Q3_K;
    if (s == "Q4_K") return GgufType::Q4_K;
    if (s == "Q5_K") return GgufType::Q5_K;
    if (s == "Q6_K") return GgufType::Q6_K;
    if (s == "Q8_K") return GgufType::Q8_K;
    if (s == "BF16") return GgufType::BF16;
    return GgufType::UNKNOWN;
}

int LayerFromName(const std::string& name) {
    if (name.compare(0, 4, "blk.") != 0) return -1;
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    return std::atoi(name.c_str() + 4);
}
} // namespace

XmoeFile::~XmoeFile() { Close(); }

void XmoeFile::Close() {
#ifdef _WIN32
    if (handle_) { CloseHandle((HANDLE)handle_); handle_ = nullptr; }
#else
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    table_.clear(); table_.shrink_to_fit();
    skeleton_.clear(); skeleton_.shrink_to_fit();
    skeletonIndex_.clear();
    expertTypes_.clear(); expertTypes_.shrink_to_fit();
    h_ = XmoeHeaderView();
    path_.clear();
}

bool XmoeFile::Open(const std::string& path, std::string* err) {
    Close();
#ifdef _WIN32
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) { if (err) *err = "xmoe CreateFileA failed"; return false; }
    handle_ = f;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { if (err) *err = "xmoe open failed"; return false; }
    fd_ = fd;
#endif
    uint8_t page[kXmoePage];
    if (!ReadExact(NativeHandle(), 0, page, kXmoePage)) {
        if (err) *err = "xmoe header read failed";
        Close();
        return false;
    }
    if (std::memcmp(page, kMagic, 8) != 0) {
        if (err) *err = "bad XMOE magic";
        Close();
        return false;
    }
    uint32_t schema = 0, headerBytes = 0;
    std::memcpy(&schema, page + 8, 4);
    std::memcpy(&headerBytes, page + 12, 4);
    if (schema != 1 || headerBytes != kXmoePage) {
        if (err) *err = "unsupported XMOE schema";
        Close();
        return false;
    }
    uint64_t v[16];
    std::memcpy(v, page + 16, sizeof v);
    h_.fileSize = v[0];  h_.tableOff = v[1];  h_.tableEntries = v[2];
    h_.ggufOff = v[3];   h_.ggufBytes = v[4]; h_.manifestOff = v[5];
    h_.manifestBytes = v[6]; h_.skelOff = v[7]; h_.skelBytes = v[8];
    h_.expertOff = v[9]; h_.expertBytes = v[10]; h_.expertEnd = v[11];
    h_.stride = v[12];   h_.layers = v[13];  h_.experts = v[14];
    h_.reserved = v[15];
    if (!Validate(err)) { Close(); return false; }
    table_.resize((size_t)h_.tableEntries);
    std::vector<uint8_t> raw((size_t)h_.tableEntries * 24);
    if (!ReadExact(NativeHandle(), h_.tableOff, raw.data(), raw.size())) {
        if (err) *err = "xmoe table read failed";
        Close();
        return false;
    }
    for (size_t i = 0; i < table_.size(); ++i) {
        const uint8_t* p = raw.data() + i * 24;
        std::memcpy(&table_[i].offset, p, 8);
        std::memcpy(&table_[i].gate, p + 8, 4);
        std::memcpy(&table_[i].up, p + 12, 4);
        std::memcpy(&table_[i].down, p + 16, 4);
        std::memcpy(&table_[i].flags, p + 20, 4);
    }
    path_ = path;
    return true;
}

bool XmoeFile::Validate(std::string* err) const {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    if (h_.stride != sizeof(XmoeEntry)) return fail("bad XMOE table stride");
    if (h_.layers == 0 || h_.experts == 0 || h_.tableEntries != h_.layers * h_.experts)
        return fail("bad XMOE table size");
    if (!aligned(h_.tableOff) || !aligned(h_.ggufOff) || !aligned(h_.manifestOff) ||
        !aligned(h_.skelOff) || !aligned(h_.expertOff))
        return fail("unaligned XMOE region");
    if (h_.ggufOff + h_.ggufBytes > h_.fileSize) return fail("gguf region beyond EOF");
    if (h_.manifestOff + h_.manifestBytes > h_.fileSize) return fail("manifest region beyond EOF");
    if (h_.skelOff + h_.skelBytes > h_.fileSize) return fail("skeleton region beyond EOF");
    if (h_.expertOff + h_.expertBytes > h_.fileSize) return fail("expert region beyond EOF");
    return true;
}

bool XmoeFile::ReadRange(uint64_t offset, void* dst, size_t bytes, std::string* err) const {
    if (!isOpen() && !table_.empty()) {
        // Note: path_ is set only at the end of Open; guard handle directly below.
    }
#ifdef _WIN32
    if (!handle_) { if (err) *err = "xmoe handle closed"; return false; }
#else
    if (fd_ < 0) { if (err) *err = "xmoe fd closed"; return false; }
#endif
    if (offset > h_.fileSize || bytes > h_.fileSize - offset) {
        if (err) *err = "xmoe read beyond EOF";
        return false;
    }
    if (bytes == 0) return true;
    if (!dst) { if (err) *err = "xmoe null read destination"; return false; }
    if (!ReadExact(NativeHandle(), offset, dst, bytes)) {
        if (err) *err = "xmoe ReadExact failed";
        return false;
    }
    return true;
}

bool XmoeFile::ReadGgufHeader(std::vector<uint8_t>& out, std::string* err) const {
    if (h_.ggufBytes == 0 || h_.ggufBytes > (256ull << 20)) {
        if (err) *err = "invalid xmoe ggufBytes";
        return false;
    }
    out.resize((size_t)h_.ggufBytes);
    return ReadRange(h_.ggufOff, out.data(), out.size(), err);
}

bool XmoeFile::LoadMetadata(xllm::GgufFile& ggufOut, std::string* err) {
    skeleton_.clear();
    skeletonIndex_.clear();
    expertTypes_.assign((size_t)h_.layers, XmoeLayerExpertTypes{});

    std::vector<uint8_t> gbuf;
    if (!ReadGgufHeader(gbuf, err)) return false;
    std::string gerr;
    if (!ggufOut.OpenMemory(gbuf.data(), gbuf.size(), gerr)) {
        if (err) *err = "xmoe embedded GGUF parse failed: " + gerr;
        return false;
    }

    if (h_.manifestBytes == 0 || h_.manifestBytes > (64ull << 20)) {
        if (err) *err = "invalid xmoe manifestBytes";
        return false;
    }
    std::string jsonText((size_t)h_.manifestBytes, '\0');
    if (!ReadRange(h_.manifestOff, jsonText.data(), jsonText.size(), err)) return false;

    using xbox::llm::json::Value;
    Value root;
    std::string perr;
    if (!xbox::llm::json::tryParse(jsonText, root, perr) || !root.isObject()) {
        if (err) *err = "xmoe manifest JSON parse failed: " + perr;
        return false;
    }

    // Extract per-layer expert quant types from `tensors` (and tensor metadata fallback).
    struct TMeta { GgufType type = GgufType::UNKNOWN; std::vector<uint64_t> dims; };
    std::unordered_map<std::string, TMeta> tensorMeta;
    if (const Value* tensors = root.find("tensors"); tensors && tensors->isArray()) {
        for (const Value& tv : tensors->array) {
            if (!tv.isObject()) continue;
            const std::string name = tv.find("name") ? tv.find("name")->asString() : std::string();
            GgufType dt = GgufType::UNKNOWN;
            if (const Value* dtv = tv.find("dtype"); dtv && dtv->isNumber())
                dt = static_cast<GgufType>(static_cast<uint32_t>(dtv->asNumber()));
            else if (const Value* tyv = tv.find("type"); tyv && tyv->isString())
                dt = ParseTypeStr(tyv->asString());

            std::vector<uint64_t> dims;
            if (const Value* dv = tv.find("dims"); dv && dv->isArray()) {
                for (const Value& d : dv->array) {
                    if (d.isNumber()) dims.push_back(static_cast<uint64_t>(d.asNumber()));
                }
            }
            if (!name.empty()) tensorMeta[name] = TMeta{dt, dims};

            const std::string kind = tv.find("kind") ? tv.find("kind")->asString() : std::string();
            if (kind == "expert") {
                const int layer = tv.find("layer") ? static_cast<int>(tv.find("layer")->asNumber(-1)) : -1;
                const std::string part = tv.find("part") ? tv.find("part")->asString() : std::string();
                if (layer >= 0 && (uint64_t)layer < h_.layers) {
                    if (part == "gate") expertTypes_[(size_t)layer].gate = dt;
                    else if (part == "up") expertTypes_[(size_t)layer].up = dt;
                    else if (part == "down") expertTypes_[(size_t)layer].down = dt;
                }
            }
        }
    }

    const Value* skelArr = root.find("skeleton_index");
    if (!skelArr || !skelArr->isArray() || skelArr->array.empty()) {
        if (err) *err = "xmoe manifest missing skeleton_index";
        return false;
    }

    skeleton_.reserve(skelArr->array.size());
    for (const Value& sv : skelArr->array) {
        if (!sv.isObject()) continue;
        XmoeSkeletonTensor st;
        st.name = sv.find("name") ? sv.find("name")->asString() : std::string();
        const uint64_t relOff = sv.find("off") ? static_cast<uint64_t>(sv.find("off")->asNumber()) : 0ull;
        st.bytes = sv.find("span") ? static_cast<uint64_t>(sv.find("span")->asNumber()) : 0ull;
        if (st.name.empty() || st.bytes == 0 || relOff + st.bytes > h_.skelBytes) {
            if (err) *err = "xmoe invalid skeleton_index entry: " + st.name;
            return false;
        }
        st.fileOffset = h_.skelOff + relOff;
        st.layer = LayerFromName(st.name);
        if (const GgufTensor* gt = ggufOut.Find(st.name)) {
            st.type = gt->type;
            st.dims = gt->dims;
        } else {
            auto it = tensorMeta.find(st.name);
            if (it != tensorMeta.end()) {
                st.type = it->second.type;
                st.dims = it->second.dims;
            }
        }
        skeletonIndex_[st.name] = skeleton_.size();
        skeleton_.push_back(std::move(st));
    }
    return true;
}

uint64_t XmoeFile::maxTripleBytes() const {
    uint64_t mx = 0;
    for (const XmoeEntry& e : table_) {
        mx = std::max<uint64_t>(mx, (uint64_t)e.gate + e.up + e.down);
    }
    return mx;
}

const XmoeSkeletonTensor* XmoeFile::FindSkeleton(const std::string& name) const {
    auto it = skeletonIndex_.find(name);
    return it == skeletonIndex_.end() ? nullptr : &skeleton_[it->second];
}

XmoeLayerExpertTypes XmoeFile::LayerExpertTypes(uint32_t layer) const {
    return layer < expertTypes_.size() ? expertTypes_[layer] : XmoeLayerExpertTypes{};
}

}} // namespace xllm::slotb
