// Slot B .xmoe reader: header + O(1) expert offset table + embedded GGUF/manifest.
// Format produced by tools/pack_xmoe.py / tools/repack_moe.py (schema 1).
#pragma once
#include "gguf.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xllm { namespace slotb {

constexpr uint32_t kXmoePage = 4096;

struct XmoeHeaderView {
    uint64_t fileSize = 0, tableOff = 0, tableEntries = 0;
    uint64_t ggufOff = 0, ggufBytes = 0;
    uint64_t manifestOff = 0, manifestBytes = 0;
    uint64_t skelOff = 0, skelBytes = 0;
    uint64_t expertOff = 0, expertBytes = 0, expertEnd = 0;
    uint64_t stride = 0, layers = 0, experts = 0, reserved = 0;
};

// 24 bytes: index = layer * n_expert + expert_id. One miss = one read of
// (gate + up + down) bytes starting at absolute file offset `offset`.
struct XmoeEntry {
    uint64_t offset = 0;
    uint32_t gate = 0, up = 0, down = 0, flags = 0;
};
static_assert(sizeof(XmoeEntry) == 24, "XMOE table stride must stay 24 bytes");

struct XmoeSkeletonTensor {
    std::string name;
    uint64_t fileOffset = 0;   // absolute byte offset inside .xmoe
    uint64_t bytes = 0;
    GgufType type = GgufType::UNKNOWN;
    std::vector<uint64_t> dims;
    int layer = -1;
};

struct XmoeLayerExpertTypes {
    GgufType gate = GgufType::UNKNOWN;
    GgufType up   = GgufType::UNKNOWN;
    GgufType down = GgufType::UNKNOWN;
};

class XmoeFile {
public:
    ~XmoeFile();
    bool Open(const std::string& path, std::string* err);
    void Close();
    bool Validate(std::string* err) const;

    // Reads embedded GGUF metadata into `ggufOut` and parses the JSON manifest
    // (skeleton file offsets + per-layer expert quant types).
    bool LoadMetadata(xllm::GgufFile& ggufOut, std::string* err = nullptr);

    // Positioned read of `bytes` from absolute `.xmoe` file offset `offset`.
    bool ReadRange(uint64_t offset, void* dst, size_t bytes, std::string* err = nullptr) const;
    bool ReadGgufHeader(std::vector<uint8_t>& out, std::string* err = nullptr) const;

    const XmoeHeaderView& header() const { return h_; }
    bool isOpen() const { return !path_.empty(); }

    // O(1): no search, no binary probe, no metadata parse on the miss path.
    const XmoeEntry* Entry(uint32_t layer, uint32_t expert) const {
        if (layer >= h_.layers || expert >= h_.experts) return nullptr;
        return &table_[(size_t)layer * (size_t)h_.experts + expert];
    }
    uint32_t tripleBytes(uint32_t layer, uint32_t expert) const {
        const XmoeEntry* e = Entry(layer, expert);
        return e ? e->gate + e->up + e->down : 0;
    }
    uint64_t maxTripleBytes() const;

    const std::vector<XmoeSkeletonTensor>& skeleton() const { return skeleton_; }
    const XmoeSkeletonTensor* FindSkeleton(const std::string& name) const;
    XmoeLayerExpertTypes LayerExpertTypes(uint32_t layer) const;
    const std::string& path() const { return path_; }

private:
    void* NativeHandle() const {
#ifdef _WIN32
        return handle_;
#else
        return (void*)(intptr_t)fd_;
#endif
    }
    XmoeHeaderView h_;
    std::vector<XmoeEntry> table_;
    std::vector<XmoeSkeletonTensor> skeleton_;
    std::unordered_map<std::string, size_t> skeletonIndex_;
    std::vector<XmoeLayerExpertTypes> expertTypes_;
    std::string path_;
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

}} // namespace xllm::slotb
