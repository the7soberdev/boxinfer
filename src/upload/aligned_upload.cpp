#include "aligned_upload.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace xbox::llm::upload {

bool MemoryFileBackend::open(const std::wstring& path, bool, bool unbuffered) {
    path_ = path;
    open_ = true;
    unbuffered_ = unbuffered;
    return true;
}

bool MemoryFileBackend::writeAt(const void* data, size_t bytes, uint64_t offset) {
    if (!open_) return false;
    if (failWriteAtValid_ && offset == failWriteAt_) return false;
    if (unbuffered_) {
        // Exactly the invariants FILE_FLAG_NO_BUFFERING would enforce.
        if (bytes == 0 || (bytes % AlignedUploader::Sector) != 0) return false;
        if ((offset % AlignedUploader::Sector) != 0) return false;
        if ((reinterpret_cast<uintptr_t>(data) % AlignedUploader::Sector) != 0) return false;
    }
    // Sparse aligned writes are legal for unbuffered files; extend with zeros.
    if (offset > data_.size()) data_.resize(static_cast<size_t>(offset), 0);
    if (offset + bytes > data_.size()) data_.resize(static_cast<size_t>(offset + bytes), 0);
    std::memcpy(data_.data() + offset, data, bytes);
    return true;
}

bool MemoryFileBackend::close() {
    open_ = false;
    return true;
}

bool MemoryFileBackend::truncate(uint64_t size) {
    if (size > data_.size()) data_.resize(static_cast<size_t>(size), 0);
    else data_.resize(static_cast<size_t>(size));
    return true;
}

bool MemoryFileBackend::size(uint64_t& out) const {
    out = data_.size();
    return true;
}

AlignedUploader::AlignedUploader(std::shared_ptr<IFileBackend> backend)
    : backend_(std::move(backend)) {
    ensureStage();
}

void AlignedUploader::setDirectory(std::wstring dir) { directory_ = std::move(dir); }

void AlignedUploader::ensureStage() {
    if (!stage_) {
        storage_.resize(Block + Sector);
        uintptr_t raw = reinterpret_cast<uintptr_t>(storage_.data());
        uintptr_t aligned = (raw + Sector - 1) & ~static_cast<uintptr_t>(Sector - 1);
        stage_ = reinterpret_cast<char*>(aligned);
    }
}

std::string AlignedUploader::escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += static_cast<char>(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o += static_cast<char>(c);
    }
    return o;
}

bool AlignedUploader::validName(const std::string& name) {
    if (name.empty()) return false;
    return name.find('/') == std::string::npos && name.find('\\') == std::string::npos;
}

bool AlignedUploader::writeAt(const void* data, size_t bytes, uint64_t offset) {
    return backend_ && backend_->writeAt(data, bytes, offset);
}

UploadResult AlignedUploader::begin(const std::string& name, uint64_t offset, uint64_t expected) {
    UploadResult r;
    if (offset % Block != 0) { r.message = "offset must be 4MiB aligned"; return r; }
    if (active_) { r.message = "upload already active"; return r; }
    if (!validName(name)) { r.message = "invalid name"; return r; }
    ensureStage();
    if (!stage_) { r.message = "stage alloc failed"; return r; }

    std::wstring wide(name.begin(), name.end());
    std::wstring path = directory_ + L"\\" + wide;
    if (!backend_ || !backend_->open(path, offset == 0, true)) {
        r.message = "open failed";
        return r;
    }

    active_ = true;
    written_ = offset;
    expected_ = expected;
    name_ = name;
    error_.clear();
    r.ok = true;
    r.written = written_;
    r.expected = expected_;
    r.message = "started";
    return r;
}

UploadResult AlignedUploader::append(const std::string& body) {
    UploadResult r;
    if (!active_) { r.message = "no active upload"; return r; }
    size_t pos = 0;
    while (pos < body.size()) {
        size_t take = std::min(Block - static_cast<size_t>(staged_ % Block), body.size() - pos);
        std::memcpy(stage_ + staged_, body.data() + pos, take);
        staged_ += take;
        pos += take;
        if (staged_ == Block) {
            if (!writeAt(stage_, Block, written_)) {
                error_ = "WriteFile failed";
                r.message = error_;
                return r;
            }
            written_ += Block;
            staged_ = 0;
        }
    }
    r.ok = true;
    r.written = written_ + staged_;
    r.expected = expected_;
    r.message = "ok";
    return r;
}

UploadResult AlignedUploader::finish() {
    UploadResult r;
    if (!active_) { r.message = "no active upload"; return r; }

    if (staged_) {
        size_t pad = (Sector - (staged_ % Sector)) % Sector;
        if (pad) std::memset(stage_ + staged_, 0, pad);
        size_t aligned = staged_ + pad;
        if (!writeAt(stage_, aligned, written_)) {
            error_ = "final WriteFile failed";
            r.message = error_;
            return r;
        }
        written_ += staged_; // logical bytes only; padding is not counted
        staged_ = 0;
    }

    backend_->close();
    active_ = false;

    uint64_t target = expected_ ? expected_ : written_;
    bool ok = backend_->truncate(target);
    uint64_t actual = 0;
    if (!backend_->size(actual)) ok = false;
    error_ = ok ? "" : "truncate failed";

    r.ok = ok && actual == target;
    r.written = written_;
    r.expected = target;
    r.fileSize = actual;
    r.complete = r.ok;
    r.message = r.ok ? "complete" : "short";
    return r;
}

std::string AlignedUploader::statusJson() const {
    std::ostringstream os;
    os << "{\"written\":" << (written_ + staged_)
       << ",\"expected\":" << expected_
       << ",\"complete\":" << (expected_ > 0 && written_ + staged_ >= expected_ ? "true" : "false")
       << ",\"error\":\"" << escape(error_) << "\""
       << ",\"name\":\"" << escape(name_) << "\"}";
    return os.str();
}

} // namespace xbox::llm::upload
