// Streaming model upload with 4 MiB staging and sector-aligned writes.
//
// Mirrors the FILE_FLAG_NO_BUFFERING logic currently in src/main.cpp:
//   * Begin opens with CreateFileW(FILE_FLAG_NO_BUFFERING) at a 4 MiB offset.
//   * Append stages into an aligned 4 MiB buffer and writes whole blocks.
//   * Finish pads the unaligned tail to 4096, writes it, then reopens buffered
//     and truncates to the exact expected length (logical byte count preserved).
//
// File I/O is behind IFileBackend so the core is g++-testable off-box.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xbox::llm::upload {

class IFileBackend {
public:
    virtual ~IFileBackend() = default;
    virtual bool open(const std::wstring& path, bool create, bool unbuffered) = 0;
    virtual bool writeAt(const void* data, size_t bytes, uint64_t offset) = 0;
    virtual bool close() = 0;
    virtual bool truncate(uint64_t size) = 0; // buffered reopen + end-of-file
    virtual bool size(uint64_t& out) const = 0;
};

struct UploadResult {
    bool ok = false;
    std::string message;
    uint64_t written = 0;   // logical bytes written (pad excluded)
    uint64_t expected = 0;  // truncation target
    uint64_t fileSize = 0;  // verified on-disk size after truncate
    bool complete = false;
};

// In-memory backend for local tests. Enforces the sector-alignment invariants
// of unbuffered mode so unit tests catch staging bugs.
class MemoryFileBackend : public IFileBackend {
public:
    bool open(const std::wstring& path, bool create, bool unbuffered) override;
    bool writeAt(const void* data, size_t bytes, uint64_t offset) override;
    bool close() override;
    bool truncate(uint64_t size) override;
    bool size(uint64_t& out) const override;

    const std::vector<char>& bytes() const { return data_; }
    void setFailWriteAt(uint64_t offset) { failWriteAt_ = offset; failWriteAtValid_ = true; }

private:
    std::wstring path_;
    bool open_ = false;
    bool unbuffered_ = false;
    std::vector<char> data_;
    uint64_t failWriteAt_ = 0;
    bool failWriteAtValid_ = false;
};

class AlignedUploader {
public:
    static constexpr size_t Block = 4 * 1024 * 1024;
    static constexpr size_t Sector = 4096;

    explicit AlignedUploader(std::shared_ptr<IFileBackend> backend);

    void setDirectory(std::wstring dir);

    UploadResult begin(const std::string& name, uint64_t offset, uint64_t expected);
    UploadResult append(const std::string& body);
    UploadResult finish();

    // JSON status snapshot matching /v1/models/upload/status.
    std::string statusJson() const;

    bool active() const { return active_; }
    uint64_t written() const { return written_ + staged_; }
    size_t staged() const { return staged_; }
    uint64_t expected() const { return expected_; }
    const std::string& name() const { return name_; }
    const std::string& error() const { return error_; }

private:
    std::shared_ptr<IFileBackend> backend_;
    std::wstring directory_;
    bool active_ = false;
    uint64_t written_ = 0;
    uint64_t expected_ = 0;
    size_t staged_ = 0;
    std::string name_;
    std::string error_;

    // Portable 4096-aligned staging allocation.
    std::vector<char> storage_;
    char* stage_ = nullptr;

    void ensureStage();
    bool writeAt(const void* data, size_t bytes, uint64_t offset);
    static std::string escape(const std::string& s);
    static bool validName(const std::string& name);
};

#ifdef _WIN32
std::shared_ptr<IFileBackend> makeWin32FileBackend();
#endif

} // namespace xbox::llm::upload
