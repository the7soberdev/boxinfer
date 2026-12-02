// Win32 implementation of IFileBackend. Only this translation unit includes
// windows.h; the portable core and g++ tests never see it.
#ifdef _WIN32

#include "aligned_upload.hpp"

#include <windows.h>

namespace xbox::llm::upload {
namespace {

class Win32FileBackend : public IFileBackend {
public:
    bool open(const std::wstring& path, bool create, bool unbuffered) override {
        path_ = path;
        if (h_ != INVALID_HANDLE_VALUE) { CloseHandle(h_); h_ = INVALID_HANDLE_VALUE; }
        DWORD flags = FILE_ATTRIBUTE_NORMAL | (unbuffered ? FILE_FLAG_NO_BUFFERING : 0);
        h_ = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                         create ? CREATE_ALWAYS : OPEN_ALWAYS, flags, nullptr);
        return h_ != INVALID_HANDLE_VALUE;
    }

    bool writeAt(const void* data, size_t bytes, uint64_t offset) override {
        if (h_ == INVALID_HANDLE_VALUE || bytes > 0xffffffffull) return false;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(offset & 0xffffffffull);
        ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD transferred = 0;
        BOOL ok = WriteFile(h_, data, static_cast<DWORD>(bytes), &transferred, &ov);
        return ok && transferred == bytes;
    }

    bool close() override {
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
        return true;
    }

    bool truncate(uint64_t size) override {
        // Reopen buffered (no FILE_FLAG_NO_BUFFERING) so an unaligned EOF is legal.
        HANDLE h = CreateFileW(path_.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER pos{};
        pos.QuadPart = static_cast<int64_t>(size);
        bool ok = SetFilePointerEx(h, pos, nullptr, FILE_BEGIN) && SetEndOfFile(h);
        CloseHandle(h);
        return ok;
    }

    bool size(uint64_t& out) const override {
        HANDLE h = CreateFileW(path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER v{};
        bool ok = GetFileSizeEx(h, &v) != 0;
        CloseHandle(h);
        if (ok) out = static_cast<uint64_t>(v.QuadPart);
        return ok;
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    std::wstring path_;
};

} // namespace

std::shared_ptr<IFileBackend> makeWin32FileBackend() {
    return std::make_shared<Win32FileBackend>();
}

} // namespace xbox::llm::upload

#endif // _WIN32
