// 4 MiB-aligned streaming upload tests using the in-memory backend.
// Mirrors main.cpp's FILE_FLAG_NO_BUFFERING + padded-tail + truncate logic.
#include "../../src/upload/aligned_upload.hpp"

#include <algorithm>
#include <memory>
#include <string>

#include "test_util.hpp"

using namespace xbox::llm::upload;

int main() {
    // --- alignment validation -------------------------------------------
    {
        auto backend = std::make_shared<MemoryFileBackend>();
        AlignedUploader u(backend);
        u.setDirectory(L"C:\\Models");
        auto r = u.begin("model.gguf", 1024, 10); // unaligned offset
        CHECK(!r.ok);
        CHECK(r.message == "offset must be 4MiB aligned");
        r = u.begin("bad/name.gguf", 0, 10);
        CHECK(!r.ok);
        CHECK(r.message == "invalid name");
        CHECK(u.statusJson().find("\"written\":0") != std::string::npos);
    }

    // --- full streaming path: one 4MiB block + unaligned tail ------------
    {
        auto backend = std::make_shared<MemoryFileBackend>();
        AlignedUploader u(backend);
        u.setDirectory(L"C:\\Models");

        const size_t payloadSize = AlignedUploader::Block + 37;
        std::string payload(payloadSize, '\0');
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<char>(i % 251);

        auto r = u.begin("model.gguf", 0, payloadSize);
        CHECK(r.ok);
        CHECK(r.message == "started");
        CHECK(u.active());
        CHECK(u.name() == "model.gguf");

        // Append in deliberately awkward chunk sizes to exercise staging.
        size_t sent = 0;
        while (sent < payload.size()) {
            size_t take = std::min<size_t>(7919, payload.size() - sent); // prime-sized chunks
            r = u.append(payload.substr(sent, take));
            CHECK(r.ok);
            sent += take;
            CHECK(r.written == sent);
        }
        CHECK(u.written() == payloadSize);
        CHECK(u.statusJson().find("\"complete\":true") != std::string::npos); // logical complete

        r = u.finish();
        CHECK(r.ok);
        CHECK(r.complete);
        CHECK(r.message == "complete");
        CHECK(!u.active());
        CHECK(r.expected == payloadSize);
        CHECK(r.written == payloadSize);
        CHECK(r.fileSize == payloadSize);
        CHECK(backend->bytes().size() == payloadSize); // truncate removed the 4096-byte pad
        CHECK(std::string(backend->bytes().data(), backend->bytes().size()) == payload);
        CHECK(u.statusJson().find("\"name\":\"model.gguf\"") != std::string::npos);
    }

    // --- failed aligned write is reported -------------------------------
    {
        auto backend = std::make_shared<MemoryFileBackend>();
        backend->setFailWriteAt(0);
        AlignedUploader u(backend);
        CHECK(u.begin("m.gguf", 0, AlignedUploader::Block).ok);
        std::string block(AlignedUploader::Block, 'x');
        auto r = u.append(block);
        CHECK(!r.ok);
        CHECK(r.message == "WriteFile failed");
        CHECK(u.error() == "WriteFile failed");
    }

    // --- resume at an aligned offset ------------------------------------
    {
        auto backend = std::make_shared<MemoryFileBackend>();
        AlignedUploader u(backend);
        auto r = u.begin("m.gguf", AlignedUploader::Block, AlignedUploader::Block * 2);
        CHECK(r.ok);
        CHECK(u.written() == AlignedUploader::Block);
        std::string block(AlignedUploader::Block, 'z');
        CHECK(u.append(block).ok);
        CHECK(u.finish().complete);
        CHECK(backend->bytes().size() == AlignedUploader::Block * 2);
    }

    return testutil::report("test_upload");
}
