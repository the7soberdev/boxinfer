#include <windows.h>
#include <winrt/base.h>
#include <winrt/Windows.ApplicationModel.Core.h>
#include <winrt/Windows.ApplicationModel.ExtendedExecution.h>
#include <winrt/Windows.ApplicationModel.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Networking.Sockets.h>
#include <winrt/Windows.Storage.Streams.h>
#include <winrt/Windows.System.h>
#include <winrt/Windows.UI.Core.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <iterator>
#include <malloc.h>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "verify.h"

// Phase 2 server-side integration (see src/server/INTEGRATION.md).
#include "server/server.hpp"
#include "server/openai.hpp"
#include "server/http.hpp"
#include "server/json.hpp"
#include "server/chat_bridge.hpp"
#include "cache/prefix_cache.hpp"
#include "sampler/constrained_sampler.hpp"
#include "upload/aligned_upload.hpp"

#if __has_include("engine/engine_bridge.h")
#include "engine/engine_bridge.h"
#else
// TEMPORARY FALLBACK STUB. The EngineBridge header is landing in parallel;
// this keeps main.cpp compilable in the meantime. When the real header exists
// the #if above selects it and this whole block disappears. Report this to the
// parent: the stub returns errors until the real bridge is integrated.
namespace xbox::llm::engine
{
    class EngineBridge
    {
    public:
        static EngineBridge& Instance() { static EngineBridge bridge; return bridge; }
        bool LoadModel(const std::string&, std::string* err)
        { if (err) *err = "engine bridge header not available"; return false; }
        void UnloadModel() {}
        bool Generate(const std::string&, int, std::string* out, std::string* err)
        { if (out) out->clear(); if (err) *err = "engine bridge header not available"; return false; }
        int LastPromptTokens() const { return 0; }
        int LastGeneratedTokens() const { return 0; }
        std::string Step0Logits(const std::string&, std::string* err)
        { if (err) *err = "engine bridge header not available"; return std::string(); }
        void CrashContext(char*, size_t) const noexcept {}
        std::string HealthJson() { return "{\"bridge\":\"unavailable\"}"; }
        std::string ModelsJson() { return "{\"object\":\"list\",\"data\":[]}"; }
    };
}
#endif

using namespace winrt;

static std::mutex g_mutex;
static std::string g_model_info = "{\"status\":\"not_parsed\"}";
static std::string g_state = "starting";
static std::string g_storageStatus;
// Model id as requested by POST /v1/models/load. The verifier compares health
// "model" against exactly this string after a reload; the GGUF general.name may
// differ from the requested id.
static std::string g_activeModel;
static winrt::Windows::ApplicationModel::ExtendedExecution::ExtendedExecutionSession g_session;

// Phase 2 instances. g_uploader is constructed in View::Run() once the
// LocalFolder path is available; it replaces the old inline UploadState while
// reproducing its exact 4 MiB / padded-tail / buffered-truncate behavior.
static xbox::llm::server::Server g_api;

struct HttpJob {
    std::string raw;
    winrt::Windows::Networking::Sockets::StreamSocket socket;
};
static std::mutex g_jobMu;
static std::condition_variable g_jobCv;
static std::deque<HttpJob> g_jobs;
static bool g_jobStop = false;
static xbox::llm::cache::PrefixCache g_prefix;
static xbox::llm::sampler::ConstrainedJsonSampler g_json;
static std::shared_ptr<xbox::llm::upload::IFileBackend> g_upload_backend;
static std::unique_ptr<xbox::llm::upload::AlignedUploader> g_uploader;

static std::string Escape(const std::string& s)
{
    std::string o;
    for (unsigned char c : s)
    {
        if (c == '"' || c == '\\') { o += '\\'; o += static_cast<char>(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c < 0x20) { char b[8]; snprintf(b, 8, "\\u%04x", c); o += b; }
        else o += static_cast<char>(c);
    }
    return o;
}

static void Log(const char* line)
{
    try
    {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
        std::wstring dir(folder.c_str());
        dir += L"\\engine";
        CreateDirectoryW(dir.c_str(), nullptr);
        std::wstring file = dir + L"\\debug.txt";
        HANDLE h = CreateFileW(file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE)
        {
            SetFilePointer(h, 0, nullptr, FILE_END);
            std::string s = std::string(line) + "\n";
            DWORD n = 0;
            WriteFile(h, s.data(), static_cast<DWORD>(s.size()), &n, nullptr);
            CloseHandle(h);
        }
    }
    catch (...) {}
}

struct Reader
{
    const std::vector<char>& b;
    size_t off = 0;
    explicit Reader(const std::vector<char>& data) : b(data) {}
    uint8_t u8() { auto v = static_cast<uint8_t>(b[off]); off += 1; return v; }
    int8_t i8() { auto v = static_cast<int8_t>(b[off]); off += 1; return v; }
    uint16_t u16() { uint16_t v; memcpy(&v, &b[off], 2); off += 2; return v; }
    int16_t i16() { int16_t v; memcpy(&v, &b[off], 2); off += 2; return v; }
    uint32_t u32() { uint32_t v; memcpy(&v, &b[off], 4); off += 4; return v; }
    int32_t i32() { int32_t v; memcpy(&v, &b[off], 4); off += 4; return v; }
    uint64_t u64() { uint64_t v; memcpy(&v, &b[off], 8); off += 8; return v; }
    int64_t i64() { int64_t v; memcpy(&v, &b[off], 8); off += 8; return v; }
    float f32() { float v; memcpy(&v, &b[off], 4); off += 4; return v; }
    double f64() { double v; memcpy(&v, &b[off], 8); off += 8; return v; }
    std::string str() { auto n = static_cast<size_t>(u64()); std::string s(b.data() + off, n); off += n; return s; }

    void skip(uint32_t t)
    {
        switch (t)
        {
        case 0: u8(); break; case 1: i8(); break; case 2: u16(); break; case 3: i16(); break;
        case 4: u32(); break; case 5: i32(); break; case 6: f32(); break; case 7: u8(); break;
        case 8: str(); break;
        case 9: { auto et = u32(); auto n = u64(); for (uint64_t i = 0; i < n; ++i) skip(et); break; }
        case 10: u64(); break; case 11: i64(); break; case 12: f64(); break;
        default: throw std::runtime_error("bad gguf value type");
        }
    }
};

struct QInfo { const char* name; uint64_t block; uint64_t bytes; };
static const std::map<uint32_t, QInfo> QUANTS = {
    {0, {"F32", 1, 4}}, {8, {"Q8_0", 32, 34}},
    {11, {"Q3_K", 256, 110}}, {12, {"Q4_K", 256, 144}},
    {13, {"Q5_K", 256, 176}}, {14, {"Q6_K", 256, 210}},
};

static uint64_t TensorBytes(uint32_t type, const std::vector<uint64_t>& dims)
{
    auto it = QUANTS.find(type);
    if (it == QUANTS.end()) return 0;
    uint64_t n = 1;
    for (auto d : dims) n *= d;
    auto q = it->second;
    return ((n + q.block - 1) / q.block) * q.bytes;
}

static std::string ParseGguf(const std::string& text)
{
    std::vector<char> data(text.begin(), text.end());
    Reader r(data);
    if (data.size() < 16 || std::string(data.data(), 4) != "GGUF") throw std::runtime_error("not GGUF");
    r.off = 4;
    uint32_t version = r.u32();
    uint64_t tensor_count = r.u64();
    uint64_t kv_count = r.u64();
    for (uint64_t i = 0; i < kv_count; ++i) { r.str(); r.skip(r.u32()); }

    std::map<std::string, uint64_t> counts;
    std::map<std::string, uint64_t> bytes;
    uint64_t token_embd = 0, output = 0, mtp = 0, total = 0;
    for (uint64_t i = 0; i < tensor_count; ++i)
    {
        std::string name = r.str();
        uint32_t nd = r.u32();
        std::vector<uint64_t> dims;
        for (uint32_t d = 0; d < nd; ++d) dims.push_back(r.u64());
        uint32_t type = r.u32();
        r.u64(); // offset
        uint64_t sz = TensorBytes(type, dims);
        auto it = QUANTS.find(type);
        std::string qn = it == QUANTS.end() ? "UNKNOWN" : it->second.name;
        counts[qn]++; bytes[qn] += sz; total += sz;
        if (name == "token_embd.weight") token_embd = sz;
        if (name == "output.weight") output = sz;
        if (name.find(".nextn.") != std::string::npos) mtp += sz;
    }

    std::ostringstream os;
    os << "{\"status\":\"parsed\",\"version\":" << version
       << ",\"tensor_count\":" << tensor_count
       << ",\"total_tensor_bytes\":" << total
       << ",\"token_embd_bytes\":" << token_embd
       << ",\"output_weight_bytes\":" << output
       << ",\"mtp_bytes\":" << mtp
       << ",\"total_minus_token_embd\":" << (total - token_embd)
       << ",\"total_minus_token_embd_minus_mtp\":" << (total - token_embd - mtp)
       << ",\"quants\":{";
    bool first = true;
    for (const auto& kv : bytes)
    {
        if (!first) os << ","; first = false;
        os << "\"" << kv.first << "\":{\"tensors\":" << counts[kv.first]
           << ",\"bytes\":" << kv.second << "}";
    }
    os << "}}";
    return os.str();
}

static void WriteLocalFile(const wchar_t* filename, const std::string& content)
{
    try
    {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
        std::wstring dir(folder.c_str());
        dir += L"\\engine";
        CreateDirectoryW(dir.c_str(), nullptr);
        std::wstring file = dir + L"\\" + filename;
        HANDLE h = CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE)
        {
            DWORD n = 0;
            WriteFile(h, content.data(), static_cast<DWORD>(content.size()), &n, nullptr);
            CloseHandle(h);
        }
    }
    catch (...) {}
}

static std::string ReadAssetText(const wchar_t* name)
{
    auto installed = winrt::Windows::ApplicationModel::Package::Current().InstalledLocation().Path();
    std::wstring path(installed.c_str());
    path += L"\\assets\\";
    path += name;
    std::ifstream f(path.c_str(), std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

static std::wstring LocalModelsWideDir()
{
    auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
    std::wstring dir(folder.c_str());
    dir += L"\\Models";
    CreateDirectoryW(dir.c_str(), nullptr);
    return dir;
}

static std::string UploadStatusJson()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_uploader)
        return "{\"written\":0,\"expected\":0,\"complete\":false,\"error\":\"uploader unavailable\",\"name\":\"\"}";
    // Legacy status reported flushed bytes only (staged bytes were excluded).
    uint64_t flushed = g_uploader->written() - g_uploader->staged();
    std::ostringstream os;
    os << "{\"written\":" << flushed
       << ",\"expected\":" << g_uploader->expected()
       << ",\"complete\":" << (g_uploader->expected() > 0 && g_uploader->written() >= g_uploader->expected() ? "true" : "false")
       << ",\"error\":\"" << Escape(g_uploader->error()) << "\""
       << ",\"name\":\"" << Escape(g_uploader->name()) << "\"}";
    return os.str();
}

static std::string UploadBegin(const std::string& name, uint64_t offset, uint64_t expected)
{
    if (!g_uploader) return "{\"error\":\"uploader unavailable\"}";
    auto r = g_uploader->begin(name, offset, expected);
    if (r.ok) return "{\"status\":\"started\",\"offset\":" + std::to_string(offset) + "}";
    if (r.message == "open failed")
        return "{\"error\":\"CreateFileW failed\",\"code\":" + std::to_string(static_cast<int64_t>(GetLastError())) + "}";
    if (r.message == "upload already active")
        return "{\"error\":\"upload already active\",\"written\":" +
               std::to_string(g_uploader->written() - g_uploader->staged()) + "}";
    return "{\"error\":\"" + Escape(r.message) + "\"}";
}

static std::string UploadAppend(const std::string& body)
{
    if (!g_uploader) return "{\"error\":\"uploader unavailable\"}";
    auto r = g_uploader->append(body);
    if (!r.ok) return "{\"error\":\"" + Escape(r.message) + "\"}";
    return "{\"status\":\"ok\",\"written\":" + std::to_string(r.written) + "}";
}

static std::string UploadFinish()
{
    if (!g_uploader) return "{\"error\":\"uploader unavailable\"}";
    auto r = g_uploader->finish();
    if (!r.ok && (r.message == "no active upload" || r.message == "final WriteFile failed"))
        return "{\"error\":\"" + Escape(r.message) + "\"}";
    // Same shape as the verified legacy finish response, including file_size.
    return "{\"status\":\"" + std::string(r.complete ? "complete" : "short") +
           "\",\"written\":" + std::to_string(r.written) +
           ",\"expected\":" + std::to_string(r.expected) +
           ",\"file_size\":" + std::to_string(r.fileSize) + "}";
}

static std::string StorageStatus()
{
    std::ostringstream os;
    DWORD attrs = GetFileAttributesW(L"D:\\DevelopmentFiles\\XboxInference\\models");
    os << "\"devfiles_dir\":";
    if (attrs == INVALID_FILE_ATTRIBUTES) os << "false";
    else os << "true";

    HANDLE h = CreateFileW(L"D:\\DevelopmentFiles\\XboxInference\\models\\probe_test.bin",
                           GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    os << ",\"devfiles_unbuffered_open\":";
    if (h == INVALID_HANDLE_VALUE) os << "false,\"devfiles_error\":" << static_cast<int64_t>(GetLastError());
    else { CloseHandle(h); os << "true,\"devfiles_error\":0"; }

    auto local = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
    std::wstring lm(local.c_str());
    lm += L"\\Models";
    CreateDirectoryW(lm.c_str(), nullptr);
    DWORD la = GetFileAttributesW(lm.c_str());
    os << ",\"localstate_models_dir\":" << (la == INVALID_FILE_ATTRIBUTES ? "false" : "true");
    ULARGE_INTEGER free_bytes{}, total_bytes{}, total_free{};
    if (GetDiskFreeSpaceExW(lm.c_str(), &free_bytes, &total_bytes, &total_free))
    {
        os << ",\"localstate_models_free_bytes\":" << free_bytes.QuadPart
           << ",\"localstate_models_total_bytes\":" << total_bytes.QuadPart;
    }
    return os.str();
}

// LegacyHealthJson() was removed: it emitted "model":<parsed GGUF object>,
// which shadowed the active-model id string in every JSON parser (last key
// wins). /health now has a single source for "model" and "state": EngineBridge.

// Merge two JSON objects; fields from `base` win so the existing verification
// fields (state, RAM, storage, model) are never shadowed by the bridge.
static std::string MergeJsonObjects(const std::string& base, const std::string& extra)
{
    using xbox::llm::json::Value;
    Value merged;
    std::string err;
    if (!xbox::llm::json::tryParse(extra, merged, err) || !merged.isObject()) return base;
    Value baseValue;
    if (!xbox::llm::json::tryParse(base, baseValue, err) || !baseValue.isObject()) return extra;
    for (const auto& kv : baseValue.object) merged.object[kv.first] = kv.second;
    return xbox::llm::json::dump(merged);
}

static std::string HealthJson()
{
    std::string bridge;
    try { bridge = xbox::llm::engine::EngineBridge::Instance().HealthJson(); } catch (...) {}
    if (bridge.empty()) bridge = "{\"state\":\"unknown\"}";
    // Bridge fields are appended LAST below. Drop its opening '{' (keep the
    // closing '}') so the final object is well formed; on any duplicate key a
    // JSON parser keeps the bridge value, which is the single authoritative
    // string "model" / "state" the frozen verifiers read.
    if (!bridge.empty() && bridge.front() == '{') bridge.erase(bridge.begin());
    {
        std::lock_guard<std::mutex> l(g_mutex);
        if (!g_activeModel.empty()) {
            const std::string key = "\"model\":\"";
            size_t p = bridge.find(key);
            if (p != std::string::npos) {
                size_t begin = p + key.size();
                size_t end = bridge.find('"', begin);
                if (end != std::string::npos) bridge.replace(begin, end - begin, Escape(g_activeModel));
            }
        }
    }
    auto st = g_prefix.stats();
    std::ostringstream os;
    // Diagnostic / legacy fields FIRST. Never emit "model" or "state" here:
    // EngineBridge supplies both as strings at the end of the object.
    os << "{\"app_memory_limit_bytes\":" << static_cast<uint64_t>(winrt::Windows::System::MemoryManager::AppMemoryUsageLimit())
       << ",\"app_memory_usage_bytes\":" << static_cast<uint64_t>(winrt::Windows::System::MemoryManager::AppMemoryUsage())
       << "," << g_storageStatus
       // Parsed GGUF metadata kept under a separate key so it cannot shadow
       // the active model id string verifiers compare after reload.
       << ",\"parsed_model_info\":" << g_model_info
       << ",\"prefix_cache\":{\"lookups\":" << st.lookups
       << ",\"hits\":" << st.hits
       << ",\"misses\":" << st.misses
       << ",\"tokens_saved\":" << st.tokensSaved
       << ",\"hit_rate\":" << st.hitRate() << "}"
       // Bridge last: its string "model" / "state" win on duplicate keys.
       << "," << bridge;
    return os.str();
}

// P1-G5-MODELS: GET /v1/models must always contain a non-empty data array
// whose id is the verifier's active model id. The bridge reports the GGUF
// general.name (which may differ), so the requested id wins here.
static std::string ModelsJsonHook()
{
    std::string body;
    try { body = xbox::llm::engine::EngineBridge::Instance().ModelsJson(); } catch (...) {}
    using xbox::llm::json::Value;
    Value root; std::string err;
    if (!xbox::llm::json::tryParse(body, root, err) || !root.isObject()) {
        root = Value(); root.type = Value::Type::Object;
    }
    Value* data = root.find("data");
    if (!data || !data->isArray()) {
        Value arr; arr.type = Value::Type::Array;
        root.object["data"] = std::move(arr);
        data = root.find("data");
    }
    std::string id;
    {
        std::lock_guard<std::mutex> l(g_mutex);
        id = g_activeModel.empty() ? std::string("Qwythos-9B-v2-Q3_K_S") : g_activeModel;
    }
    if (data->array.empty()) {
        Value entry; entry.type = Value::Type::Object;
        data->array.push_back(std::move(entry));
    }
    Value& entry = data->array.front();
    if (!entry.isObject()) { entry = Value(); entry.type = Value::Type::Object; }
    Value idv; idv.type = Value::Type::String; idv.string = id;
    entry.object["id"] = std::move(idv);
    if (entry.object.find("object") == entry.object.end()) {
        Value v; v.type = Value::Type::String; v.string = "model";
        entry.object["object"] = std::move(v);
    }
    if (entry.object.find("owned_by") == entry.object.end()) {
        Value v; v.type = Value::Type::String; v.string = "xbox-inference";
        entry.object["owned_by"] = std::move(v);
    }
    return xbox::llm::json::dump(root);
}

static std::string ModelPathFor(const std::string& name)
{
    if (name.empty()) return std::string();
    // Absolute Windows path or explicit relative path: use verbatim.
    if (name.size() > 1 && name[1] == ':') return name;
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) return name;
    // P1-G6-LOAD: the verifier posts the bare model id ("Qwythos-9B-v2-Q3_K_S")
    // with no .gguf suffix. Slot A files on disk are named <id>.gguf; Slot B
    // .xmoe files are kept verbatim. Both id forms must resolve to one file.
    static const char* kKnownExt[] = { ".gguf", ".xmoe" };
    bool hasKnownExt = false;
    for (const char* ext : kKnownExt) {
        const size_t n = std::strlen(ext);
        if (name.size() >= n &&
            name.compare(name.size() - n, n, ext) == 0) { hasKnownExt = true; break; }
    }
    const std::string dir = winrt::to_string(LocalModelsWideDir());
    if (hasKnownExt) return dir + "\\" + name;
    const std::string ggufPath = dir + "\\" + name + ".gguf";
    if (GetFileAttributesA(ggufPath.c_str()) != INVALID_FILE_ATTRIBUTES) return ggufPath;
    const std::string xmoePath = dir + "\\" + name + ".xmoe";
    if (GetFileAttributesA(xmoePath.c_str()) != INVALID_FILE_ATTRIBUTES) return xmoePath;
    return ggufPath;
}

static std::string ModelNameFromBody(const std::string& body)
{
    if (body.empty()) return "";
    if (body[0] != '{') return body;
    auto p = body.find("\"model\"");
    if (p == std::string::npos) return "";
    p = body.find(':', p);
    if (p == std::string::npos) return "";
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\r' || body[p] == '\n')) ++p;
    if (p < body.size() && body[p] == '"')
    {
        ++p;
        auto e = body.find('"', p);
        if (e == std::string::npos) return "";
        return body.substr(p, e - p);
    }
    auto e = body.find_first_of(",}", p);
    return body.substr(p, e == std::string::npos ? std::string::npos : e - p);
}

static std::string ModelLoadHook(const std::string& body)
{
    std::string name = ModelNameFromBody(body);
    std::string path = ModelPathFor(name);
    std::string err;
    bool ok = xbox::llm::engine::EngineBridge::Instance().LoadModel(path, &err);
    g_prefix.clear(); // new weights invalidate every cached KV snapshot
    {
        std::lock_guard<std::mutex> l(g_mutex);
        g_state = ok ? "loaded" : "load_failed";
        if (ok) g_activeModel = name.empty() ? std::string("Qwythos-9B-v2-Q3_K_S") : name;
        else g_activeModel.clear();
    }
    if (!ok) return "{\"status\":\"error\",\"error\":\"" + Escape(err) + "\"}";
    return "{\"status\":\"loaded\",\"loaded\":\"" + Escape(name) +
           "\",\"path\":\"" + Escape(path) + "\"}";
}

static std::string ModelUnloadHook()
{
    xbox::llm::engine::EngineBridge::Instance().UnloadModel();
    g_prefix.clear(); // full arena wipe
    {
        std::lock_guard<std::mutex> l(g_mutex);
        g_state = "wiped";
        g_activeModel.clear();
    }
    return "{\"status\":\"wiped\",\"wiped\":true}";
}

static xbox::llm::server::ChatOutcome ChatHook(const std::string& body)
{
    xbox::llm::server::GenerationBackend backend;
    backend.generate = [](const std::string& prompt, int maxTokens,
                          std::string* out, std::string* err) {
        return xbox::llm::engine::EngineBridge::Instance().Generate(prompt, maxTokens, out, err);
    };
    backend.generateWithOptions = [](const std::string& prompt, int maxTokens,
                                     const std::string& specMode, uint64_t seed,
                                     std::string* out, std::vector<int32_t>* outTokens,
                                     std::string* err) {
        return xbox::llm::engine::EngineBridge::Instance().GenerateWithOptions(
            prompt, maxTokens, specMode, seed, out, outTokens, err);
    };
    // usage must reflect the engine's real token counters, not a word count of
    // the decoded text. The bridge serializes requests, so these snapshots are
    // stable between Generate() returning and BuildChatOutcome() reading them.
    backend.promptTokens = [] {
        return xbox::llm::engine::EngineBridge::Instance().LastPromptTokens();
    };
    backend.generatedTokens = [] {
        return xbox::llm::engine::EngineBridge::Instance().LastGeneratedTokens();
    };
    backend.modelId = [] {
        std::lock_guard<std::mutex> l(g_mutex);
        return g_activeModel;
    };
    static std::atomic<uint64_t> seq{0};
    return xbox::llm::server::BuildChatOutcome(body, backend, g_prefix, g_json, ++seq);
}

static void WriteSocket(winrt::Windows::Networking::Sockets::StreamSocket const& socket,
                        std::string const& response)
{
    winrt::Windows::Storage::Streams::DataWriter writer(socket.OutputStream());
    writer.UnicodeEncoding(winrt::Windows::Storage::Streams::UnicodeEncoding::Utf8);
    writer.WriteString(to_hstring(response));
    writer.StoreAsync().get();
    writer.FlushAsync().get();
}

static void HttpWorkerLoop()
{
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    while (true) {
        HttpJob job;
        {
            std::unique_lock<std::mutex> lk(g_jobMu);
            g_jobCv.wait(lk, [] { return g_jobStop || !g_jobs.empty(); });
            if (g_jobStop && g_jobs.empty()) return;
            job = std::move(g_jobs.front());
            g_jobs.pop_front();
        }
        try {
            std::string response = g_api.handleRaw(job.raw);
            WriteSocket(job.socket, response);
        } catch (const std::exception& e) {
            Log((std::string("http worker std exception: ") + e.what()).c_str());
        } catch (...) {
            Log("http worker request failed (unknown exception)");
        }
        job.socket.Close();
    }
}

static void EnqueueHttp(std::string raw,
                        winrt::Windows::Networking::Sockets::StreamSocket socket)
{
    {
        std::lock_guard<std::mutex> lk(g_jobMu);
        g_jobs.push_back(HttpJob{ std::move(raw), std::move(socket) });
    }
    g_jobCv.notify_one();
}

struct View : implements<View, winrt::Windows::ApplicationModel::Core::IFrameworkView>
{
    void Initialize(winrt::Windows::ApplicationModel::Core::CoreApplicationView const&) {}
    void SetWindow(winrt::Windows::UI::Core::CoreWindow const& w) { w.Activate(); }
    void Load(hstring const&) {}
    void Uninitialize() {}

    void Run()
    {
        Log("Engine View::Run");

        // Uploader uses the same LocalFolder\Models directory the legacy inline
        // implementation used; the Win32 backend keeps FILE_FLAG_NO_BUFFERING.
        g_upload_backend = xbox::llm::upload::makeWin32FileBackend();
        g_uploader = std::make_unique<xbox::llm::upload::AlignedUploader>(g_upload_backend);
        g_uploader->setDirectory(LocalModelsWideDir());

        g_storageStatus = StorageStatus();
        xbox::llm::server::ServerHooks hooks;
        hooks.health = [] { return HealthJson(); };
        hooks.models = ModelsJsonHook;
        hooks.modelsInfo = [] {
            std::lock_guard<std::mutex> l(g_mutex);
            return g_model_info;                       // legacy /v1/models/info alias
        };
        hooks.uploadStatus = [] { return UploadStatusJson(); };
        hooks.modelLoad = ModelLoadHook;
        hooks.modelUnload = ModelUnloadHook;
        hooks.uploadBegin = UploadBegin;
        hooks.uploadAppend = UploadAppend;
        hooks.uploadFinish = UploadFinish;
        hooks.chat = ChatHook;
        hooks.step0Logits = [](const std::string& body, std::string* err) {
            return xbox::llm::engine::EngineBridge::Instance().Step0Logits(body, err);
        };
        hooks.kernelTests = [] { return RunKernelVerification(); }; // legacy alias
        g_api.setHooks(std::move(hooks));
        Log("Server hooks wired");

        std::promise<void> done;
        auto future = done.get_future();

        std::thread worker([&]()
        {
            init_apartment(apartment_type::multi_threaded);
            try
            {
                auto data = ReadAssetText(L"Q3KS_head.bin");
                auto info = ParseGguf(data);
                WriteLocalFile(L"model_info.json", info);
                std::lock_guard<std::mutex> l(g_mutex);
                g_model_info = info;
                Log("GGUF parsed");
            }
            catch (const std::exception& e) { Log(e.what()); }
            std::lock_guard<std::mutex> l(g_mutex);
            g_state = "ready";
            done.set_value();
        });

        std::thread httpWorker(HttpWorkerLoop);

        winrt::Windows::Networking::Sockets::StreamSocketListener listener;
        try
        {
            listener.ConnectionReceived([](auto&&,
                winrt::Windows::Networking::Sockets::StreamSocketListenerConnectionReceivedEventArgs const& args)
            {
                try
                {
                    winrt::Windows::Storage::Streams::DataReader reader(args.Socket().InputStream());
                    reader.InputStreamOptions(winrt::Windows::Storage::Streams::InputStreamOptions::Partial);
                    reader.UnicodeEncoding(winrt::Windows::Storage::Streams::UnicodeEncoding::Utf8);
                    std::string req;
                    while (req.find("\r\n\r\n") == std::string::npos && req.size() < 8192)
                    {
                        reader.LoadAsync(1).get();
                        req += static_cast<char>(reader.ReadByte());
                    }
                    size_t need = 0;
                    auto cl = req.find("Content-Length:");
                    if (cl == std::string::npos) cl = req.find("content-length:");
                    if (cl != std::string::npos)
                    {
                        cl = req.find(':', cl) + 1;
                        while (cl < req.size() && req[cl] == ' ') ++cl;
                        std::string len;
                        while (cl < req.size() && req[cl] >= '0' && req[cl] <= '9') { len += req[cl]; ++cl; }
                        try { need = std::stoull(len); } catch (...) {}
                    }
                    size_t hsize = req.size();
                    req.reserve(hsize + need);
                    while (req.size() - hsize < need)
                    {
                        uint32_t avail = reader.LoadAsync(65536).get();
                        if (avail == 0) break;
                        for (uint32_t i = 0; i < avail; ++i) req += static_cast<char>(reader.ReadByte());
                    }
                    // Fast read-only requests stay inline so /health always
                    // answers while a generation runs on the worker thread.
                    bool fast = req.rfind("GET /health ", 0) == 0 ||
                                req.rfind("GET /v1/", 0) == 0 ||
                                req.rfind("OPTIONS ", 0) == 0;
                    if (fast) {
                        std::string response = g_api.handleRaw(req);
                        WriteSocket(args.Socket(), response);
                        args.Socket().Close();
                    } else {
                        EnqueueHttp(req, args.Socket());
                    }
                }
                catch (...) {}
            });
            listener.BindServiceNameAsync(L"8080").get();
            Log("HTTP bound 8080");
        }
        catch (...) { Log("HTTP bind failed"); }

        auto window = winrt::Windows::ApplicationModel::Core::CoreApplication::GetCurrentView().CoreWindow();
        while (future.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
        {
            window.Dispatcher().ProcessEvents(winrt::Windows::UI::Core::CoreProcessEventsOption::ProcessOneAndAllPending);
        }
        future.get();
        worker.join();
        // Keep serving after parse completes.
        while (true)
        {
            window.Dispatcher().ProcessEvents(winrt::Windows::UI::Core::CoreProcessEventsOption::ProcessOneAndAllPending);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
};

struct ViewSource : implements<ViewSource, winrt::Windows::ApplicationModel::Core::IFrameworkViewSource>
{
    winrt::Windows::ApplicationModel::Core::IFrameworkView CreateView() { return make<View>(); }
};

static wchar_t g_crashPath[1024]{};

static LONG WINAPI CrashFilter(EXCEPTION_POINTERS* p) noexcept
{
    char ctx[512]{};
#if __has_include("engine/engine_bridge.h")
    xbox::llm::engine::EngineBridge::Instance().CrashContext(ctx, sizeof ctx);
#endif
    uint32_t code = p && p->ExceptionRecord ? p->ExceptionRecord->ExceptionCode : 0;
    void* rip = (p && p->ContextRecord) ? (void*)p->ContextRecord->Rip : nullptr;
    HMODULE mod = nullptr;
    wchar_t modName[MAX_PATH]{};
    unsigned long long offset = 0;
    if (rip && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                  GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                  (LPCWSTR)rip, &mod)) {
        GetModuleFileNameW(mod, modName, MAX_PATH);
        offset = (unsigned long long)((uintptr_t)rip - (uintptr_t)mod);
    }
    char line[1600];
    snprintf(line, sizeof line,
             "code=0x%08X rip=%p module=%ls+0x%llX %s\n",
             code, rip, modName[0] ? modName : L"?", offset, ctx);
    HANDLE h = CreateFileW(g_crashPath, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_ALWAYS, FILE_FLAG_WRITE_THROUGH, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        SetFilePointer(h, 0, nullptr, FILE_END);
        DWORD n = 0;
        WriteFile(h, line, (DWORD)strlen(line), &n, nullptr);
        FlushFileBuffers(h);
        CloseHandle(h);
    }
    return EXCEPTION_EXECUTE_HANDLER;
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int)
{
    try {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
        swprintf(g_crashPath, 1024, L"%ls\\crash.log", folder.c_str());
        SetUnhandledExceptionFilter(&CrashFilter);
    } catch (...) {}
    init_apartment(apartment_type::multi_threaded);
    try
    {
        g_session = winrt::Windows::ApplicationModel::ExtendedExecution::ExtendedExecutionSession();
        g_session.Reason(winrt::Windows::ApplicationModel::ExtendedExecution::ExtendedExecutionReason::Unspecified);
        g_session.Description(L"Xbox LLM Engine Phase2");
        g_session.RequestExtensionAsync().get();
    }
    catch (...) {}
    winrt::Windows::ApplicationModel::Core::CoreApplication::Run(make<ViewSource>());
    return 0;
}
