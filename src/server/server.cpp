#include "server.hpp"

#include "http.hpp"
#include "json.hpp"

#include <chrono>
#include <sstream>

namespace xbox::llm::server {
namespace {

const char* kDefaultModelId = "Qwythos-9B-v2-Q3_K_S";

std::string defaultModelsJson() {
    int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    std::ostringstream os;
    os << "{\"object\":\"list\",\"data\":[{\"id\":\"" << kDefaultModelId
       << "\",\"object\":\"model\",\"created\":" << created
       << ",\"owned_by\":\"xbox-inference\"}]}";
    return os.str();
}

// RAII guard: guarantees lockActiveModel_ is cleared even if a hook throws.
class ScopedModelLock {
public:
    ScopedModelLock(std::mutex& m, bool& flag) : m_(m), flag_(flag) {
        std::lock_guard<std::mutex> l(m_);
        flag_ = true;
    }
    ~ScopedModelLock() {
        std::lock_guard<std::mutex> l(m_);
        flag_ = false;
    }
private:
    std::mutex& m_;
    bool& flag_;
};

} // namespace

void Server::setHooks(ServerHooks hooks) {
    std::lock_guard<std::mutex> l(mutex_);
    hooks_ = std::move(hooks);
}

std::string Server::handleRaw(const std::string& raw) {
    http::HttpRequest req;
    http::ParseStatus st = http::parseRequest(raw, req);
    if (st == http::ParseStatus::Incomplete)
        return http::serializeJson(errorJson("incomplete HTTP request"), 400);
    if (st == http::ParseStatus::Error)
        return http::serializeJson(errorJson("malformed HTTP request"), 400);

    // Count every request, including the fast read-only path, but do NOT take
    // requestMutex_ there: /health must stay <100 ms while a generation runs.
    // mutex_ is only held for short hook copies / flag flips, never during a
    // generation, so this increment cannot block behind the engine.
    {
        std::lock_guard<std::mutex> l(mutex_);
        ++requestCount_;
    }

    // Health and read-only model queries must never wait behind a generation.
    if (isFastRequest(req)) {
        return http::serialize(handle(req));
    }

    // One lock for the entire request: no interleaving of generation with model
    // load/unload/upload on the single inference arena.
    std::lock_guard<std::mutex> serial(requestMutex_);
    return http::serialize(handle(req));
}

http::HttpResponse Server::handle(const http::HttpRequest& req) {
    return dispatch(req);
}

http::HttpResponse Server::dispatch(const http::HttpRequest& req) {
    // CORS preflight is always accepted, regardless of active model state.
    if (req.method == "OPTIONS") return http::optionsResponse();

    const std::string& path = req.path;
    const std::string& method = req.method;

    if (method == "GET" && path == "/health") {
        std::function<std::string()> h;
        { std::lock_guard<std::mutex> l(mutex_); h = hooks_.health; }
        std::string body = h ? h() : "{\"state\":\"unknown\"}";
        return http::jsonResponse(body);
    }

    if (method == "GET" && path == "/v1/models") {
        std::function<std::string()> h;
        { std::lock_guard<std::mutex> l(mutex_); h = hooks_.models; }
        return http::jsonResponse(h ? h() : defaultModelsJson());
    }

    // Legacy GGUF-info alias used by the existing verification harness.
    if (method == "GET" && path == "/v1/models/info") {
        std::function<std::string()> h;
        { std::lock_guard<std::mutex> l(mutex_); h = hooks_.modelsInfo ? hooks_.modelsInfo : hooks_.models; }
        return http::jsonResponse(h ? h() : defaultModelsJson());
    }

    if (method == "GET" && path == "/v1/models/upload/status") {
        std::function<std::string()> h;
        { std::lock_guard<std::mutex> l(mutex_); h = hooks_.uploadStatus; }
        return http::jsonResponse(h ? h() : "{\"written\":0,\"expected\":0,\"complete\":false}");
    }

    if (method == "GET" && path == "/v1/tests/kernels") {
        std::function<std::string()> h;
        { std::lock_guard<std::mutex> l(mutex_); h = hooks_.kernelTests; }
        if (!h) return http::errorResponse(404, errorJson("kernel tests not available", "not_found_error"));
        return http::jsonResponse(h());
    }

    // Model mutations: acquire the active-model lock for the whole operation.
    if (method == "POST" && path == "/v1/models/load") {
        std::function<std::string(const std::string&)> h;
        { std::lock_guard<std::mutex> l(mutex_); h = hooks_.modelLoad; }
        ScopedModelLock lock(mutex_, lockActiveModel_);
        std::string body = h ? h(req.body) : "{\"status\":\"stub\",\"loaded\":\"" + std::string(kDefaultModelId) + "\"}";
        return http::jsonResponse(body);
    }

    if (method == "POST" && path == "/v1/models/unload") {
        std::function<std::string()> h;
        { std::lock_guard<std::mutex> l(mutex_); h = hooks_.modelUnload; }
        ScopedModelLock lock(mutex_, lockActiveModel_);
        std::string body = h ? h() : "{\"status\":\"stub\",\"wiped\":true}";
        return http::jsonResponse(body);
    }

    if (method == "POST" && path == "/v1/models/upload") {
        std::function<std::string(const std::string&, uint64_t, uint64_t)> begin;
        std::function<std::string(const std::string&)> append;
        std::function<std::string()> finish;
        {
            std::lock_guard<std::mutex> l(mutex_);
            begin = hooks_.uploadBegin;
            append = hooks_.uploadAppend;
            finish = hooks_.uploadFinish;
        }
        ScopedModelLock lock(mutex_, lockActiveModel_);
        std::ostringstream os;
        if (req.body.empty()) {
            std::string name = http::queryString(req.query, "name");
            uint64_t offset = http::queryUInt(req.query, "offset", 0);
            uint64_t expected = http::queryUInt(req.query, "size", 0);
            os << (begin ? begin(name, offset, expected) : "{\"error\":\"upload backend unavailable\"}");
        } else {
            if (append) os << "{\"append\":" << append(req.body);
            else os << "{\"append\":{\"error\":\"upload backend unavailable\"}";
            if (http::queryUInt(req.query, "finish", 0) != 0) {
                os << ",\"finish\":" << (finish ? finish() : "{\"error\":\"upload backend unavailable\"}");
            }
            os << "}";
        }
        return http::jsonResponse(os.str());
    }

    if (method == "POST" && path == "/v1/chat/completions") {
        {
            std::lock_guard<std::mutex> l(mutex_);
            if (lockActiveModel_)
                return http::errorResponse(503, errorJson("model is loading or unloading; retry", "server_error"));
        }
        std::function<ChatOutcome(const std::string&)> h;
        { std::lock_guard<std::mutex> l(mutex_); h = hooks_.chat; }
        if (!h) return http::errorResponse(501, errorJson("generation backend unavailable", "server_error"));
        ChatOutcome outcome = h(req.body);
        if (outcome.status != 200) {
            std::string body = outcome.error.empty() ? errorJson("generation failed", "server_error") : outcome.error;
            return http::errorResponse(outcome.status, body);
        }
        if (outcome.stream) {
            http::HttpResponse r;
            r.status = 200;
            r.headers["Content-Type"] = http::sseContentType();
            r.headers["Cache-Control"] = "no-cache";
            r.headers["X-Accel-Buffering"] = "no";
            for (const std::string& chunk : outcome.sseChunks) r.body += http::sseEvent(chunk);
            r.body += http::sseDone();
            return r;
        }
        return http::jsonResponse(outcome.json);
    }

    // Step-0 logits probe. Non-fast (serialized by requestMutex_) and rejected
    // while a model mutation holds lockActiveModel_, exactly like chat.
    if (method == "POST" && path == "/v1/tests/logits") {
        {
            std::lock_guard<std::mutex> l(mutex_);
            if (lockActiveModel_)
                return http::errorResponse(503, errorJson("model is loading or unloading; retry", "server_error"));
        }
        std::function<std::string(const std::string&, std::string*)> h;
        { std::lock_guard<std::mutex> l(mutex_); h = hooks_.step0Logits; }
        if (!h) return http::errorResponse(404, errorJson("step-0 diagnostics not available", "not_found_error"));
        std::string err;
        std::string body = h(req.body, &err);
        if (body.empty())
            return http::errorResponse(500, errorJson(err.empty() ? "step-0 diagnostics failed" : err, "server_error"));
        return http::jsonResponse(body);
    }

    return http::errorResponse(404, errorJson("not_found", "not_found_error"));
}

bool Server::isModelLocked() const {
    std::lock_guard<std::mutex> l(mutex_);
    return lockActiveModel_;
}

uint64_t Server::requestCount() const {
    std::lock_guard<std::mutex> l(mutex_);
    return requestCount_;
}

bool Server::isFastRequest(const http::HttpRequest& r) {
    if (r.method == "OPTIONS") return true;
    if (r.method != "GET") return false;
    if (r.path == "/health") return true;
    // Reviewer M3: every /v1/tests/* debug endpoint (not just kernels) must go
    // through requestMutex_ so step-0 probes cannot interleave with a model
    // mutation or a generation on the single inference arena.
    if (r.path.rfind("/v1/tests/", 0) == 0) return false;
    if (r.path.rfind("/v1/", 0) == 0) return true;
    return false;
}

std::string Server::errorJson(const std::string& message, const std::string& type) {
    return "{\"error\":{\"message\":\"" + json::escape(message) +
           "\",\"type\":\"" + json::escape(type) + "\",\"code\":null}}";
}

} // namespace xbox::llm::server
