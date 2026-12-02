// OpenAI-compatible LAN HTTP server core (transport-agnostic dispatcher).
// The parent wires WinRT StreamSocketListener reads into handleRaw() and writes
// the returned wire bytes back to the socket. No sockets are created here.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "http.hpp"

namespace xbox::llm::server {

struct ChatOutcome {
    int status = 200;
    bool stream = false;
    std::string json;                   // stream:false response body
    std::vector<std::string> sseChunks; // stream:true payloads (framed by the server)
    std::string error;                  // human-readable error; converted to OpenAI error JSON
};

struct ServerHooks {
    std::function<std::string()> health;                                    // GET /health
    std::function<std::string()> models;                                    // GET /v1/models
    std::function<std::string()> modelsInfo;                                // GET /v1/models/info (legacy alias)
    std::function<std::string()> uploadStatus;                              // GET /v1/models/upload/status
    std::function<std::string(const std::string& name)> modelLoad;          // POST /v1/models/load
    std::function<std::string()> modelUnload;                               // POST /v1/models/unload
    std::function<std::string(const std::string& name, uint64_t offset, uint64_t expected)> uploadBegin;
    std::function<std::string(const std::string& body)> uploadAppend;
    std::function<std::string()> uploadFinish;
    std::function<ChatOutcome(const std::string& body)> chat;               // POST /v1/chat/completions
    std::function<std::string(const std::string& body, std::string* err)> step0Logits; // POST /v1/tests/logits
    std::function<std::string()> kernelTests;                               // GET /v1/tests/kernels
};

class Server {
public:
    void setHooks(ServerHooks hooks);

    // Fully-buffered request -> full HTTP response bytes (status line + headers + body).
    // Serialized by requestMutex_; sets lockActiveModel_ while a model mutation runs.
    std::string handleRaw(const std::string& raw);

    // Parsed request -> response object (useful for tests and custom transports).
    http::HttpResponse handle(const http::HttpRequest& req);

    // True while model load/unload/upload is in progress.
    bool isModelLocked() const;

    // Counts of processed requests, for diagnostics.
    uint64_t requestCount() const;

    // Build an OpenAI-style error payload.
    static std::string errorJson(const std::string& message, const std::string& type = "invalid_request_error");

private:
    ServerHooks hooks_;
    mutable std::mutex mutex_;          // guards hooks_, lockActiveModel_, counters
    std::mutex requestMutex_;           // serializes whole requests end-to-end
    bool lockActiveModel_ = false;
    uint64_t requestCount_ = 0;

    http::HttpResponse dispatch(const http::HttpRequest& req);
    static bool isFastRequest(const http::HttpRequest& req);
};

} // namespace xbox::llm::server
