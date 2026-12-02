// HTTP/1.1 request parsing and response serialization for the LAN server.
// Pure C++ (no sockets, no Windows headers) so it is directly unit-testable.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace xbox::llm::http {

enum class ParseStatus { Incomplete, Complete, Error };

struct HttpRequest {
    std::string method;
    std::string target;   // raw request target, including query string
    std::string path;     // target with query string removed
    std::string query;    // query string without leading '?'
    std::string version;
    std::map<std::string, std::string> headers; // lower-case keys
    std::string body;
};

struct HttpResponse {
    int status = 200;
    std::string reason;               // empty -> derived from status
    std::map<std::string, std::string> headers;
    std::string body;
};

// Parse a (possibly partial) raw request. On Incomplete the caller should read
// more bytes and call again with the accumulated buffer. On Error `out` is
// partially filled and the caller should answer 400.
ParseStatus parseRequest(const std::string& raw, HttpRequest& out);

// Case-insensitive header access.
std::string headerValue(const HttpRequest& req, const std::string& key);

// Query-string helpers (application/x-www-form-urlencoded semantics).
std::string urlDecode(const std::string& s);
std::map<std::string, std::string> parseQuery(const std::string& query);
uint64_t queryUInt(const std::string& query, const std::string& key, uint64_t def = 0);
std::string queryString(const std::string& query, const std::string& key);

std::string reasonPhrase(int status);

// Serialize a response to wire bytes. Mandatory full CORS is injected on every
// response (and any caller-supplied CORS header is overwritten), so browser
// clients from any origin can call the LAN endpoint directly.
std::string serialize(const HttpResponse& res);

// Convenience builders.
HttpResponse jsonResponse(const std::string& body, int status = 200);
HttpResponse errorResponse(int status, const std::string& jsonBody);
std::string serializeJson(const std::string& body, int status = 200);

// CORS preflight: always 200 OK with the full CORS header set and empty body.
HttpResponse optionsResponse();

// Server-Sent Events helpers (OpenAI stream:true).
std::string sseEvent(const std::string& data, const std::string& event = "");
std::string sseDone();        // "data: [DONE]\n\n"
std::string sseComment(const std::string& comment); // keep-alive ": ...\n\n"

// Content-Type for SSE streams.
const char* sseContentType();

} // namespace xbox::llm::http
