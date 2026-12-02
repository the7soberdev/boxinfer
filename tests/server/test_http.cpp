// HTTP parsing/serialization + server dispatch tests. No sockets are opened.
#include "../../src/server/http.hpp"
#include "../../src/server/server.hpp"
#include "../../src/server/json.hpp"

#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "test_util.hpp"

using namespace xbox::llm;

static std::string request(const std::string& method, const std::string& target,
                           const std::string& body = "", const std::string& extra = "") {
    std::string raw = method + " " + target + " HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n";
    if (!body.empty()) raw += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    raw += extra;
    raw += "\r\n" + body;
    return raw;
}

int main() {
    // --- request parsing -------------------------------------------------
    {
        http::HttpRequest r;
        auto st = http::parseRequest(request("GET", "/health"), r);
        CHECK(st == http::ParseStatus::Complete);
        CHECK(r.method == "GET");
        CHECK(r.path == "/health");
        CHECK(r.query.empty());
        CHECK(r.version == "HTTP/1.1");
        CHECK(http::headerValue(r, "HOST") == "127.0.0.1:8080");
    }
    {
        std::string body = "{\"model\":\"m\"}";
        http::HttpRequest r;
        auto st = http::parseRequest(request("POST", "/v1/chat/completions", body), r);
        CHECK(st == http::ParseStatus::Complete);
        CHECK(r.body == body);
        CHECK(http::headerValue(r, "content-length") == std::to_string(body.size()));
    }
    {
        std::string raw = request("POST", "/v1/x", "abcdef");
        raw = raw.substr(0, raw.size() - 3); // truncate body
        http::HttpRequest r;
        CHECK(http::parseRequest(raw, r) == http::ParseStatus::Incomplete);
    }
    {
        http::HttpRequest r;
        CHECK(http::parseRequest("garbage\r\n\r\n", r) == http::ParseStatus::Error);
    }
    {
        auto q = http::parseQuery("name=my+model.gguf&offset=4194304&finish=1&pct=%2Ftmp");
        CHECK(q["name"] == "my model.gguf");
        CHECK(http::queryUInt("offset=4194304", "offset", 0) == 4194304ull);
        CHECK(http::queryUInt("offset=nope", "offset", 7) == 7ull);
        CHECK(q["pct"] == "/tmp");
        CHECK(http::urlDecode("a%20b+c") == "a b c");
    }

    // --- response serialization + CORS ----------------------------------
    {
        auto opts = http::serialize(http::optionsResponse());
        CHECK(opts.rfind("HTTP/1.1 200 OK\r\n", 0) == 0);
        CHECK(opts.find("Access-Control-Allow-Origin: *") != std::string::npos);
        CHECK(opts.find("Access-Control-Allow-Methods: GET, POST, OPTIONS") != std::string::npos);
        CHECK(opts.find("Access-Control-Allow-Headers: *") != std::string::npos);
        CHECK(opts.find("Content-Length: 0\r\n\r\n") != std::string::npos);
    }
    {
        auto res = http::serializeJson("{\"ok\":true}", 201);
        CHECK(res.find("HTTP/1.1 201 Created\r\n") != std::string::npos);
        CHECK(res.find("Access-Control-Allow-Origin: *") != std::string::npos);
        CHECK(res.find("Content-Type: application/json; charset=utf-8") != std::string::npos);
        CHECK(res.substr(res.find("\r\n\r\n") + 4) == "{\"ok\":true}");
        CHECK(res.find("Content-Length: 11") != std::string::npos);
    }
    {
        // Caller-supplied CORS must not weaken the mandatory policy.
        http::HttpResponse r;
        r.headers["Access-Control-Allow-Origin"] = "https://evil.example";
        r.body = "x";
        auto wire = http::serialize(r);
        CHECK(wire.find("evil.example") == std::string::npos);
        CHECK(wire.find("Access-Control-Allow-Origin: *") != std::string::npos);
    }
    {
        CHECK(http::sseEvent("{\"a\":1}") == "data: {\"a\":1}\n\n");
        CHECK(http::sseEvent("line1\nline2") == "data: line1\ndata: line2\n\n");
        CHECK(http::sseDone() == "data: [DONE]\n\n");
        CHECK(std::string(http::sseContentType()).find("text/event-stream") != std::string::npos);
    }

    // --- server dispatch -------------------------------------------------
    {
        server::Server s;
        server::ServerHooks h;
        bool lockSeenInHook = false;
        bool lockSeenInChat = false;
        h.health = [] { return "{\"state\":\"ready\"}"; };
        h.models = [] { return "{\"object\":\"list\",\"data\":[]}"; };
        h.modelLoad = [&](const std::string&) {
            lockSeenInHook = s.isModelLocked();
            http::HttpRequest chat;
            chat.method = "POST"; chat.path = "/v1/chat/completions"; chat.body = "{}";
            lockSeenInChat = s.handle(chat).status == 503; // direct call avoids the serial mutex
            return "{\"status\":\"loaded\"}";
        };
        h.modelUnload = [] { return "{\"status\":\"wiped\"}"; };
        h.chat = [](const std::string&) {
            server::ChatOutcome o;
            o.json = "{\"choices\":[]}";
            return o;
        };
        s.setHooks(std::move(h));

        auto wire = s.handleRaw(request("GET", "/health"));
        CHECK(wire.find("{\"state\":\"ready\"}") != std::string::npos);
        CHECK(wire.find("Access-Control-Allow-Origin: *") != std::string::npos);
        CHECK(s.requestCount() == 1);

        wire = s.handleRaw(request("OPTIONS", "/v1/chat/completions"));
        CHECK(wire.rfind("HTTP/1.1 200 OK\r\n", 0) == 0);
        CHECK(s.requestCount() == 2);

        wire = s.handleRaw(request("GET", "/v1/models"));
        CHECK(wire.find("\"object\":\"list\"") != std::string::npos);

        wire = s.handleRaw(request("POST", "/v1/models/load", "{}"));
        CHECK(wire.find("\"status\":\"loaded\"") != std::string::npos);
        CHECK(lockSeenInHook);
        CHECK(lockSeenInChat);
        CHECK(!s.isModelLocked());

        wire = s.handleRaw(request("POST", "/v1/models/unload", ""));
        CHECK(wire.find("\"status\":\"wiped\"") != std::string::npos);

        wire = s.handleRaw(request("POST", "/v1/chat/completions", "{}"));
        CHECK(wire.find("{\"choices\":[]}") != std::string::npos);

        wire = s.handleRaw(request("GET", "/nope"));
        CHECK(wire.find("404 Not Found") != std::string::npos);

        wire = s.handleRaw("bad\r\n\r\n");
        CHECK(wire.find("400 Bad Request") != std::string::npos);

        CHECK(server::Server::errorJson("quote \"") ==
              "{\"error\":{\"message\":\"quote \\\"\",\"type\":\"invalid_request_error\",\"code\":null}}");
    }
    {
        // SSE stream path frames chunks and appends [DONE].
        server::Server s;
        server::ServerHooks h;
        h.chat = [](const std::string&) {
            server::ChatOutcome o;
            o.stream = true;
            o.sseChunks = {"{\"a\":1}", "{\"b\":2}"};
            return o;
        };
        s.setHooks(std::move(h));
        auto wire = s.handleRaw(request("POST", "/v1/chat/completions",
                                        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}"));
        CHECK(wire.find("Content-Type: text/event-stream") != std::string::npos);
        CHECK(wire.find("data: {\"a\":1}\n\n") != std::string::npos);
        CHECK(wire.find("data: {\"b\":2}\n\n") != std::string::npos);
        CHECK(wire.find("data: [DONE]\n\n") != std::string::npos);
    }

    // --- concurrent requests are serialized ------------------------------
    {
        server::Server s;
        server::ServerHooks h;
        h.health = [] { return "{\"state\":\"ready\"}"; };
        s.setHooks(std::move(h));
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&] {
                for (int i = 0; i < 50; ++i) {
                    auto wire = s.handleRaw(request("GET", "/health"));
                    CHECK(wire.find("\"state\":\"ready\"") != std::string::npos);
                }
            });
        }
        for (auto& th : threads) th.join();
        CHECK(s.requestCount() == 400);
    }

    return testutil::report("test_http");
}
