#include "http.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>

namespace xbox::llm::http {
namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t')) --e;
    return s.substr(b, e - b);
}

bool isHex(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

int hexVal(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return c - 'A' + 10;
}

} // namespace

ParseStatus parseRequest(const std::string& raw, HttpRequest& out) {
    const std::string sep = "\r\n\r\n";
    size_t hend = raw.find(sep);
    if (hend == std::string::npos) return ParseStatus::Incomplete;
    std::string head = raw.substr(0, hend);

    std::istringstream lines(head);
    std::string requestLine;
    if (!std::getline(lines, requestLine)) return ParseStatus::Error;
    if (!requestLine.empty() && requestLine.back() == '\r') requestLine.pop_back();

    std::istringstream parts(requestLine);
    if (!(parts >> out.method >> out.target >> out.version)) return ParseStatus::Error;
    if (out.method.empty() || out.target.empty()) return ParseStatus::Error;

    size_t qpos = out.target.find('?');
    if (qpos == std::string::npos) { out.path = out.target; out.query.clear(); }
    else { out.path = out.target.substr(0, qpos); out.query = out.target.substr(qpos + 1); }

    out.headers.clear();
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = lower(trim(line.substr(0, colon)));
        std::string value = trim(line.substr(colon + 1));
        out.headers[key] = value;
    }

    size_t need = 0;
    auto cl = out.headers.find("content-length");
    if (cl != out.headers.end()) {
        try { need = static_cast<size_t>(std::stoull(cl->second)); }
        catch (...) { return ParseStatus::Error; }
    }
    size_t bodyStart = hend + sep.size();
    size_t available = raw.size() >= bodyStart ? raw.size() - bodyStart : 0;
    if (available < need) return ParseStatus::Incomplete;
    out.body = raw.substr(bodyStart, need);
    return ParseStatus::Complete;
}

std::string headerValue(const HttpRequest& req, const std::string& key) {
    auto it = req.headers.find(lower(key));
    return it == req.headers.end() ? std::string() : it->second;
}

std::string urlDecode(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == '+') o += ' ';
        else if (c == '%' && i + 2 < s.size() && isHex(s[i + 1]) && isHex(s[i + 2])) {
            int v = (hexVal(s[i + 1]) << 4) | hexVal(s[i + 2]);
            o += static_cast<char>(v);
            i += 2;
        } else o += c;
    }
    return o;
}

std::map<std::string, std::string> parseQuery(const std::string& query) {
    std::map<std::string, std::string> out;
    size_t pos = 0;
    while (pos <= query.size()) {
        size_t amp = query.find('&', pos);
        std::string part = query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
        if (!part.empty()) {
            size_t eq = part.find('=');
            std::string k = eq == std::string::npos ? part : part.substr(0, eq);
            std::string v = eq == std::string::npos ? std::string() : part.substr(eq + 1);
            out[urlDecode(k)] = urlDecode(v);
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return out;
}

uint64_t queryUInt(const std::string& query, const std::string& key, uint64_t def) {
    auto q = parseQuery(query);
    auto it = q.find(key);
    if (it == q.end()) return def;
    try { return std::stoull(it->second); } catch (...) { return def; }
}

std::string queryString(const std::string& query, const std::string& key) {
    auto q = parseQuery(query);
    auto it = q.find(key);
    return it == q.end() ? std::string() : it->second;
}

std::string reasonPhrase(int status) {
    switch (status) {
    case 200: return "OK";
    case 201: return "Created";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 406: return "Not Acceptable";
    case 429: return "Too Many Requests";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default:  return "Status";
    }
}

std::string serialize(const HttpResponse& res) {
    static const char* kCors =
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: *\r\n";

    std::ostringstream os;
    os << "HTTP/1.1 " << res.status << " "
       << (res.reason.empty() ? reasonPhrase(res.status) : res.reason) << "\r\n"
       << kCors;

    bool hasContentType = false;
    bool hasConnection = false;
    for (const auto& kv : res.headers) {
        std::string key = lower(kv.first);
        // Never let caller override the mandatory CORS policy.
        if (key.rfind("access-control-", 0) == 0) continue;
        if (key == "content-type") hasContentType = true;
        if (key == "connection") hasConnection = true;
        os << kv.first << ": " << kv.second << "\r\n";
    }
    if (!hasContentType) os << "Content-Type: application/json; charset=utf-8\r\n";
    if (!hasConnection) os << "Connection: close\r\n";
    os << "Content-Length: " << res.body.size() << "\r\n\r\n" << res.body;
    return os.str();
}

HttpResponse jsonResponse(const std::string& body, int status) {
    HttpResponse r;
    r.status = status;
    r.body = body;
    r.headers["Content-Type"] = "application/json; charset=utf-8";
    return r;
}

HttpResponse errorResponse(int status, const std::string& jsonBody) {
    return jsonResponse(jsonBody, status);
}

std::string serializeJson(const std::string& body, int status) {
    return serialize(jsonResponse(body, status));
}

HttpResponse optionsResponse() {
    HttpResponse r;
    r.status = 200;
    r.reason = "OK";
    r.body.clear();
    r.headers["Content-Type"] = "text/plain; charset=utf-8";
    r.headers["Access-Control-Max-Age"] = "86400";
    return r;
}

std::string sseEvent(const std::string& data, const std::string& event) {
    std::string s;
    if (!event.empty()) s += "event: " + event + "\n";
    // OpenAI clients expect one `data:` line per line of payload.
    std::istringstream lines(data);
    std::string line;
    while (std::getline(lines, line)) s += "data: " + line + "\n";
    s += "\n";
    return s;
}

std::string sseDone() { return "data: [DONE]\n\n"; }

std::string sseComment(const std::string& comment) { return ": " + comment + "\n\n"; }

const char* sseContentType() { return "text/event-stream; charset=utf-8"; }

} // namespace xbox::llm::http
