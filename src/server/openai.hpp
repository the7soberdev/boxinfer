// OpenAI-compatible Chat Completions request/response model.
// Parsing and serialization only; generation is supplied by the engine hooks.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xbox::llm::openai {

struct ToolCall {
    std::string id;
    std::string type = "function";
    std::string name;
    std::string arguments; // JSON object text, e.g. "{\"x\":1}"
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string name;
    std::string toolCallId;
    std::vector<ToolCall> toolCalls;
};

struct Tool {
    std::string type = "function";
    std::string name;
    std::string description;
    std::string parameters; // JSON schema object text
};

struct ChatRequest {
    std::string model;
    std::vector<ChatMessage> messages;
    bool stream = false;
    std::vector<Tool> tools;
    std::string toolChoice = "auto";       // "none" | "auto" | "required" | function name
    std::string temperature = "";           // kept verbatim; empty => default
    std::string topP = "";
    int maxTokens = -1;
    int n = 1;
    std::string user;
    std::string specMode = "off";
    uint64_t seed = 0;
};

struct CompletionUsage {
    int promptTokens = 0;
    int completionTokens = 0;
    int totalTokens() const { return promptTokens + completionTokens; }
};

struct CompletionChoice {
    int index = 0;
    std::string content;
    std::vector<ToolCall> toolCalls;
    std::string finishReason = "stop";     // "stop" | "tool_calls" | "length"
};

// Returns false and fills `error` on malformed input.
bool parseChatRequest(const std::string& jsonText, ChatRequest& out, std::string& error);

// Serialize a full (stream:false) chat completion response.
std::string buildChatCompletionJson(const std::string& id, const std::string& model,
                                    int64_t created, const std::vector<CompletionChoice>& choices,
                                    const CompletionUsage& usage,
                                    const std::vector<int32_t>& tokenIds = {});

// Build one SSE chunk. `delta` must be a JSON object string (e.g. {"content":"hi"}).
// `finishReason` empty means null finish_reason; when non-empty the chunk is final.
std::string buildSseChunk(const std::string& id, const std::string& model, int64_t created,
                          const std::string& delta, const std::string& finishReason);

// Convenience: full sequence of SSE payloads (without the `data:` framing) for a
// completion with optional tool calls. Returns chunks then the caller appends
// http::sseDone().
std::vector<std::string> buildChatSseChunks(const std::string& id, const std::string& model,
                                            int64_t created, const CompletionChoice& choice,
                                            const CompletionUsage& usage,
                                            size_t contentChunkChars = 0,
                                            const std::vector<int32_t>& tokenIds = {});

// Split text into chunks of at most `maxChars` (0 => one chunk).
std::vector<std::string> chunkString(const std::string& s, size_t maxChars);

// Serialize a compact tool-call definition list for the prompt/cache prefix.
std::string toolsSchemaJson(const std::vector<Tool>& tools);

// Generate a unique-ish completion id without RNG dependencies.
std::string makeCompletionId(uint64_t seed);

} // namespace xbox::llm::openai
