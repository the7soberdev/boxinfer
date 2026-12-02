// Public integration surface for the parent app / server.
// Exact API required by the parent (do not add public overloads).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xbox {
namespace llm {
namespace engine {

class EngineBridge {
public:
    static EngineBridge& Instance();

    // Load a GGUF: the GPU L0 heap holds token_embd + 32 layer tensors, while
    // the distinct Q6_K output.weight stays in CPU_RAM (no GPU duplicate).
    // lm_head computes Q6_K(output.weight) x Q8_K(hidden) as llama.cpp does.
    bool LoadModel(const std::string& path, std::string* err);
    // Fully release arenas, KV cache, DeltaNet state, lm_head and mapped file.
    void UnloadModel();
    // Chat-tokenize, decode one token at a time, sample, decode to UTF-8.
    bool Generate(const std::string& prompt, int maxTokens,
                  std::string* out, std::string* err);
    // Extended generation entry point honoring specMode ("off" | "cached_self")
    // and returning the exact generated token IDs (for Phase 2B parity checks).
    bool GenerateWithOptions(const std::string& prompt, int maxTokens,
                             const std::string& specMode, uint64_t seed,
                             std::string* out, std::vector<int32_t>* outTokens,
                             std::string* err);

    // Real token counters from the most recent Generate() call. Lock-free so
    // the chat bridge can fill usage.completion_tokens without ever counting
    // characters in the output text (a degenerate reply such as "********"
    // must still report the tokens the engine actually emitted).
    int LastPromptTokens() const noexcept;
    int LastGeneratedTokens() const noexcept;

    // POST /v1/tests/logits support. Runs the prompt through a scratch
    // Qwen35Forward so the live recurrent / KV state is never touched.
    // Returns the exact {"step0":{...}} body, or empty on error (`err` set).
    std::string Step0Logits(const std::string& body, std::string* err);

    std::string HealthJson();
    std::string ModelsJson();
    // Allocation-free snapshot used by the crash filter.
    void CrashContext(char* out, size_t cap) const noexcept;

private:
    EngineBridge();
    ~EngineBridge();
    EngineBridge(const EngineBridge&) = delete;
    EngineBridge& operator=(const EngineBridge&) = delete;

    struct Impl;
    Impl* impl_;  // owning raw pointer keeps the header dependency-free
};

} // namespace engine
} // namespace llm
} // namespace xbox
