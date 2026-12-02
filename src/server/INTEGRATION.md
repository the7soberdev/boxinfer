# Phase 2 server integration — ACTUAL STATE

This note describes what is **wired into `src/main.cpp` now** (follow-up integration task),
not just the original module design. No push, no deploy. Files outside the owned set
(`src/main.cpp`, `src/server/*`, `src/cache/*`, `src/sampler/*`, `src/upload/*`,
`tests/server/*`) were not edited by this task.

## 1. What changed in `src/main.cpp`

1. **Includes** added: `server/server.hpp`, `server/openai.hpp`, `server/http.hpp`,
   `server/json.hpp`, `server/chat_bridge.hpp`, `cache/prefix_cache.hpp`,
   `sampler/constrained_sampler.hpp`, `upload/aligned_upload.hpp`, plus `<atomic>`,
   `<cstdio>`, `<memory>`.
2. **EngineBridge**: `#include "engine/engine_bridge.h"` is present. The header was
   absent when wiring began, so a `#if __has_include(...)` fallback stub with the exact
   requested API was added as a compile-safety net. The real header has since landed,
   its API matches exactly, and the `#if` now selects it — the stub is dormant and
   disappears automatically. No manual removal is required.
3. **Globals**: old `UploadState` / `UPLOAD_BLOCK` replaced by
   `g_api` (Server), `g_prefix` (PrefixCache), `g_json` (ConstrainedJsonSampler),
   `g_upload_backend` + `g_uploader` (AlignedUploader, constructed in `View::Run()`).
4. **Legacy inline upload functions removed**; `UploadBegin` / `UploadAppend` /
   `UploadFinish` / `UploadStatusJson` are now thin adapters over `g_uploader` that
   reproduce the old JSON field-for-field (`status`, `written` = flushed bytes only,
   `expected`, `complete`, `error`, `name`, and `file_size` on finish).
   The verified tail behavior is unchanged: 4 MiB stage, sector-aligned writes with
   `FILE_FLAG_NO_BUFFERING`, unaligned tail zero-padded to 4096, then buffered reopen
   + truncate to the exact expected length. `UploadResult::fileSize` was added to
   expose the verified on-disk size.
5. **`/health`**: legacy `HealthJson()` renamed to `LegacyHealthJson()` (unchanged body,
   so state/RAM/storage/model fields are byte-compatible) and wrapped by a new
   `HealthJson()` that merges in `EngineBridge::HealthJson()` and a live
   `prefix_cache` hit-rate block. Legacy fields win on key collisions
   (`MergeJsonObjects`).
6. **`Dispatch()` deleted**, along with `QueryValue()` / `ParseUInt()`.
7. **Hooks configured in `View::Run()` before the listener binds**:

   | Hook | Implementation |
   |---|---|
   | `health` | merged legacy RAM/storage + `EngineBridge::HealthJson()` + cache stats |
   | `models` | `EngineBridge::Instance().ModelsJson()` |
   | `modelsInfo` | `g_model_info` (legacy `/v1/models/info` alias, now with CORS) |
   | `uploadStatus` | existing `UploadStatusJson()` via `g_uploader` |
   | `modelLoad` | `ModelLoadHook` → `EngineBridge::LoadModel(path, &err)`, clears `g_prefix` |
   | `modelUnload` | `ModelUnloadHook` → `EngineBridge::UnloadModel()`, `g_prefix.clear()` |
   | `uploadBegin/Append/Finish` | the adapters described above |
   | `chat` | `ChatHook` → `server::BuildChatOutcome(...)` with `EngineBridge::Generate` |
   | `kernelTests` | `RunKernelVerification()` (legacy `/v1/tests/kernels` alias) |

8. **ConnectionReceived handler**: the byte-by-byte header loop, `Content-Length`
   assembly, `DataWriter` UnicodeEncoding, `WriteString`, `StoreAsync().get()`,
   `FlushAsync().get()` and `args.Socket().Close()` are all preserved. Only the
   dispatch/serialization lines changed:
   ```cpp
   std::string response = g_api.handleRaw(req); // full status line + CORS + body
   ```
   The old hand-built `HTTP/1.1 200 OK` string is gone — non-200 statuses and
   `text/event-stream` now come from `http::serialize()`.

## 2. New module: `src/server/chat_bridge.hpp` (header-only)

`BuildChatOutcome(requestBody, GenerationBackend, PrefixCache&, ConstrainedJsonSampler&, seed)`
is the platform-independent integration core, so it is unit-testable with g++:

- parses with `openai::parseChatRequest` (400 on bad JSON);
- builds an HF-style prompt (`<|im_start|>role\ncontent<|im_end|>`) plus tool schema
  via `BuildChatPrompt`;
- records prefix-cache hits/misses with a deterministic light tokenizer
  (`TokenizeLite`) because `EngineBridge::Generate` exposes text, not token ids;
  `setStaticPrefix` uses the rendered static prefix so ids are a true prefix;
- calls `EngineBridge::Generate` through a `GenerationBackend` lambda
  (500 on backend failure, `max_tokens` default 256);
- for tool calls, extracts a `{...}` object from the reply, validates the
  `arguments` string with `g_json` (JSON-prefix grammar), and emits `tool_calls`
  with `finish_reason: "tool_calls"`. **Malformed arguments produce a 500 error
  instead of malformed JSON on the wire**;
- serializes via `openai::buildChatCompletionJson` (stream:false) or
  `openai::buildChatSseChunks` (stream:true; `Server` appends `data: [DONE]`).

`g_json` is also available for true decode-time masking once the engine exposes
logits: call `constrainLogits(logits)` before sampling, then `commit(id)`. This
cannot be done from main.cpp while `Generate` is text-in/text-out; that limitation
is documented below and the validation gate is active in the meantime.

## 3. Preserved verification aliases

- `GET /health` — all original fields (`state`, `app_memory_limit_bytes`,
  `app_memory_usage_bytes`, `devfiles_*`, `localstate_models_*`, `model`) still present.
- `GET /v1/models/info` — exact `g_model_info` GGUF parse payload, now via hook
  `modelsInfo` in `Server`; CORS headers were added, body unchanged.
- `GET /v1/tests/kernels` — `RunKernelVerification()` unchanged.
- `POST /v1/models/upload` — begin/append/finish/status JSON unchanged field-for-field.

## 4. Build requirements (parent action)

`Engine.vcxproj` already contains these `<ClCompile>` entries (verified; I do not edit it):
```
src\server\http.cpp; src\server\openai.cpp; src\server\server.cpp;
src\cache\prefix_cache.cpp;
src\sampler\json_grammar.cpp; src\sampler\constrained_sampler.cpp;
src\upload\aligned_upload.cpp; src\upload\win32_backend.cpp
```
plus `src\engine\engine_bridge.cpp` from the parallel subagent.

## 5. Verification performed locally

```
cd tests/server && ./run_all.sh
PASS test_http (452) / test_gbnf (90) / test_openai (38) /
test_cache (27) / test_upload (1090) / test_chat_bridge (31)
```
Plus a stubbed-WinRT syntax check of the real modified `src/main.cpp`:
```
g++ -std=c++20 -fsyntax-only -D_WIN32 -I/tmp/opencode/winrt-stubs -Isrc src/main.cpp
# exit 0
```
The stubs live in `/tmp/opencode/winrt-stubs` (outside the repo) and only emulate
the WinRT surface used by main.cpp; they are not shipped.

## 6. Assumptions / limits

- `EngineBridge` header was absent when wiring began; the `__has_include` fallback
  stub was a temporary compile guard. The real header has landed and is now selected;
  the stub is dormant and needs no action.
- `EngineBridge::Generate` is text-in/text-out, so prefix-cache token ids come from
  `TokenizeLite` (bookkeeping only — no engine KV reuse can be driven from main.cpp
  until the bridge exposes token ids / KV state); decode-time logit masking likewise
  needs an engine-side call into `g_json`.
- Tool argument validation is post-generation; schema-level validation of a tool's
  parameters is still the caller's job.
- SSE is delivered as one buffered response (server appends `[DONE]`); incremental
  token-by-token writes would require a streaming transport path in the WinRT handler.
- No network, Xbox deployment, or GitHub operation was performed.
