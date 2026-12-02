#!/usr/bin/env python3
"""OpenAI-compatible Apple Silicon MLX inference server.

Implements the shared xbox-llm-engine HTTP + telemetry contract:
  - GET  /health
  - GET  /v1/models
  - GET  /v1/models/info
  - POST /v1/models/load
  - POST /v1/models/unload
  - POST /v1/chat/completions  (stream=false and SSE stream=true)

Primary runtime supports LiquidAI/LFM3-1.7B-MLX-4bit via mlx-vlm>=0.7.11
with automatic fallback to mlx-lm for pure-text checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Iterator


DEFAULT_MODEL = "LiquidAI/LFM3-1.7B-MLX-4bit"
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class PrefixCacheStats:
    lookups: int = 0
    hits: int = 0
    misses: int = 0
    tokens_saved: int = 0

    def hit_rate(self) -> float:
        return (self.hits / self.lookups) if self.lookups > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "lookups": self.lookups,
            "hits": self.hits,
            "misses": self.misses,
            "tokens_saved": self.tokens_saved,
            "hit_rate": round(self.hit_rate(), 6),
        }


class PrefixCacheManager:
    """Single-slot strict prefix state & token reuse tracker matching Xbox P1-G4."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens: list[int] = []
        self._kv_cache: Any = None
        self.stats = PrefixCacheStats()

    def clear(self) -> None:
        with self._lock:
            self._tokens = []
            self._kv_cache = None

    def match(self, prompt_tokens: list[int]) -> tuple[int, Any]:
        with self._lock:
            self.stats.lookups += 1
            if not self._tokens or len(prompt_tokens) < len(self._tokens):
                self.stats.misses += 1
                return 0, None
            prefix_len = len(self._tokens)
            if prompt_tokens[:prefix_len] == self._tokens:
                self.stats.hits += 1
                self.stats.tokens_saved += prefix_len
                return prefix_len, self._kv_cache
            self.stats.misses += 1
            return 0, None

    def store(self, prompt_tokens: list[int], kv_cache: Any = None) -> None:
        with self._lock:
            self._tokens = list(prompt_tokens)
            self._kv_cache = kv_cache


def normalize_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Separate OpenAI multimodal image_url items from text prompt messages."""
    clean_msgs: list[dict[str, Any]] = []
    images: list[str] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type", "")
                if ptype == "text":
                    text_parts.append(str(part.get("text", "")))
                elif ptype == "image_url":
                    img = part.get("image_url")
                    if isinstance(img, dict) and img.get("url"):
                        images.append(str(img["url"]))
                    elif isinstance(img, str):
                        images.append(img)
            clean_msgs.append({"role": role, "content": "\n".join(text_parts)})
        else:
            clean_msgs.append({"role": role, "content": str(content or "")})
    return clean_msgs, images


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks or unclosed leading <think> traces cleanly."""
    cleaned = THINK_BLOCK_RE.sub("", text or "")
    if cleaned.lstrip().startswith("<think>") and "</think>" not in cleaned:
        return ""
    return cleaned.strip()


def extract_tool_calls(text: str, tools: list[dict[str, Any]] | None) -> tuple[str, list[dict[str, Any]]]:
    """Extract OpenAI tool_calls from <tool_call>{...}</tool_call> or JSON matching declared tools."""
    if not tools:
        return text, []
    allowed_names = {
        str(t.get("function", {}).get("name", ""))
        for t in tools
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    }
    calls: list[dict[str, Any]] = []

    def _try_make_call(obj: Any) -> bool:
        if not isinstance(obj, dict):
            return False
        name = obj.get("name") or obj.get("tool") or obj.get("skill")
        args = obj.get("arguments") if "arguments" in obj else obj.get("params")
        if not name and len(allowed_names) == 1:
            only_name = next(iter(allowed_names))
            fn_def = next((t["function"] for t in tools if t.get("function", {}).get("name") == only_name), {})
            req_keys = set(fn_def.get("parameters", {}).get("required", []))
            if req_keys and req_keys.issubset(obj.keys()):
                name = only_name
                args = obj
        if not name or (allowed_names and name not in allowed_names):
            return False
        if args is None:
            args = {}
        arg_str = args if isinstance(args, str) else json.dumps(args, separators=(",", ":"))
        calls.append({
            "id": "call_" + uuid.uuid4().hex[:12],
            "type": "function",
            "function": {"name": str(name), "arguments": arg_str},
        })
        return True

    m = TOOL_CALL_TAG_RE.search(text or "")
    if m:
        try:
            if _try_make_call(json.loads(m.group(1))):
                rem = (text[:m.start()] + text[m.end():]).strip()
                return rem, calls
        except Exception:
            pass

    stripped = (text or "").strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            if _try_make_call(json.loads(stripped)):
                return stripped, calls
        except Exception:
            pass
    return text, []


def format_chat_prompt(messages: list[dict[str, Any]], tokenizer: Any = None, enable_thinking: bool = True) -> tuple[str, str]:
    """Return (boundary_prompt, full_prompt) matching Xbox CapturePromptState boundary."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if not enable_thinking:
            kwargs["enable_thinking"] = False
        try:
            rendered = str(tokenizer.apply_chat_template(messages, **kwargs))
            return rendered, rendered
        except TypeError:
            kwargs.pop("enable_thinking", None)
            rendered = str(tokenizer.apply_chat_template(messages, **kwargs))
            return rendered, rendered

    parts: list[str] = []
    for i, m in enumerate(messages):
        content = str(m.get("content", ""))
        # Append /no_think only on the latest user turn so earlier turns keep byte-exact prefix.
        is_last_user = (i == len(messages) - 1) and (m.get("role") == "user")
        if not enable_thinking and is_last_user and "/no_think" not in content:
            content = content + ("\n/no_think" if content else "/no_think")
        parts.append(f"<|im_start|>{m.get('role', 'user')}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    boundary = "".join(parts)
    full = boundary if enable_thinking else (boundary + "<think>\n</think>\n")
    return boundary, full


@dataclass
class GenerateOutput:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    kv_cache: Any = None


class MlxBackendAdapter:
    """Abstract runtime adapter wrapping mlx-vlm (primary for LFM3) and mlx-lm fallback."""

    runtime_kind: str = "mlx"

    def load(self, model_id: str, draft_model_id: str = "") -> dict[str, Any]:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError

    def tokenize(self, prompt: str) -> list[int]:
        raise NotImplementedError

    def generate(
        self,
        prompt: str,
        prompt_tokens: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        spec_mode: str,
        enable_thinking: bool,
        images: list[str],
        cached_kv: Any = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> GenerateOutput:
        raise NotImplementedError

    def memory_bytes(self) -> int:
        return 0


class RealMlxAdapter(MlxBackendAdapter):
    """Real Apple Silicon runtime backed by mlx-vlm>=0.7.11 and mlx-lm."""

    def __init__(self, prefer_runtime: str = "auto") -> None:
        self.prefer_runtime = prefer_runtime
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.draft_model = None
        self.draft_tokenizer = None
        self.mode = ""  # "mlx-vlm" | "mlx-lm"
        self.model_id = ""
        self._mlx_mod = None
        self._runtime_mod = None

    def _should_use_vlm(self, model_id: str) -> bool:
        if self.prefer_runtime == "vlm":
            return True
        if self.prefer_runtime == "lm":
            return False
        low = model_id.lower()
        return any(k in low for k in ("lfm3", "vlm", "vl-", "-vl", "vision"))

    def load(self, model_id: str, draft_model_id: str = "") -> dict[str, Any]:
        self.unload()
        self._mlx_mod = importlib.import_module("mlx.core")
        use_vlm = self._should_use_vlm(model_id)
        if use_vlm:
            try:
                vlm = importlib.import_module("mlx_vlm")
                self.model, self.processor = vlm.load(model_id)
                self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
                self._runtime_mod = vlm
                self.mode = "mlx-vlm"
                self.model_id = model_id
            except ImportError:
                use_vlm = False
        if not use_vlm:
            lm = importlib.import_module("mlx_lm")
            self.model, self.tokenizer = lm.load(model_id)
            self._runtime_mod = lm
            self.mode = "mlx-lm"
            self.model_id = model_id
            if draft_model_id:
                self.draft_model, self.draft_tokenizer = lm.load(draft_model_id)

        vocab = int(getattr(self.tokenizer, "vocab_size", 0) or 0)
        return {"runtime": self.mode, "vocab": vocab, "multimodal": self.mode == "mlx-vlm"}

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.draft_model = None
        self.draft_tokenizer = None
        self._runtime_mod = None
        self.mode = ""
        self.model_id = ""
        if self._mlx_mod is not None and hasattr(self._mlx_mod, "clear_cache"):
            try:
                self._mlx_mod.clear_cache()
            except Exception:
                pass

    def tokenize(self, prompt: str) -> list[int]:
        if self.tokenizer is not None and hasattr(self.tokenizer, "encode"):
            return [int(x) for x in self.tokenizer.encode(prompt)]
        return [int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "little") % 65536
                for tok in prompt.split()]

    def memory_bytes(self) -> int:
        if self._mlx_mod is None:
            return 0
        for attr in ("get_active_memory", "metal"):
            if attr == "get_active_memory" and hasattr(self._mlx_mod, "get_active_memory"):
                return int(self._mlx_mod.get_active_memory())
            if attr == "metal" and hasattr(self._mlx_mod, "metal"):
                metal = self._mlx_mod.metal
                if hasattr(metal, "get_active_memory"):
                    return int(metal.get_active_memory())
        return 0

    def generate(
        self,
        prompt: str,
        prompt_tokens: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        spec_mode: str,
        enable_thinking: bool,
        images: list[str],
        cached_kv: Any = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> GenerateOutput:
        if self._mlx_mod is not None and hasattr(self._mlx_mod, "random") and hasattr(self._mlx_mod.random, "seed"):
            self._mlx_mod.random.seed(int(seed))

        t0 = time.perf_counter()
        chunks: list[str] = []
        tok_ids: list[int] = []
        gen_tps = 0.0
        prompt_tps = 0.0
        out_kv = cached_kv

        if self.mode == "mlx-vlm":
            kwargs: dict[str, Any] = {
                "max_tokens": max_tokens,
                "temp": temperature,
                "top_p": top_p,
                "verbose": False,
            }
            if images:
                kwargs["image"] = images
            if hasattr(self._runtime_mod, "stream_generate"):
                for resp in self._runtime_mod.stream_generate(self.model, self.processor, prompt, **kwargs):
                    seg = str(getattr(resp, "text", "") or "")
                    if seg:
                        chunks.append(seg)
                        if on_delta:
                            on_delta(seg)
                    tid = getattr(resp, "token", None)
                    if tid is not None:
                        tok_ids.append(int(tid))
                    gen_tps = float(getattr(resp, "generation_tps", gen_tps) or gen_tps)
                    prompt_tps = float(getattr(resp, "prompt_tps", prompt_tps) or prompt_tps)
            else:
                res = self._runtime_mod.generate(self.model, self.processor, prompt, **kwargs)
                text = str(getattr(res, "text", res) or "")
                chunks.append(text)
                if on_delta and text:
                    on_delta(text)
        else:
            kwargs = {
                "max_tokens": max_tokens,
                "temp": temperature,
                "top_p": top_p,
            }
            if spec_mode in ("draft_model", "cached_self") and self.draft_model is not None:
                kwargs["draft_model"] = self.draft_model
            if cached_kv is None and hasattr(self._runtime_mod, "make_prompt_cache"):
                try:
                    out_kv = self._runtime_mod.make_prompt_cache(self.model)
                except Exception:
                    out_kv = None
            if out_kv is not None:
                kwargs["prompt_cache"] = out_kv

            if hasattr(self._runtime_mod, "stream_generate"):
                for resp in self._runtime_mod.stream_generate(self.model, self.tokenizer, prompt=prompt, **kwargs):
                    seg = str(getattr(resp, "text", "") or "")
                    if seg:
                        chunks.append(seg)
                        if on_delta:
                            on_delta(seg)
                    tid = getattr(resp, "token", None)
                    if tid is not None:
                        tok_ids.append(int(tid))
                    gen_tps = float(getattr(resp, "generation_tps", gen_tps) or gen_tps)
                    prompt_tps = float(getattr(resp, "prompt_tps", prompt_tps) or prompt_tps)
            else:
                text = str(self._runtime_mod.generate(self.model, self.tokenizer, prompt=prompt, **kwargs) or "")
                chunks.append(text)
                if on_delta and text:
                    on_delta(text)

        full_text = "".join(chunks)
        if not enable_thinking:
            full_text = strip_thinking(full_text)
        if not tok_ids and full_text:
            tok_ids = self.tokenize(full_text)
        elapsed = max(1e-6, time.perf_counter() - t0)
        if gen_tps <= 0.0 and tok_ids:
            gen_tps = len(tok_ids) / elapsed
        return GenerateOutput(
            text=full_text,
            token_ids=tok_ids,
            prompt_tokens=len(prompt_tokens),
            completion_tokens=len(tok_ids),
            prefill_tok_s=prompt_tps,
            decode_tok_s=gen_tps,
            kv_cache=out_kv,
        )


class MlxServerState:
    """Thread-safe engine state separating non-blocking /health snapshots from inference."""

    def __init__(self, adapter: MlxBackendAdapter, default_spec_mode: str = "off") -> None:
        self.adapter = adapter
        self.gen_lock = threading.Lock()
        self.meta_lock = threading.Lock()
        self.prefix_cache = PrefixCacheManager()
        self.model_id = ""
        self.draft_model_id = ""
        self.state = "no_model"
        self.last_error = ""
        self.spec_mode = default_spec_mode
        self.decode_tok_s = 0.0
        self.prefill_tok_s = 0.0
        self.model_info: dict[str, Any] = {}

    def load(self, model_id: str, draft_model_id: str = "") -> dict[str, Any]:
        with self.gen_lock:
            with self.meta_lock:
                self.state = "loading"
                self.last_error = ""
            try:
                self.prefix_cache.clear()
                info = self.adapter.load(model_id, draft_model_id=draft_model_id)
                with self.meta_lock:
                    self.model_id = model_id
                    self.draft_model_id = draft_model_id
                    self.model_info = dict(info)
                    self.state = "ready"
                return {"status": "loaded", "loaded": model_id, "info": info}
            except Exception as exc:
                with self.meta_lock:
                    self.state = "no_model"
                    self.model_id = ""
                    self.last_error = str(exc)
                raise

    def unload(self) -> dict[str, Any]:
        with self.gen_lock:
            self.prefix_cache.clear()
            self.adapter.unload()
            with self.meta_lock:
                self.model_id = ""
                self.draft_model_id = ""
                self.model_info = {}
                self.state = "no_model"
                self.decode_tok_s = 0.0
                self.prefill_tok_s = 0.0
            return {"status": "unloaded"}

    def health(self) -> dict[str, Any]:
        with self.meta_lock:
            st = self.state
            status = "no_model" if st == "no_model" else ("busy" if st in ("generating", "loading") else "ok")
            return {
                "status": status,
                "state": st,
                "model": self.model_id,
                "backend": "mlx",
                "runtime": self.model_info.get("runtime", "mlx"),
                "decode_tok_s": round(self.decode_tok_s, 6),
                "prefill_tok_s": round(self.prefill_tok_s, 6),
                "prefix_cache": self.prefix_cache.stats.to_dict(),
                "spec_mode": self.spec_mode,
                "mem_bytes": self.adapter.memory_bytes(),
                "last_error": self.last_error,
            }


def make_handler(server_state: MlxServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            obj = json.loads(raw.decode("utf-8") or "{}")
            return obj if isinstance(obj, dict) else {}

        def do_OPTIONS(self) -> None:
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/health":
                self._send_json(200, server_state.health())
                return
            if path == "/v1/models":
                h = server_state.health()
                mid = h["model"] or DEFAULT_MODEL
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": mid,
                        "object": "model",
                        "owned_by": "xbox-llm-engine-mlx",
                        "status": "loaded" if h["model"] else "unloaded",
                    }],
                })
                return
            if path == "/v1/models/info":
                with server_state.meta_lock:
                    info = {"model": server_state.model_id, "backend": "mlx", **server_state.model_info}
                self._send_json(200, info)
                return
            self._send_json(404, {"error": f"unknown endpoint {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            if path == "/v1/models/load":
                mid = str(body.get("model") or DEFAULT_MODEL)
                draft = str(body.get("draft_model") or "")
                try:
                    self._send_json(200, server_state.load(mid, draft_model_id=draft))
                except Exception as exc:
                    self._send_json(500, {"status": "error", "error": str(exc)})
                return

            if path == "/v1/models/unload":
                self._send_json(200, server_state.unload())
                return

            if path != "/v1/chat/completions":
                self._send_json(404, {"error": f"unknown endpoint {path}"})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": "messages list required"})
                return

            with server_state.meta_lock:
                loaded_model = server_state.model_id
            if not loaded_model:
                self._send_json(409, {"error": "no model loaded"})
                return

            clean_msgs, images = normalize_messages(messages)
            raw_joined = "\n".join(str(m.get("content", "")) for m in clean_msgs)
            enable_thinking = bool(body.get("enable_thinking", True))
            if "/no_think" in raw_joined:
                enable_thinking = False
            max_tokens = int(body.get("max_tokens", 256))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 1.0))
            seed = int(body.get("seed", 0))
            stream = bool(body.get("stream", False))
            tools = body.get("tools") if isinstance(body.get("tools"), list) else None
            spec_mode = str(body.get("spec_mode") or server_state.spec_mode or "off")
            chat_id = "chatcmpl-" + uuid.uuid4().hex[:16]
            created = int(time.time())

            with server_state.gen_lock:
                with server_state.meta_lock:
                    server_state.state = "generating"
                    server_state.spec_mode = spec_mode
                try:
                    boundary_prompt, prompt = format_chat_prompt(
                        clean_msgs,
                        tokenizer=getattr(server_state.adapter, "tokenizer", None),
                        enable_thinking=enable_thinking,
                    )
                    boundary_tokens = server_state.adapter.tokenize(boundary_prompt)
                    prompt_tokens = server_state.adapter.tokenize(prompt)
                    _, cached_kv = server_state.prefix_cache.match(boundary_tokens)

                    if stream:
                        self.send_response(200)
                        self._send_cors()
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True

                        def send_sse(obj: dict[str, Any]) -> None:
                            line = ("data: " + json.dumps(obj, separators=(",", ":")) + "\n\n").encode("utf-8")
                            self.wfile.write(line)
                            self.wfile.flush()

                        send_sse({
                            "id": chat_id, "object": "chat.completion.chunk", "created": created,
                            "model": loaded_model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        })

                        def on_delta(seg: str) -> None:
                            if not enable_thinking and ("<think>" in seg or "</think>" in seg):
                                return
                            send_sse({
                                "id": chat_id, "object": "chat.completion.chunk", "created": created,
                                "model": loaded_model,
                                "choices": [{"index": 0, "delta": {"content": seg}, "finish_reason": None}],
                            })

                        out = server_state.adapter.generate(
                            prompt=prompt, prompt_tokens=prompt_tokens, max_tokens=max_tokens,
                            temperature=temperature, top_p=top_p, seed=seed,
                            spec_mode=spec_mode, enable_thinking=enable_thinking,
                            images=images, cached_kv=cached_kv, on_delta=on_delta,
                        )
                        server_state.prefix_cache.store(boundary_tokens, out.kv_cache)
                        final_text, tool_calls = extract_tool_calls(out.text, tools)
                        finish_reason = "tool_calls" if tool_calls else "stop"
                        delta_end: dict[str, Any] = {}
                        if tool_calls:
                            delta_end["tool_calls"] = tool_calls
                        send_sse({
                            "id": chat_id, "object": "chat.completion.chunk", "created": created,
                            "model": loaded_model,
                            "choices": [{"index": 0, "delta": delta_end, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": out.prompt_tokens,
                                "completion_tokens": out.completion_tokens,
                                "total_tokens": out.prompt_tokens + out.completion_tokens,
                            },
                            "token_ids": out.token_ids,
                        })
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    else:
                        out = server_state.adapter.generate(
                            prompt=prompt, prompt_tokens=prompt_tokens, max_tokens=max_tokens,
                            temperature=temperature, top_p=top_p, seed=seed,
                            spec_mode=spec_mode, enable_thinking=enable_thinking,
                            images=images, cached_kv=cached_kv, on_delta=None,
                        )
                        server_state.prefix_cache.store(boundary_tokens, out.kv_cache)
                        final_text, tool_calls = extract_tool_calls(out.text, tools)
                        finish_reason = "tool_calls" if tool_calls else "stop"
                        msg: dict[str, Any] = {"role": "assistant", "content": final_text}
                        if tool_calls:
                            msg["tool_calls"] = tool_calls
                        self._send_json(200, {
                            "id": chat_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": loaded_model,
                            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": out.prompt_tokens,
                                "completion_tokens": out.completion_tokens,
                                "total_tokens": out.prompt_tokens + out.completion_tokens,
                            },
                            "token_ids": out.token_ids,
                        })

                    with server_state.meta_lock:
                        server_state.decode_tok_s = out.decode_tok_s
                        server_state.prefill_tok_s = out.prefill_tok_s
                        server_state.state = "ready"
                except Exception as exc:
                    with server_state.meta_lock:
                        server_state.state = "ready"
                        server_state.last_error = str(exc)
                    if not stream:
                        self._send_json(500, {"error": str(exc)})

    return Handler


def build_server(
    host: str,
    port: int,
    adapter: MlxBackendAdapter,
    default_spec_mode: str = "off",
) -> tuple[ThreadingHTTPServer, MlxServerState]:
    state = MlxServerState(adapter, default_spec_mode=default_spec_mode)
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    srv.daemon_threads = True
    return srv, state


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apple Silicon MLX OpenAI-compatible server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--draft-model", default="")
    ap.add_argument("--backend", choices=("auto", "vlm", "lm"), default="auto")
    ap.add_argument("--spec-mode", default="off")
    ap.add_argument("--no-load", action="store_true")
    args = ap.parse_args(argv)

    adapter = RealMlxAdapter(prefer_runtime=args.backend)
    srv, state = build_server(args.host, args.port, adapter, default_spec_mode=args.spec_mode)
    if not args.no_load:
        print(f"[mlx] Loading {args.model} (backend={args.backend})...", flush=True)
        info = state.load(args.model, draft_model_id=args.draft_model)
        print(f"[mlx] Ready: {info}", flush=True)
    print(f"[mlx] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
