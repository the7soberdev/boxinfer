#!/usr/bin/env python3
"""Offline unit tests for backends/mlx/server.py using a realistic mock MLX adapter."""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backends" / "mlx"))

import server as mlx_srv  # noqa: E402


class FakeMlxAdapter(mlx_srv.MlxBackendAdapter):
    def __init__(self) -> None:
        self.loaded_model = ""
        self.draft_model = ""
        self.calls: list[dict[str, Any]] = []
        self.next_reply = "<think>internal chain</think>\nFinal concise answer."

    def load(self, model_id: str, draft_model_id: str = "") -> dict[str, Any]:
        self.loaded_model = model_id
        self.draft_model = draft_model_id
        runtime = "mlx-vlm" if "lfm3" in model_id.lower() else "mlx-lm"
        return {"runtime": runtime, "vocab": 65536, "multimodal": runtime == "mlx-vlm"}

    def unload(self) -> None:
        self.loaded_model = ""
        self.draft_model = ""

    def tokenize(self, prompt: str) -> list[int]:
        # Deterministic byte-pair proxy preserving strict prefix monotonicity
        return [1000 + b for b in prompt.encode("utf-8")]

    def memory_bytes(self) -> int:
        return 1_250_000_000 if self.loaded_model else 0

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
    ) -> mlx_srv.GenerateOutput:
        self.calls.append({
            "prompt": prompt,
            "seed": seed,
            "spec_mode": spec_mode,
            "enable_thinking": enable_thinking,
            "images": list(images),
            "reused_kv": cached_kv is not None,
        })
        raw = self.next_reply
        if on_delta:
            for ch in (raw[:10], raw[10:]):
                if ch:
                    on_delta(ch)
        out_text = raw if enable_thinking else mlx_srv.strip_thinking(raw)
        toks = [42, 108, 777, 999][:max(1, min(4, max_tokens))]
        return mlx_srv.GenerateOutput(
            text=out_text,
            token_ids=toks,
            prompt_tokens=len(prompt_tokens),
            completion_tokens=len(toks),
            prefill_tok_s=120.5,
            decode_tok_s=84.25,
            kv_cache={"prefix_len": len(prompt_tokens)},
        )


class MlxServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.adapter = FakeMlxAdapter()
        cls.srv, cls.state = mlx_srv.build_server("127.0.0.1", 0, cls.adapter)
        cls.port = cls.srv.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.srv.shutdown()
        cls.srv.server_close()

    def _req(self, path: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict, str]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        r = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, dict(resp.headers), resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read().decode("utf-8")

    def test_lifecycle_prefix_tools_thinking_and_streaming(self) -> None:
        # 1. Initial no_model + CORS OPTIONS
        st, hdrs, raw = self._req("/health")
        self.assertEqual(st, 200)
        h0 = json.loads(raw)
        self.assertEqual(h0["status"], "no_model")
        self.assertEqual(h0["backend"], "mlx")
        st_opt, opt_hdrs, _ = self._req("/v1/chat/completions", method="OPTIONS")
        self.assertEqual(st_opt, 200)
        self.assertEqual(opt_hdrs.get("Access-Control-Allow-Origin"), "*")

        # 2. Load LiquidAI/LFM3-1.7B-MLX-4bit -> mlx-vlm adapter + multimodal check
        st, _, raw = self._req("/v1/models/load", method="POST", payload={"model": "LiquidAI/LFM3-1.7B-MLX-4bit"})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["info"]["runtime"], "mlx-vlm")

        st, _, raw = self._req("/v1/models")
        self.assertEqual(st, 200)
        models = json.loads(raw)
        self.assertEqual(models["data"][0]["id"], "LiquidAI/LFM3-1.7B-MLX-4bit")

        # 3. Non-stream chat + /no_think stripping + multimodal image + token_ids
        self.adapter.next_reply = "<think>hidden</think>\nCraft oak planks."
        st, _, raw = self._req(
            "/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect chest /no_think"},
                        {"type": "image_url", "image_url": {"url": "file:///tmp/frame.png"}},
                    ],
                }],
                "max_tokens": 16,
                "seed": 0,
                "spec_mode": "draft_model",
                "stream": False,
            },
        )
        self.assertEqual(st, 200)
        body = json.loads(raw)
        self.assertEqual(body["choices"][0]["message"]["content"], "Craft oak planks.")
        self.assertEqual(body["token_ids"], [42, 108, 777, 999])
        self.assertEqual(self.adapter.calls[-1]["images"], ["file:///tmp/frame.png"])
        self.assertFalse(self.adapter.calls[-1]["enable_thinking"])
        self.assertEqual(self.adapter.calls[-1]["spec_mode"], "draft_model")

        # 4. Prefix cache hit on follow-up turn sharing exact prefix of Turn 1
        turn1_prefix = [
            {"role": "user", "content": "Inspect chest /no_think"},
            {"role": "assistant", "content": "Craft oak planks."},
            {"role": "user", "content": "Now craft sticks."},
        ]
        # Store clean prefix via non-tool turn first, then extend exact prompt
        self._req("/v1/chat/completions", method="POST", payload={"messages": turn1_prefix[:1], "enable_thinking": False})
        st, _, raw = self._req("/v1/chat/completions", method="POST", payload={"messages": turn1_prefix, "enable_thinking": False})
        self.assertEqual(st, 200)
        self.assertTrue(self.adapter.calls[-1]["reused_kv"])
        h_pc = json.loads(self._req("/health")[2])["prefix_cache"]
        self.assertGreaterEqual(h_pc["hits"], 1)
        self.assertGreater(h_pc["tokens_saved"], 0)
        self.assertGreater(h_pc["hit_rate"], 0.0)

        # 5. Tool call extraction into OpenAI tool_calls
        self.adapter.next_reply = '<tool_call>{"name":"moveTo","arguments":{"x":10,"y":64,"z":-3}}</tool_call>'
        tools = [{
            "type": "function",
            "function": {
                "name": "moveTo",
                "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x", "y", "z"]},
            },
        }]
        st, _, raw = self._req(
            "/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "Walk"}], "tools": tools, "enable_thinking": False},
        )
        self.assertEqual(st, 200)
        tc_body = json.loads(raw)
        self.assertEqual(tc_body["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(tc_body["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "moveTo")

        # 6. SSE stream=true emits deltas, usage + token_ids chunk, and [DONE]
        self.adapter.next_reply = "Hello world"
        st, hdrs, raw = self._req(
            "/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "Hi"}], "stream": True, "enable_thinking": True},
        )
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
        self.assertIn("data: [DONE]", raw)
        sse_objs = [
            json.loads(ln[6:])
            for ln in raw.splitlines()
            if ln.startswith("data: ") and ln[6:].strip() != "[DONE]"
        ]
        self.assertTrue(any(o.get("token_ids") == [42, 108, 777, 999] and "usage" in o for o in sse_objs))

        # 7. Unload resets model and prefix cache cleanly
        st, _, _ = self._req("/v1/models/unload", method="POST", payload={})
        self.assertEqual(st, 200)
        h_end = json.loads(self._req("/health")[2])
        self.assertEqual(h_end["state"], "no_model")
        self.assertEqual(h_end["mem_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
