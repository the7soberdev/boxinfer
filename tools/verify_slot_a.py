#!/usr/bin/env python3
"""
External, fail-closed verifier for Phase 1 / SLOT A (Qwythos-9B-v2 Q3_K_S).

Red-team authority. Reads raw HTTP responses from http://<XBOX_IP>:8080 with
stdlib http.client (equivalent to `curl -i`), compares step-0 logits/token IDs
against local llama.cpp ground truth, and measures decode tok/s on the wall
clock. It never trusts in-app self-graded metrics; it cross-checks them.

STRICT: this script does NOT restart/deploy anything (Xbox Device Portal HOLD).
Cold-restart and crash.log evidence must be supplied by the operator via files.
If llama.cpp / the GGUF / a debug endpoint / evidence is missing, the relevant
gate FAILS CLOSED with a clear reason; no PASS is ever inferred.

Python standard library only. Prints a compact PASS/FAIL table and raw exit code.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

# ---------------------------------------------------------------------------
# FROZEN THRESHOLDS -- do not weaken. The digest pins the exact values below.
# Editing any value changes SPEC_SHA256 and triggers a hard FAIL at runtime.
# ---------------------------------------------------------------------------
FROZEN_SPEC = {
    "cosine_min": 0.985,
    "max_fences_per_token": 1,
    "max_postload_disk_read_ops": 0,
    "dxgi_max_bytes": int(3.95 * 1024**3),
    "ram_max_bytes": int(4.88 * 1024**3),
    "min_decode_tok_s": 13.5,
    "max_health_ms": 100.0,
    "max_residual_bytes": 32 * 1024**2,
    "coherent_min_chars": 32,
    "min_completion_tokens": 1,
    "json_turns": 3,
    "cold_restarts": 2,
    "wall_decode_min_tokens": 16,
}
SPEC_SHA256 = "f1b1c3019641d08fc6cf72c768ee8eb3bd5f2b68bc40d7242be063001361efa1"

CANON = dict(sort_keys=True, separators=(",", ":"), ensure_ascii=True)

# Exact two prompts from the master directive (no substitutions). Ground truth
# must contain records keyed by BOTH strings verbatim.
DIRECTIVE_PROMPTS = [
    "The capital of France is",
    "<|im_start|>user\nSay hello in one sentence.<|im_end|>\n<|im_start|>assistant\n",
]
LLAMA_BUILD = "b10964"  # directive: ground truth runtime must be llama.cpp b10964

SLOT_A_MODEL = "Qwythos-9B-v2-Q3_K_S"
DEFAULT_HOST = os.environ.get("XBOX_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("XBOX_PORT", "8080"))
DEFAULT_TIMEOUT = 120.0

MINE_SYSTEM = (
    "You are a Mineflayer bot controller. Reply with exactly one JSON object "
    "using the provided tools. No markdown, no prose."
)
MINE_TOOLS = [
    {"type": "function", "function": {
        "name": "moveTo",
        "description": "Move the bot to a coordinate.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "integer"}, "y": {"type": "integer"}, "z": {"type": "integer"}},
            "required": ["x", "y", "z"]}}},
    {"type": "function", "function": {
        "name": "placeBlock",
        "description": "Place a block at a coordinate.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "integer"}, "y": {"type": "integer"}, "z": {"type": "integer"},
            "block": {"type": "string"}}, "required": ["x", "y", "z", "block"]}}},
]
MINE_USER = [
    "Move to x=10, y=64, z=-3 and report status.",
    "Place a torch at x=10, y=65, z=-3.",
    "Report your final inventory and position as JSON.",
]


# ---------------------------------------------------------------------------
# Raw HTTP (stdlib). Captures status line, headers and body bytes.
# ---------------------------------------------------------------------------
@dataclass
class Resp:
    status: int
    headers: dict[str, str]
    body: bytes
    elapsed_ms: float
    raw_head: str = ""

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    @property
    def ctype(self) -> str:
        return self.headers.get("content-type", "")


class RawHttp:
    """Raw requests to the LAN inference server; no third-party clients."""

    def __init__(self, host: str, port: int, timeout: float):
        self.host, self.port, self.timeout = host, port, timeout

    def request(self, method: str, path: str, payload: dict | None = None,
                raw_body: bytes | None = None, extra_headers: dict | None = None) -> Resp:
        body = raw_body
        headers = {"Connection": "close"}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if extra_headers:
            headers.update(extra_headers)
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        t0 = time.perf_counter()
        try:
            conn.request(method, path, body=body, headers=headers)
            r = conn.getresponse()
            data = r.read()
            elapsed = (time.perf_counter() - t0) * 1000.0
            hdict = {k.lower(): v for k, v in r.getheaders()}
            head = "HTTP/1.1 %d %s\r\n" % (r.status, r.reason)
            head += "".join("%s: %s\r\n" % (k, v) for k, v in r.getheaders())
            return Resp(r.status, hdict, data, elapsed, head)
        finally:
            conn.close()

    def get(self, path: str) -> Resp:
        return self.request("GET", path)

    def post(self, path: str, payload: dict | None = None,
             raw_body: bytes | None = None) -> Resp:
        return self.request("POST", path, payload=payload, raw_body=raw_body)


# ---------------------------------------------------------------------------
# Gate accumulator / compact table
# ---------------------------------------------------------------------------
class Gates:
    def __init__(self, title: str):
        self.title = title
        self.rows: list[tuple[str, str, str]] = []

    def check(self, gate: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((gate, "PASS" if ok else "FAIL", str(detail)[:160]))
        return bool(ok)

    def fail(self, gate: str, reason: str) -> bool:
        return self.check(gate, False, reason)

    @property
    def ok(self) -> bool:
        return all(r[1] == "PASS" for r in self.rows)

    def report(self) -> int:
        print("=== %s ===" % self.title)
        print("%-12s %-5s %s" % ("GATE", "RESULT", "DETAIL"))
        for gate, result, detail in self.rows:
            print("%-12s %-5s %s" % (gate, result, detail))
        code = 0 if self.ok else 1
        print("EXIT_CODE %d" % code)
        sys.stdout.flush()
        return code


def spec_integrity(g: Gates) -> bool:
    canonical = json.dumps(FROZEN_SPEC, **CANON)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest() if FROZEN_SPEC else ""
    ok = bool(SPEC_SHA256) and digest == SPEC_SHA256
    ok = g.check("SPEC", ok, "sha256=%s pinned=%s" % (digest or "<empty>", SPEC_SHA256 or "<empty>"))
    if not ok:
        g.fail("SPEC-TAMPER", "frozen thresholds changed or digest empty -> hard FAIL")
    return ok


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def jget(obj: Any, *path: str, default: Any = None) -> Any:
    cur = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def first(sources: list[dict], keys: list[str], default: Any = None) -> Any:
    for src in sources:
        if not isinstance(src, dict):
            continue
        for k in keys:
            if k in src and src[k] is not None:
                return src[k]
    return default


def as_num(value: Any) -> float | None:
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def poll(pred: Callable[[], tuple[bool, str]], timeout: float,
         interval: float = 0.25) -> tuple[bool, str]:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        ok, last = pred()
        if ok:
            return True, last
        time.sleep(interval)
    return False, last


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def parse_chat(resp: Resp) -> dict | None:
    if resp.status != 200:
        return None
    if "event-stream" in resp.ctype:
        content, tool_calls, usage, finish, ids = [], [], None, "", []
        for line in resp.text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]" or not data:
                continue
            try:
                chunk = json.loads(data)
            except Exception:
                continue
            if isinstance(jget(chunk, "usage"), dict):
                usage = chunk["usage"]
            ch = jget(chunk, "choices", default=[])
            if not ch:
                continue
            delta = jget(ch[0], "delta", default={}) or {}
            if isinstance(delta.get("content"), str):
                content.append(delta["content"])
            for tc in delta.get("tool_calls", []) or []:
                tool_calls.append(tc)
            if ch[0].get("finish_reason"):
                finish = ch[0]["finish_reason"]
            ids = jget(chunk, "token_ids", jget(chunk, "tokens", default=[])) or ids
        u = usage or {}
        return {"content": "".join(content), "tool_calls": tool_calls,
                "completion_tokens": jget(u, "completion_tokens", default=0),
                "prompt_tokens": jget(u, "prompt_tokens", default=0),
                "token_ids": ids, "finish_reason": finish}
    try:
        body = json.loads(resp.text)
    except Exception:
        return None
    ch = jget(body, "choices", default=[])
    msg = jget(ch[0], "message", default={}) if ch else {}
    ids = jget(body, "token_ids", jget(body, "tokens",
               jget(body, "debug", "token_ids", default=[]))) or []
    return {"content": msg.get("content", "") if isinstance(msg, dict) else "",
            "tool_calls": msg.get("tool_calls", []) if isinstance(msg, dict) else [],
            "completion_tokens": jget(body, "usage", "completion_tokens", default=0),
            "prompt_tokens": jget(body, "usage", "prompt_tokens", default=0),
            "token_ids": ids, "finish_reason": jget(ch[0], "finish_reason", default="") if ch else ""}


def chat(client: RawHttp, messages: list[dict], max_tokens: int = 32,
         temperature: float = 0.0, stream: bool = False, tools: list | None = None,
         extra: dict | None = None, model: str | None = None) -> dict | None:
    payload: dict[str, Any] = {"messages": messages, "max_tokens": max_tokens,
                               "temperature": temperature, "stream": stream}
    if model:
        payload["model"] = model
    if tools:
        payload["tools"] = tools
    if extra:
        payload.update(extra)
    return parse_chat(client.post("/v1/chat/completions", payload))


def health(client: RawHttp) -> dict | None:
    r = client.get("/health")
    if r.status != 200:
        return None
    try:
        obj = json.loads(r.text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def clean_text(g: Gates, gate: str, text: str, completion_tokens: Any) -> bool:
    ok = True
    if "****" in (text or ""):
        ok = g.check(gate + "-DEGEN", False, "output contains '****' (degenerate)")
    else:
        g.check(gate + "-DEGEN", True, "no '****'")
    if len((text or "").strip()) < FROZEN_SPEC["coherent_min_chars"]:
        ok = g.check(gate + "-COHERENT", False, "text shorter than %d chars" % FROZEN_SPEC["coherent_min_chars"])
    else:
        g.check(gate + "-COHERENT", True, "%d chars" % len(text.strip()))
    ct = as_num(completion_tokens)
    if ct is None or ct < FROZEN_SPEC["min_completion_tokens"]:
        ok = g.check(gate + "-TOKENS", False, "completion_tokens=%r (need >=%d)" %
                     (completion_tokens, FROZEN_SPEC["min_completion_tokens"]))
    else:
        g.check(gate + "-TOKENS", True, "completion_tokens=%d" % int(ct))
    return ok


def measure_tps(client: RawHttp, prompt: str, want: int) -> tuple[float | None, dict]:
    """External wall-clock decode: (long_tokens-short_tokens)/(long_s-short_s)."""
    msgs = [{"role": "user", "content": prompt}]
    short = chat(client, msgs, max_tokens=1)
    t0 = time.perf_counter()
    long_ = chat(client, msgs, max_tokens=max(want + 8, FROZEN_SPEC["wall_decode_min_tokens"] + 10))
    long_s = time.perf_counter() - t0
    if not short or not long_:
        return None, {"short": short, "long": long_}
    ns = as_num(short["completion_tokens"]) or 0
    nl = as_num(long_["completion_tokens"]) or 0
    # short latency measured implicitly inside chat(); approximate its wall time
    # from its token count at the long-run marginal rate is NOT used: re-measure.
    t1 = time.perf_counter()
    chat(client, msgs, max_tokens=1)
    short_s = max(time.perf_counter() - t1, 1e-6)
    dt = long_s - short_s
    tps = ((nl - ns) / dt) if dt > 0 and nl >= FROZEN_SPEC["wall_decode_min_tokens"] else None
    return tps, {"short_tokens": ns, "long_tokens": nl, "long_s": long_s,
                 "short_s": short_s, "raw_tps": nl / max(long_s, 1e-6),
                 "completion": long_["content"]}


# ---------------------------------------------------------------------------
# Step-0 ground truth (llama.cpp) and Xbox debug endpoint
# ---------------------------------------------------------------------------
def parse_llama_logits(text: str) -> list[float] | None:
    found: dict[int, float] = {}
    for m in re.finditer(r'logits?\s*\[\s*\d+\s*,\s*(\d+)\s*\]\s*=\s*([-+0-9.eE]+)', text):
        found[int(m.group(1))] = float(m.group(2))
    if not found:
        for m in re.finditer(r'item\s+(\d+).*?logit\s*=\s*([-+0-9.eE]+)', text):
            found[int(m.group(1))] = float(m.group(2))
    if not found:
        return None
    mx = max(found)
    if len(found) != mx + 1:
        return None  # sparse top-K is NOT sufficient for a cosine gate
    return [found[i] for i in range(mx + 1)]


def capture_llama(prompt: str, llama_cli: str, gguf: str, timeout: float) -> dict | None:
    if not (os.path.isfile(llama_cli) and os.access(llama_cli, os.X_OK)):
        return None
    if not os.path.isfile(gguf):
        return None
    cmd = [llama_cli, "-m", gguf, "-p", prompt, "--mmap", "--no-mlock", "-c", "64",
           "--no-warmup", "-n", "1", "--logits-all", "--seed", "0"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return None
    logits = parse_llama_logits(out)
    if not logits:
        return None
    ids = sorted(range(len(logits)), key=lambda i: -logits[i])[:5]
    return {"token_ids": [], "logits": logits,
            "top5": [{"id": i, "logit": logits[i]} for i in ids],
            "source": "llama.cpp --mmap --no-mlock -c 64"}


def build_tag(text: str) -> str:
    # llama.cpp tags are either numeric (b10964) or short commit hashes (b29c606).
    m = re.search(r"\b(b[0-9a-f]{4,8})\b", str(text or ""), re.IGNORECASE)
    return m.group(1).lower() if m else ""


def check_gt_build(path: str, llama_cli: str, timeout: float) -> tuple[bool, str]:
    """Require llama.cpp b10964 ground truth; refuse b29c606 / unknown builds."""
    if llama_cli:
        try:
            out = subprocess.run([llama_cli, "--version"], capture_output=True,
                                 text=True, timeout=timeout)
            cli_tag = build_tag(out.stdout + out.stderr)
        except Exception:
            cli_tag = ""
        if cli_tag != LLAMA_BUILD:
            return False, ("llama-cli build=%s, need %s (b29c606 refused)" %
                           (cli_tag or "<unknown>", LLAMA_BUILD))
    if not os.path.isfile(path):
        return False, "ground truth file missing: %s" % path
    try:
        doc = json.load(open(path, "r", encoding="utf-8"))
    except Exception as exc:
        return False, "cannot read ground truth %s: %s" % (path, exc)
    tag = build_tag(first([doc], ["runtime", "llama_cpp_build", "build"]))
    if not tag:
        return False, "ground truth has no runtime/build tag (need llama.cpp %s)" % LLAMA_BUILD
    if tag != LLAMA_BUILD:
        return False, ("ground truth runtime=%s, need llama.cpp %s (b29c606 refused)" %
                       (tag, LLAMA_BUILD))
    return True, "llama.cpp %s" % tag


def top1_id(rec: dict | None) -> int | None:
    """Greedy top-1 token id from a ground-truth or step-0 record."""
    if not isinstance(rec, dict):
        return None
    if rec.get("greedy_top1") is not None:
        return int(rec["greedy_top1"])
    t5 = rec.get("top5")
    if isinstance(t5, list) and t5 and isinstance(t5[0], dict) and t5[0].get("id") is not None:
        return int(t5[0]["id"])
    logits = rec.get("logits")
    if isinstance(logits, list) and logits:
        return max(range(len(logits)), key=lambda i: float(logits[i]))
    return None


def load_ground_truth(path: str, llama_cli: str, gguf: str,
                      timeout: float, build_ok: bool) -> tuple[dict | None, str]:
    """Return {prompt: record} for BOTH EXACT directive prompts or (None, reason)."""
    if not build_ok:
        return None, "ground truth runtime is not llama.cpp %s (b29c606 refused)" % LLAMA_BUILD
    records: dict[str, dict] = {}
    doc: dict | None = None
    for p in DIRECTIVE_PROMPTS:
        if llama_cli and gguf:
            rec = capture_llama(p, llama_cli, gguf, timeout)
            if rec:
                records[p] = rec
        if p not in records:
            if doc is None:
                if not os.path.isfile(path):
                    return None, "ground truth file missing: %s" % path
                try:
                    doc = json.load(open(path, "r", encoding="utf-8"))
                except Exception as exc:
                    return None, "cannot read ground truth %s: %s" % (path, exc)
            if str(doc.get("status", "")).lower() not in ("measured", "verified"):
                return None, "ground truth status=%r (need measured/verified)" % doc.get("status")
            prompts = doc.get("prompts") or {}
            if p not in prompts:
                return None, "ground truth missing EXACT directive prompt: %r" % p
            rec = prompts[p]
            logits = rec.get("logits")
            if not isinstance(logits, list) or not logits:
                return None, "ground truth has no full logits for prompt: %r" % p
            records[p] = rec
    if len(records) != len(DIRECTIVE_PROMPTS):
        missing = [p for p in DIRECTIVE_PROMPTS if p not in records]
        return None, "missing llama.cpp/GGUF; unmeasured exact prompts=%r" % missing
    return records, ""


def xbox_step0(client: RawHttp, prompt: str) -> dict | None:
    candidates = [
        ("POST", "/v1/tests/logits", {"prompt": prompt, "step": 0}),
        ("POST", "/v1/tests/step0", {"prompt": prompt, "step": 0}),
        ("POST", "/v1/tests/forward", {"prompt": prompt, "step": 0}),
        ("GET", "/v1/tests/logits?step=0", None),
    ]
    for method, path, payload in candidates:
        try:
            r = client.request(method, path, payload=payload)
        except Exception:
            continue
        if r.status != 200:
            continue
        try:
            doc = json.loads(r.text)
        except Exception:
            continue
        logits = jget(doc, "step0", "logits", default=jget(doc, "logits"))
        if isinstance(logits, list) and logits:
            return {"token_ids": jget(doc, "step0", "token_ids", default=jget(doc, "token_ids", default=[])),
                    "logits": logits,
                    "top5": jget(doc, "step0", "top5", default=jget(doc, "top5", default=[]))}
    return None


def g1_parity(client: RawHttp, g: Gates, gt_path: str, llama_cli: str, gguf: str,
              timeout: float) -> None:
    build_ok, build_detail = check_gt_build(gt_path, llama_cli, timeout)
    g.check("P1-G1-BUILD", build_ok, build_detail)
    gt, reason = load_ground_truth(gt_path, llama_cli, gguf, timeout, build_ok)
    if not gt:
        g.fail("P1-G1", "ground truth unavailable: " + reason)
        return
    all_ok = True
    for idx, prompt in enumerate(DIRECTIVE_PROMPTS):
        ref = gt[prompt]
        xb = xbox_step0(client, prompt)
        if not xb:
            all_ok = g.check("P1-G1.%d" % (idx + 1), False, "no step-0 logits debug endpoint on console") and all_ok
            if idx == 0:
                all_ok = g.check("P1-G1-TOP1", False, "no Xbox step-0 for directive prompt 1") and all_ok
            continue
        a, b = ref["logits"], xb["logits"]
        cos = cosine([float(x) for x in a], [float(x) for x in b])
        ids_ok = list(ref.get("token_ids") or []) == list(xb.get("token_ids") or []) and bool(ref.get("token_ids"))
        cos_ok = cos >= FROZEN_SPEC["cosine_min"]
        ok = g.check("P1-G1.%d" % (idx + 1), ids_ok and cos_ok,
                     "cos=%.6f (>=%.3f) token_ids_match=%s top5=%s" %
                     (cos, FROZEN_SPEC["cosine_min"], ids_ok, xb.get("top5")))
        all_ok = all_ok and ok
        if idx == 0:
            gt1, xb1 = top1_id(ref), top1_id(xb)
            top1_ok = gt1 is not None and gt1 == xb1
            all_ok = g.check("P1-G1-TOP1", top1_ok,
                             "greedy top-1 prompt 1: gt=%s xbox=%s" % (gt1, xb1)) and all_ok
    g.check("P1-G1", all_ok,
            "both exact directive prompts + greedy top-1 on prompt 1" if all_ok
            else "see P1-G1.1/.2/TOP1")


# ---------------------------------------------------------------------------
# Individual gates
# ---------------------------------------------------------------------------
def g2_coherence(client: RawHttp, g: Gates) -> None:
    msgs = [{"role": "user", "content": "Write a coherent paragraph about a lighthouse at night."}]
    for tag, stream in (("NONSTREAM", False), ("STREAM", True)):
        res = chat(client, msgs, max_tokens=32, stream=stream)
        if not res:
            g.fail("P1-G2-" + tag, "chat request failed / non-200")
            continue
        clean_text(g, "P1-G2-" + tag, res["content"], res["completion_tokens"])


def disk_snapshot(hh: dict | None) -> tuple[float | None, float | None]:
    """Absolute load-time counters from /health (INFO only, never a gate)."""
    if not isinstance(hh, dict):
        return None, None
    return (as_num(first([hh], ["disk_read_ops", "diskReads"])),
            as_num(first([hh], ["disk_read_bytes", "diskReadBytes"])))


def g3_telemetry(client: RawHttp, g: Gates) -> None:
    h = health(client)
    if not h:
        g.fail("P1-G3-HEALTH", "GET /health failed")
        return
    fences = first([h], ["fenceWaitsPerToken", "fences_per_token", "fencesPerToken", "fences"])
    cmdlists = first([h], ["commandListsPerToken", "command_lists_per_token"])
    if fences is None or as_num(fences) is None:
        g.fail("P1-G3-FENCE", "no fence/token telemetry -> cannot verify <=1")
    else:
        g.check("P1-G3-FENCE", as_num(fences) <= FROZEN_SPEC["max_fences_per_token"],
                "fences/token=%s" % fences)
    if cmdlists is not None:
        g.check("P1-G3-CMDLIST", as_num(cmdlists) <= 1, "commandListsPerToken=%s" % cmdlists)
    # P1-G3-DISK: only disk reads DURING prefill/decode are banned. The absolute
    # counter includes load-time reads (e.g. 426 on app 0.1.28.0), so snapshot
    # immediately before and after a real chat window and assert delta == 0.
    abs_ops, abs_bytes = disk_snapshot(h)
    before_ops, before_bytes = disk_snapshot(health(client))
    window = chat(client, [{"role": "user", "content": "Count slowly from one to twenty in words."}],
                  max_tokens=24, temperature=0)
    after_ops, after_bytes = disk_snapshot(health(client))
    window_ok = window is not None and (as_num(window.get("completion_tokens")) or 0) >= FROZEN_SPEC["min_completion_tokens"]
    if None in (before_ops, before_bytes, after_ops, after_bytes) or not window_ok:
        g.fail("P1-G3-DISK", "incomplete window: before=%s after=%s chat_ok=%s" %
               ((before_ops, before_bytes), (after_ops, after_bytes), window_ok))
    else:
        d_ops, d_bytes = after_ops - before_ops, after_bytes - before_bytes
        g.check("P1-G3-DISK", d_ops <= FROZEN_SPEC["max_postload_disk_read_ops"] and d_bytes == 0,
                "window delta ops=%d bytes=%d (need ops<=%d,bytes=0); absolute ops=%s bytes=%s (info only)" %
                (d_ops, d_bytes, FROZEN_SPEC["max_postload_disk_read_ops"], abs_ops, abs_bytes))
    dxgi = as_num(first([h], ["dxgi_local_bytes", "dxgi_bytes"]))
    ram = as_num(first([h], ["app_memory_usage_bytes", "ram_bytes", "process_ram_bytes"]))
    g.check("P1-G3-DXGI", dxgi is not None and dxgi <= FROZEN_SPEC["dxgi_max_bytes"],
            "dxgi=%s cap=%d" % (dxgi, FROZEN_SPEC["dxgi_max_bytes"]))
    g.check("P1-G3-RAM", ram is not None and ram <= FROZEN_SPEC["ram_max_bytes"],
            "ram=%s cap=%d" % (ram, FROZEN_SPEC["ram_max_bytes"]))
    tps, info = measure_tps(client, "Count slowly from one to twenty in words.",
                            FROZEN_SPEC["wall_decode_min_tokens"])
    g.check("P1-G3-TPS", tps is not None and tps >= FROZEN_SPEC["min_decode_tok_s"],
            "wall decode=%.2f tok/s (need >=%.1f, tokens=%s)" %
            (tps if tps is not None else -1, FROZEN_SPEC["min_decode_tok_s"], info.get("long_tokens")))
    clean_text(g, "P1-G3-OUT", info.get("completion", ""), info.get("long_tokens", 0))


def g4_json(client: RawHttp, g: Gates) -> dict:
    msgs: list[dict] = [{"role": "system", "content": MINE_SYSTEM}]
    latencies, tool_ok, json_ok = [], True, True
    for i, user in enumerate(MINE_USER):
        msgs.append({"role": "user", "content": user})
        t0 = time.perf_counter()
        res = chat(client, msgs, max_tokens=96, tools=MINE_TOOLS, temperature=0)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if not res:
            tool_ok = json_ok = False
            msgs.append({"role": "assistant", "content": "{}"})
            continue
        tcs = res.get("tool_calls") or []
        if not tcs:
            tool_ok = False
        arguments = jget(tcs[0], "function", "arguments", default=res["content"]) if tcs else res["content"]
        try:
            parsed = json.loads(arguments)
            json_ok = json_ok and isinstance(parsed, dict)
        except Exception:
            json_ok = False
        msgs.append({"role": "assistant", "content": arguments})
        msgs.append({"role": "tool", "content": '{"ok":true}'})
    drop = len(latencies) >= FROZEN_SPEC["json_turns"] and latencies[-1] < latencies[0]
    g.check("P1-G4-JSON", json_ok, "%d/%d turns valid JSON" %
            (FROZEN_SPEC["json_turns"] if json_ok else 0, FROZEN_SPEC["json_turns"]))
    g.check("P1-G4-TOOLS", tool_ok, "tool_calls present each turn")
    g.check("P1-G4-CACHE", drop, "turn%d %.0fms < turn1 %.0fms" %
            (FROZEN_SPEC["json_turns"], latencies[-1] if latencies else -1,
             latencies[0] if latencies else -1))
    return {"latencies": latencies, "tool_ok": tool_ok, "json_ok": json_ok}


def g5_api(client: RawHttp, g: Gates, tools_ok: bool) -> None:
    pre = client.request("OPTIONS", "/v1/chat/completions")
    cors = all(k in pre.headers for k in
               ("access-control-allow-origin", "access-control-allow-methods",
                "access-control-allow-headers"))
    g.check("P1-G5-CORS", pre.status == 200 and cors,
            "OPTIONS status=%d headers=%s" % (pre.status, sorted(pre.headers)))
    models = client.get("/v1/models")
    mdoc = None
    try:
        mdoc = json.loads(models.text)
    except Exception:
        pass
    g.check("P1-G5-MODELS", models.status == 200 and bool(jget(mdoc, "data", default=[])),
            "GET /v1/models status=%d" % models.status)
    info = client.get("/v1/models/info")
    g.check("P1-G5-INFO", info.status == 200, "GET /v1/models/info status=%d" % info.status)
    g.check("P1-G5-TOOLS", tools_ok, "tool_calls exercised in P1-G4")
    # health latency while a generation is in flight
    latencies: list[float] = []
    saw_busy = False

    def gen() -> None:
        chat(client, [{"role": "user", "content": "Write a long detailed story about trains."}],
             max_tokens=96)

    th = threading.Thread(target=gen, daemon=True)
    th.start()
    deadline = time.time() + 2.0
    while time.time() < deadline:
        h = health(client)
        if h and str(h.get("state", "")) in ("generating", "busy"):
            saw_busy = True
        r = client.get("/health")
        latencies.append(r.elapsed_ms)
        time.sleep(0.05)
    th.join(timeout=5)
    worst = max(latencies) if latencies else -1
    g.check("P1-G5-HEALTH", saw_busy and 0 <= worst < FROZEN_SPEC["max_health_ms"],
            "worst %.2fms (need <%.1f) under_generation=%s" %
            (worst, FROZEN_SPEC["max_health_ms"], saw_busy))


def g6_lifecycle(client: RawHttp, g: Gates, args: argparse.Namespace) -> None:
    # Start from a known unloaded state. Residual = memory after unload minus
    # empty-process baseline, never in-app self-report alone.
    client.post("/v1/models/unload")
    ok, _ = poll(lambda: (str(jget(health(client) or {}, "state", default="")) in ("no_model", "unknown"), ""),
                 args.load_timeout)
    base_h = health(client) or {}
    base = as_num(first([base_h], ["app_memory_usage_bytes", "ram_bytes"])) or 0.0
    lres = client.post("/v1/models/load", {"model": args.model_a})
    loaded_ok, _ = poll(lambda: (str(jget(health(client) or {}, "state", default="")) == "ready", ""),
                        args.load_timeout)
    g.check("P1-G6-LOAD", loaded_ok and lres.status == 200, "reload status=%d" % lres.status)
    ures = client.post("/v1/models/unload")
    unloaded_ok, _ = poll(lambda: (str(jget(health(client) or {}, "state", default="")) in ("no_model", "unknown"), ""),
                          args.load_timeout)
    after = as_num(first([health(client) or {}], ["app_memory_usage_bytes", "ram_bytes"])) or 0.0
    residual = max(0.0, after - base)
    g.check("P1-G6-UNLOAD", unloaded_ok and ures.status == 200, "unload status=%d" % ures.status)
    g.check("P1-G6-RESIDUAL", residual <= FROZEN_SPEC["max_residual_bytes"],
            "residual=%.2f MiB cap=%.2f MiB" %
            (residual / 1048576.0, FROZEN_SPEC["max_residual_bytes"] / 1048576.0))
    # Reload and prove the model still generates coherently.
    client.post("/v1/models/load", {"model": args.model_a})
    reloaded_ok, _ = poll(lambda: (str(jget(health(client) or {}, "state", default="")) == "ready", ""),
                          args.load_timeout)
    h = health(client) or {}
    identity = str(first([h], ["model", "active_model"], default=""))
    gen = chat(client, [{"role": "user", "content": "Say: engine reloaded cleanly."}], max_tokens=16)
    g.check("P1-G6-RELOAD", reloaded_ok and identity == args.model_a and gen is not None
            and "****" not in (gen or {}).get("content", ""),
            "state=%s model=%r" % (h.get("state"), identity))

    # Cold restarts + crash log are operator evidence (WDP HOLD: never restart here).
    restarts = None
    if args.restart_evidence and os.path.isfile(args.restart_evidence):
        try:
            doc = json.load(open(args.restart_evidence, "r", encoding="utf-8"))
            restarts = doc.get("restarts", doc if isinstance(doc, list) else [])
        except Exception:
            restarts = None
    n_ok = sum(1 for r in (restarts or []) if isinstance(r, dict)
               and str(r.get("status", "")).lower() in ("ok", "pass", "success")) if restarts else 0
    g.check("P1-G6-RESTARTS", n_ok >= FROZEN_SPEC["cold_restarts"],
            "%d/%d verified cold restarts (%s)" %
            (n_ok, FROZEN_SPEC["cold_restarts"],
             args.restart_evidence or "no --restart-evidence (WDP restart HOLD)"))

    # Use ONLY the current app's crash.log from the operator path/evidence.
    # Never fall back to stale local text, and never pass on absent evidence.
    crash_text, crash_src = None, ""
    if args.crash_log:
        if os.path.isfile(args.crash_log):
            crash_text = open(args.crash_log, "r", errors="replace").read()
            crash_src = args.crash_log
        else:
            crash_src = "missing file: %s" % args.crash_log
    if crash_text is None:
        ev = restarts if isinstance(restarts, dict) else None
        if isinstance(restarts, list):
            for r in restarts:
                if isinstance(r, dict) and ("crash_log" in r or "crash_log_path" in r):
                    ev = r
        if isinstance(ev, dict):
            if ev.get("crash_log_path") and os.path.isfile(str(ev["crash_log_path"])):
                crash_text = open(str(ev["crash_log_path"]), "r", errors="replace").read()
                crash_src = "restart evidence crash_log_path"
            elif "crash_log" in ev:
                crash_text = str(ev.get("crash_log") or "")
                crash_src = "restart evidence crash_log"
    if crash_text is None:
        g.fail("P1-G6-CRASH",
               "no current app crash.log evidence (pass --crash-log or restart evidence); %s" % crash_src)
    else:
        entries = [ln for ln in crash_text.splitlines()
                   if ln.strip() and not ln.strip().startswith("#")]
        g.check("P1-G6-CRASH", len(entries) == 0,
                "crash.log entries=%d source=%s" % (len(entries), crash_src))


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="External SLOT A verifier (fail-closed).")
    ap.add_argument("--host", default=os.environ.get("XBOX_HOST", DEFAULT_HOST))
    ap.add_argument("--port", type=int, default=int(os.environ.get("XBOX_PORT", DEFAULT_PORT)))
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    ap.add_argument("--load-timeout", type=float, default=180.0)
    ap.add_argument("--gt", default=os.path.join(os.path.dirname(__file__), "parity", "ground_truth.json"))
    ap.add_argument("--llama-cli", default=os.environ.get("LLAMA_CLI", ""))
    ap.add_argument("--gguf", default=os.environ.get("SLOT_A_GGUF", ""))
    ap.add_argument("--model-a", default=SLOT_A_MODEL)
    ap.add_argument("--restart-evidence", default="")
    ap.add_argument("--crash-log", default="")
    args = ap.parse_args()

    g = Gates("SLOT A / PHASE 1 EXTERNAL VERIFIER")
    spec_integrity(g)
    try:
        client = RawHttp(args.host, args.port, args.timeout)
        try:
            probe = client.get("/health")
        except Exception as exc:
            probe = None
            g.fail("NET", "unreachable %s:%d (%s: %s)" %
                   (args.host, args.port, type(exc).__name__, exc))
        if probe is None:
            g.fail("P1-ALL", "console unreachable at %s:%d" % (args.host, args.port))
            return g.report()
        g.check("NET", probe.status == 200, "GET /health status=%d" % probe.status)
        if probe.status != 200:
            g.fail("P1-ALL", "GET /health returned %d" % probe.status)
            return g.report()
        g1_parity(client, g, args.gt, args.llama_cli, args.gguf, args.timeout)
        g2_coherence(client, g)
        g3_telemetry(client, g)
        g4res = g4_json(client, g)
        g5_api(client, g, g4res["tool_ok"])
        g6_lifecycle(client, g, args)
    except Exception as exc:  # never silently pass on an exception
        g.fail("EXCEPTION", "%s: %s" % (type(exc).__name__, exc))
    return g.report()


if __name__ == "__main__":
    sys.exit(main())
