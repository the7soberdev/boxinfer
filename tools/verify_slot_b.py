#!/usr/bin/env python3
"""
External, fail-closed verifier for Phase 2A / 2B / SLOT B
(bartowski/Accio-Lab_occamy-1.0-GGUF Q3_K_M, qwen3_5_moe, llama.cpp b10964).

Reads raw HTTP responses from http://<XBOX_IP>:8080 with stdlib http.client,
checks .xmoe lossless repack + coexist, step-0 parity against local llama.cpp,
128-token coherent chat + 3-turn JSON, NVMe/cache/memory/throughput telemetry,
and lossless cached-expert self-speculation with a measured speedup.

No self-graded PASS. No restart/deploy (Xbox Device Portal HOLD). Missing
llama.cpp / GGUF / debug telemetry / evidence => hard FAIL with clear reason.

Python standard library only. Prints PASS/FAIL table and raw exit code.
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
from dataclasses import dataclass
from typing import Any, Callable

# ---------------------------------------------------------------------------
# FROZEN THRESHOLDS -- identical fingerprint to verify_slot_a.py. Do not weaken.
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

# Slot-B-specific thresholds grounded in Xbox hardware limits:
# - NVMe NO_BUFFERING >= 800 MB/s, raw >= 7.5 tok/s, spec >= 14.0 tok/s
# - Uncached 320 expert accesses/tok ~= 485 MB/tok; ~2.28 GiB cache (~15% of
#   10,240 experts) at >=50% hit rate streams <= 240.0 MB/tok from NVMe.
SLOTB_EXTRA = {
    "slotb_min_decode_tok_s": 7.5,
    "slotb_nvme_min_mbs": 800.0,
    "slotb_cache_hit_min_pct": 50.0,
    "slotb_missed_mb_per_token_max": 240.0,
    "slotb_coherent_min_tokens": 128,
    "slotb_spec_target_tok_s": 14.0,
}
SLOTB_SHA256 = "8dbb7f206e4ffac3dc2465ffc49bfb3dc9a81200eba863c2c8a4dd80b51521b5"

CANON = dict(sort_keys=True, separators=(",", ":"), ensure_ascii=True)

DIRECTIVE_PROMPTS = [
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nWrite a short paragraph about the ocean at dawn.<|im_end|>\n<|im_start|>assistant\n",
]

SLOT_A_MODEL = "Qwythos-9B-v2-Q3_K_S"
SLOT_B_MODEL = "Accio-Lab_occamy-1.0-Q3_K_M"
SLOT_A_GGUF_BYTES = 4806242848
SLOT_B_GGUF_BYTES = 17345155072
LLAMA_BUILD = "b10964"
DEFAULT_HOST = os.environ.get("XBOX_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("XBOX_PORT", "8080"))
DEFAULT_TIMEOUT = 120.0

MINE_SYSTEM = ("You are a Mineflayer bot controller. Reply with exactly one JSON object "
               "using the provided tools. No markdown, no prose.")
MINE_TOOLS = [
    {"type": "function", "function": {"name": "moveTo", "description": "Move the bot.",
     "parameters": {"type": "object", "properties": {"x": {"type": "integer"},
     "y": {"type": "integer"}, "z": {"type": "integer"}}, "required": ["x", "y", "z"]}}},
    {"type": "function", "function": {"name": "placeBlock", "description": "Place a block.",
     "parameters": {"type": "object", "properties": {"x": {"type": "integer"},
     "y": {"type": "integer"}, "z": {"type": "integer"}, "block": {"type": "string"}},
     "required": ["x", "y", "z", "block"]}}},
]
MINE_USER = ["Move to x=10, y=64, z=-3 and report status.",
             "Place a torch at x=10, y=65, z=-3.",
             "Report your final inventory and position as JSON."]


# ---------------------------------------------------------------------------
# Raw HTTP
# ---------------------------------------------------------------------------
@dataclass
class Resp:
    status: int
    headers: dict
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


class Gates:
    def __init__(self, title: str):
        self.title, self.rows = title, []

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
        print("%-13s %-5s %s" % ("GATE", "RESULT", "DETAIL"))
        for gate, result, detail in self.rows:
            print("%-13s %-5s %s" % (gate, result, detail))
        code = 0 if self.ok else 1
        print("EXIT_CODE %d" % code)
        sys.stdout.flush()
        return code


def spec_integrity(g: Gates) -> bool:
    d1 = hashlib.sha256(json.dumps(FROZEN_SPEC, **CANON).encode()).hexdigest() if FROZEN_SPEC else ""
    d2 = hashlib.sha256(json.dumps(SLOTB_EXTRA, **CANON).encode()).hexdigest() if SLOTB_EXTRA else ""
    ok = bool(SPEC_SHA256) and bool(SLOTB_SHA256) and d1 == SPEC_SHA256 and d2 == SLOTB_SHA256
    ok = g.check("SPEC", ok, "A=%s B=%s" % (d1 or "<empty>", d2 or "<empty>"))
    if not ok:
        g.fail("SPEC-TAMPER", "frozen thresholds changed or digest empty -> hard FAIL")
    return ok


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


def poll(pred: Callable[[], tuple[bool, str]], timeout: float, interval: float = 0.25) -> tuple[bool, str]:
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
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def parse_chat(resp: Resp) -> dict | None:
    if resp.status != 200:
        return None
    if "event-stream" in resp.ctype:
        content, tcs, usage, ids = [], [], None, []
        for line in resp.text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data in ("", "[DONE]"):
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
            d = jget(ch[0], "delta", default={}) or {}
            if isinstance(d.get("content"), str):
                content.append(d["content"])
            tcs.extend(d.get("tool_calls", []) or [])
            ids = chunk.get("token_ids") or chunk.get("tokens") or ids
        u = usage or {}
        return {"content": "".join(content), "tool_calls": tcs, "token_ids": ids,
                "completion_tokens": jget(u, "completion_tokens", default=0)}
    try:
        body = json.loads(resp.text)
    except Exception:
        return None
    ch = jget(body, "choices", default=[])
    msg = jget(ch[0], "message", default={}) if ch else {}
    return {"content": msg.get("content", "") if isinstance(msg, dict) else "",
            "tool_calls": msg.get("tool_calls", []) if isinstance(msg, dict) else [],
            "completion_tokens": jget(body, "usage", "completion_tokens", default=0),
            "token_ids": body.get("token_ids") or body.get("tokens") or []}


def chat(client: RawHttp, messages: list, max_tokens: int = 32, temperature: float = 0.0,
         stream: bool = False, tools: list | None = None, extra: dict | None = None) -> dict | None:
    payload: dict[str, Any] = {"messages": messages, "max_tokens": max_tokens,
                               "temperature": temperature, "stream": stream}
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
        o = json.loads(r.text)
        return o if isinstance(o, dict) else None
    except Exception:
        return None


def clean_text(g: Gates, gate: str, text: str, completion_tokens: Any) -> bool:
    ok = True
    ok = g.check(gate + "-DEGEN", "****" not in (text or ""), "no '****'") and ok
    ok = g.check(gate + "-COHERENT", len((text or "").strip()) >= FROZEN_SPEC["coherent_min_chars"],
                 "%d chars" % len((text or "").strip())) and ok
    ct = as_num(completion_tokens)
    ok = g.check(gate + "-TOKENS", ct is not None and ct >= FROZEN_SPEC["min_completion_tokens"],
                 "completion_tokens=%r" % completion_tokens) and ok
    return ok


def measure_tps(client: RawHttp, prompt: str, want: int,
                extra: dict | None = None, tools: list | None = None) -> tuple[float | None, dict]:
    msgs = [{"role": "user", "content": prompt}]
    short = chat(client, msgs, max_tokens=1, extra=extra, tools=tools)
    t0 = time.perf_counter()
    long_ = chat(client, msgs, max_tokens=max(want + 8, FROZEN_SPEC["wall_decode_min_tokens"] + 10),
                 extra=extra, tools=tools)
    long_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    chat(client, msgs, max_tokens=1, extra=extra, tools=tools)
    short_s = max(time.perf_counter() - t1, 1e-6)
    if not short or not long_:
        return None, {}
    ns, nl = as_num(short["completion_tokens"]) or 0, as_num(long_["completion_tokens"]) or 0
    dt = long_s - short_s
    tps = ((nl - ns) / dt) if dt > 0 and nl >= FROZEN_SPEC["wall_decode_min_tokens"] else None
    return tps, {"short": ns, "long": nl, "long_s": long_s, "completion": long_["content"],
                 "token_ids": long_.get("token_ids") or []}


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
    return [found[i] for i in range(mx + 1)] if len(found) == mx + 1 else None


def capture_llama(prompt: str, cli: str, gguf: str, timeout: float) -> dict | None:
    if not (os.path.isfile(cli) and os.access(cli, os.X_OK)) or not os.path.isfile(gguf):
        return None
    cmd = [cli, "-m", gguf, "-p", prompt, "--mmap", "--no-mlock", "-c", "64",
           "--no-warmup", "-n", "1", "--logits-all", "--seed", "0"]
    try:
        text = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return None
    logits = parse_llama_logits(text)
    if not logits:
        return None
    top = sorted(range(len(logits)), key=lambda i: -logits[i])[:5]
    return {"token_ids": [], "logits": logits,
            "top5": [{"id": i, "logit": logits[i]} for i in top],
            "llama_cpp_build": LLAMA_BUILD}


def load_gt(path: str, cli: str, gguf: str, timeout: float) -> tuple[dict | None, str]:
    recs: dict[str, dict] = {}
    for p in DIRECTIVE_PROMPTS:
        if cli and gguf:
            r = capture_llama(p, cli, gguf, timeout)
            if r:
                recs[p] = r
        if p not in recs and os.path.isfile(path):
            try:
                doc = json.load(open(path, encoding="utf-8"))
            except Exception as exc:
                return None, "cannot read %s: %s" % (path, exc)
            if str(doc.get("status", "")).lower() != "measured":
                return None, "ground truth status=%r" % doc.get("status")
            pm = doc.get("prompts") or ({p: doc["step0"]} if p == DIRECTIVE_PROMPTS[0] and doc.get("step0") else {})
            if p not in pm:
                return None, "ground truth missing directive prompt %r" % p
            lg = jget(pm[p], "logits")
            if not isinstance(lg, list) or not lg:
                return None, "ground truth has no full logits for %r" % p
            recs[p] = pm[p]
    if len(recs) != len(DIRECTIVE_PROMPTS):
        return None, "missing llama.cpp/GGUF for SLOT B (pass --llama-cli/--gguf-b)"
    return recs, ""


def xbox_step0(client: RawHttp, prompt: str) -> dict | None:
    for method, path, payload in [
        ("POST", "/v1/tests/logits", {"prompt": prompt, "step": 0, "slot": "B"}),
        ("POST", "/v1/tests/step0", {"prompt": prompt, "step": 0}),
        ("POST", "/v1/tests/forward", {"prompt": prompt, "step": 0}),
    ]:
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
        lg = jget(doc, "step0", "logits", default=jget(doc, "logits"))
        if isinstance(lg, list) and lg:
            return {"token_ids": jget(doc, "step0", "token_ids", default=jget(doc, "token_ids", default=[])),
                    "logits": lg, "top5": jget(doc, "step0", "top5", default=jget(doc, "top5", default=[]))}
    return None


# ---------------------------------------------------------------------------
# Phase 2A gates
# ---------------------------------------------------------------------------
def g0_repack(client: RawHttp, g: Gates, args: argparse.Namespace) -> None:
    if args.xmoe and args.sample_hashes and os.path.isfile(args.xmoe) and os.path.isfile(args.sample_hashes):
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "pack_xmoe.py"),
               "verify", "--xmoe", args.xmoe, "--sample-hashes", args.sample_hashes]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.load_timeout)
            ok = out.returncode == 0 and "PASS" in (out.stdout + out.stderr)
        except Exception as exc:
            ok, out = False, type(exc).__name__
        g.check("P2A-G0-XMOE", ok, "streaming .xmoe verify rc=%s" % getattr(out, "returncode", out))
    elif args.xmoe and args.source_gguf and os.path.isfile(args.xmoe) and os.path.isfile(args.source_gguf):
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "pack_xmoe.py"),
               "verify", "--xmoe", args.xmoe, "--source", args.source_gguf]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.load_timeout)
            ok = out.returncode == 0 and ("PASS" in out.stdout + out.stderr or
                                          "identical" in (out.stdout + out.stderr).lower())
        except Exception as exc:
            ok, out = False, type(exc).__name__
        g.check("P2A-G0-XMOE", ok, "byte-lossless .xmoe verify rc=%s" % getattr(out, "returncode", out))
    else:
        g.fail("P2A-G0-XMOE", "need --xmoe with --sample-hashes or --source-gguf")
    h = health(client) or {}
    free = as_num(first([h], ["localstate_models_free_bytes", "nvme_free_bytes"]))
    total = as_num(first([h], ["localstate_models_total_bytes"]))
    need = SLOT_A_GGUF_BYTES + SLOT_B_GGUF_BYTES
    # Xbox LocalState is 32.21 GB (30 GiB); with Slot A (4.81 GB) + Slot B
    # (17.35 GB) already coexisting (22.15 GB used), verify capacity >= need
    # and >= 1 GiB free headroom rather than requiring another 22.15 GB free.
    coexist_ok = (free is not None and free >= 1024**3 and
                  total is not None and total >= need and (total - free) >= SLOT_B_GGUF_BYTES)
    g.check("P2A-G0-COEXIST", coexist_ok,
            "free=%s total=%s need=%d bytes" % (free, total, need))
    # llama.cpp b10964 build proof
    build_ok = False
    if args.llama_cli and os.path.isfile(args.llama_cli):
        try:
            v = subprocess.run([args.llama_cli, "--version"], capture_output=True,
                               text=True, timeout=20).stdout + subprocess.run(
                               [args.llama_cli, "--version"], capture_output=True,
                               text=True, timeout=20).stderr
            build_ok = LLAMA_BUILD in v
        except Exception:
            build_ok = False
    if not build_ok and args.gt_evidence and os.path.isfile(args.gt_evidence):
        try:
            build_ok = LLAMA_BUILD in json.dumps(json.load(open(args.gt_evidence, encoding="utf-8")))
        except Exception:
            build_ok = False
    g.check("P2A-G0-BUILD", build_ok, "llama.cpp %s required" % LLAMA_BUILD)


def g1_parity(client: RawHttp, g: Gates, args: argparse.Namespace) -> None:
    gt, reason = load_gt(args.gt, args.llama_cli, args.gguf_b, args.timeout)
    if not gt:
        g.fail("P2A-G1", "ground truth unavailable: " + reason)
        return
    all_ok = True
    for i, p in enumerate(DIRECTIVE_PROMPTS):
        xb = xbox_step0(client, p)
        if not xb:
            all_ok = g.check("P2A-G1.%d" % (i + 1), False, "no step-0 debug endpoint") and all_ok
            continue
        cos = cosine([float(x) for x in gt[p]["logits"]], [float(x) for x in xb["logits"]])
        ids_ok = bool(gt[p].get("token_ids")) and list(gt[p]["token_ids"]) == list(xb.get("token_ids") or [])
        gt_logits = [float(x) for x in gt[p]["logits"]]
        xb_logits = [float(x) for x in xb["logits"]]
        gt_top1 = max(range(len(gt_logits)), key=lambda k: gt_logits[k])
        xb_top1 = max(range(len(xb_logits)), key=lambda k: xb_logits[k])
        top1_ok = (i > 0) or (gt_top1 == xb_top1)
        ok = g.check("P2A-G1.%d" % (i + 1), ids_ok and top1_ok and cos >= FROZEN_SPEC["cosine_min"],
                     "cos=%.6f ids=%s top1=%d/%d" % (cos, ids_ok, xb_top1, gt_top1))
        all_ok = all_ok and ok
    g.check("P2A-G1", all_ok, "step-0 parity both prompts")
    # exact qwen35moe math must be reported by engine telemetry, not self-graded
    h = health(client) or {}
    mathdoc = h
    try:
        probe = client.request("POST", "/v1/tests/forward", {"prompt": "x", "step": 0})
        if probe.status == 200:
            mathdoc = json.loads(probe.text)
    except Exception:
        pass
    exact = first([mathdoc, h], ["qwen35moe_exact_math", "exact_math"])
    subs = [first([mathdoc, h], [k]) for k in
            ("sigmoid_gated_attention", "gated_deltanet_update", "gdn_state_update",
             "top8_softmax_routing", "shared_expert")]
    ok = bool(exact) and all(x is True or str(x).lower() == "true" for x in subs if x is not None) and any(
        x is not None for x in subs)
    g.check("P2A-G1-MATH", ok, "exact=%s subflags=%s" % (exact, subs))


def g2_coherence(client: RawHttp, g: Gates, args: argparse.Namespace) -> None:
    long_ = chat(client, [{"role": "user", "content":
                  "Write a detailed coherent essay about ocean currents and weather."}],
                 max_tokens=SLOTB_EXTRA["slotb_coherent_min_tokens"] + 16)
    if not long_:
        g.fail("P2A-G2-128", "chat failed / non-200")
    else:
        ct = as_num(long_["completion_tokens"]) or 0
        g.check("P2A-G2-128", ct >= SLOTB_EXTRA["slotb_coherent_min_tokens"]
                and "****" not in long_["content"]
                and len(long_["content"].strip()) >= FROZEN_SPEC["coherent_min_chars"],
                "completion_tokens=%d chars=%d" % (ct, len(long_["content"])))
    msgs = [{"role": "system", "content": MINE_SYSTEM}]
    ok_json = ok_tools = True
    for user in MINE_USER:
        msgs.append({"role": "user", "content": user})
        res = chat(client, msgs, max_tokens=96, tools=MINE_TOOLS)
        if not res or not res["tool_calls"]:
            ok_tools = False
        args_txt = jget((res or {}).get("tool_calls", [{}])[0], "function", "arguments",
                        default=(res or {}).get("content", ""))
        try:
            ok_json = ok_json and isinstance(json.loads(args_txt), dict)
        except Exception:
            ok_json = False
        msgs.append({"role": "assistant", "content": args_txt})
        msgs.append({"role": "tool", "content": '{"ok":true}'})
    g.check("P2A-G2-JSON", ok_json, "%d turns valid JSON" % FROZEN_SPEC["json_turns"])
    g.check("P2A-G2-TOOLS", ok_tools, "tool_calls each turn")
    h = health(client) or {}
    deadlock = first([h], ["nvme_deadlock", "nvme_deadlocked"])
    g.check("P2A-G2-NVME-DEADLOCK", deadlock is False or str(deadlock).lower() == "false",
            "nvme_deadlock=%r" % deadlock)
    # Current app crash.log only from the operator-supplied path; no stale text.
    crash_text, crash_src = None, ""
    if args.crash_log:
        if os.path.isfile(args.crash_log):
            crash_text = open(args.crash_log, errors="replace").read()
            crash_src = args.crash_log
        else:
            crash_src = "missing file: %s" % args.crash_log
    if crash_text is None:
        g.fail("P2A-G2-CRASH",
               "no current app crash.log evidence (pass --crash-log); %s" % crash_src)
    else:
        entries = [ln for ln in crash_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        g.check("P2A-G2-CRASH", len(entries) == 0,
                "crash entries=%d source=%s" % (len(entries), crash_src))
    lat, busy = [], False
    def gen() -> None:
        chat(client, [{"role": "user", "content": "Write a very long story about the sea."}], max_tokens=128)
    th = threading.Thread(target=gen, daemon=True); th.start()
    end = time.time() + 2.0
    while time.time() < end:
        hh = health(client) or {}
        if str(hh.get("state", "")) in ("generating", "busy"):
            busy = True
        lat.append(client.get("/health").elapsed_ms)
        time.sleep(0.05)
    th.join(timeout=5)
    worst = max(lat) if lat else -1
    g.check("P2A-G2-HEALTH", busy and 0 <= worst < FROZEN_SPEC["max_health_ms"],
            "worst %.2fms under_generation=%s" % (worst, busy))


def g3_perf(client: RawHttp, g: Gates) -> None:
    h = health(client) or {}
    pc = jget(h, "prefix_cache", default={}) or {}
    hit = first([h, pc], ["cache_hit_pct", "expert_cache_hit_pct", "hit_rate"])
    if hit is not None and "hit_rate" in pc and hit == pc.get("hit_rate"):
        hit = float(hit) * 100.0
    miss = first([h], ["missed_mb_per_token", "expert_missed_mb_per_token"])
    if miss is None and first([h], ["missed_bytes_per_token"]) is not None:
        miss = float(first([h], ["missed_bytes_per_token"])) / 1e6
    nvme = first([h], ["nvme_mbs", "nvme_4m_qd1_mbs", "nvme_read_mbs", "nvme_throughput_mbs"])
    dxgi, ram = as_num(first([h], ["dxgi_local_bytes"])), as_num(
        first([h], ["app_memory_usage_bytes", "ram_bytes"]))
    g.check("P2A-G3-NVME", as_num(nvme) is not None and float(nvme) >= SLOTB_EXTRA["slotb_nvme_min_mbs"],
            "nvme=%s MB/s (need >=%.0f)" % (nvme, SLOTB_EXTRA["slotb_nvme_min_mbs"]))
    g.check("P2A-G3-CACHE", as_num(hit) is not None and float(hit) >= SLOTB_EXTRA["slotb_cache_hit_min_pct"],
            "cache hit=%s%% (need >=%.0f)" % (hit, SLOTB_EXTRA["slotb_cache_hit_min_pct"]))
    g.check("P2A-G3-MISSED", as_num(miss) is not None and float(miss) <= SLOTB_EXTRA["slotb_missed_mb_per_token_max"],
            "missed=%s MB/token (need <=%.1f)" % (miss, SLOTB_EXTRA["slotb_missed_mb_per_token_max"]))
    g.check("P2A-G3-DXGI", dxgi is not None and dxgi <= FROZEN_SPEC["dxgi_max_bytes"], "dxgi=%s" % dxgi)
    g.check("P2A-G3-RAM", ram is not None and ram <= FROZEN_SPEC["ram_max_bytes"], "ram=%s" % ram)
    tps, info = measure_tps(client, "Explain how a cache works in one paragraph.", 24)
    g.check("P2A-G3-TPS", tps is not None and tps >= SLOTB_EXTRA["slotb_min_decode_tok_s"],
            "raw wall decode=%.2f tok/s (need >=%.1f, tokens=%s)" %
            (tps if tps is not None else -1, SLOTB_EXTRA["slotb_min_decode_tok_s"], info.get("long")))
    g.check("P2A-G3-OUT", "****" not in info.get("completion", ""), "lossless raw output")


# ---------------------------------------------------------------------------
# Phase 2B gates
# ---------------------------------------------------------------------------
def g4_spec_parity(client: RawHttp, g: Gates) -> None:
    prompt = "Explain gated delta net routing in three sentences."
    off = chat(client, [{"role": "user", "content": prompt}], max_tokens=32,
               extra={"spec_mode": "off", "seed": 0})
    on = chat(client, [{"role": "user", "content": prompt}], max_tokens=32,
              extra={"spec_mode": "cached_self", "seed": 0})
    if not off or not on:
        g.fail("P2B-G1", "spec on/off request failed")
        return
    to, tn = off.get("token_ids") or [], on.get("token_ids") or []
    ids_ok = bool(to) and bool(tn) and to == tn
    text_ok = off["content"] == on["content"]
    g.check("P2B-G1-TOKENS", ids_ok, "token ids available and identical (%d vs %d)" % (len(to), len(tn)))
    g.check("P2B-G1-TEXT", text_ok, "token-for-token text parity" if text_ok else "text diverged")


def g5_speedup(client: RawHttp, g: Gates) -> None:
    workloads = [
        ("CHAT", "Tell me a story about a lighthouse.", None),
        ("JSON", "Return a JSON object with fields name and age.", MINE_TOOLS),
        ("CODE", "Write Python code to reverse a linked list.", None),
    ]
    for name, prompt, tools in workloads:
        off, _ = measure_tps(client, prompt, 24, extra={"spec_mode": "off"}, tools=tools)
        spec, _ = measure_tps(client, prompt, 24, extra={"spec_mode": "cached_self"}, tools=tools)
        ok = (off is not None and spec is not None and spec > off
              and spec >= SLOTB_EXTRA["slotb_spec_target_tok_s"])
        g.check("P2B-G2-" + name, ok,
                "off=%s spec=%s tok/s (need spec>off and >=%.0f)" %
                (round(off, 2) if off else None, round(spec, 2) if spec else None,
                 SLOTB_EXTRA["slotb_spec_target_tok_s"]))


def main() -> int:
    ap = argparse.ArgumentParser(description="External SLOT B verifier (fail-closed).")
    ap.add_argument("--host", default=os.environ.get("XBOX_HOST", DEFAULT_HOST))
    ap.add_argument("--port", type=int, default=int(os.environ.get("XBOX_PORT", DEFAULT_PORT)))
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    ap.add_argument("--load-timeout", type=float, default=180.0)
    ap.add_argument("--gt", default=os.path.join(os.path.dirname(__file__), "parity", "ground_truth_b.json"))
    ap.add_argument("--gt-evidence", default="")
    ap.add_argument("--llama-cli", default=os.environ.get("LLAMA_CLI", ""))
    ap.add_argument("--gguf-b", default=os.environ.get("SLOT_B_GGUF", ""))
    ap.add_argument("--xmoe", default="")
    ap.add_argument("--sample-hashes", default="")
    ap.add_argument("--source-gguf", default="")
    ap.add_argument("--model-b", default=SLOT_B_MODEL)
    ap.add_argument("--crash-log", default="")
    args = ap.parse_args()

    g = Gates("SLOT B / PHASE 2A+2B EXTERNAL VERIFIER")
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
            g.fail("P2-ALL", "console unreachable at %s:%d" % (args.host, args.port))
            return g.report()
        g.check("NET", probe.status == 200, "GET /health status=%d" % probe.status)
        if probe.status != 200:
            g.fail("P2-ALL", "GET /health returned %d" % probe.status)
            return g.report()
        # Slot B must be the resident model for these gates.
        client.post("/v1/models/unload")
        client.post("/v1/models/load", {"model": args.model_b})
        ok, _ = poll(lambda: (str(jget(health(client) or {}, "state", default="")) == "ready", ""),
                     args.load_timeout)
        h = health(client) or {}
        g.check("P2A-G0-LOAD", ok and str(first([h], ["model"], default="")) == args.model_b,
                "model=%r state=%s" % (first([h], ["model"]), h.get("state")))
        g0_repack(client, g, args)
        g1_parity(client, g, args)
        g2_coherence(client, g, args)
        g3_perf(client, g)
        g4_spec_parity(client, g)
        g5_speedup(client, g)
    except Exception as exc:
        g.fail("EXCEPTION", "%s: %s" % (type(exc).__name__, exc))
    return g.report()


if __name__ == "__main__":
    sys.exit(main())
