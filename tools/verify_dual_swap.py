#!/usr/bin/env python3
"""
External, fail-closed SLOT A -> unload -> SLOT B -> unload -> SLOT A verifier.

Verifies each transition's residual footprint (<=32 MiB above the empty-process
baseline), that each model reloads with the correct identity, and that both
models remain intact (coherent, non-degenerate output; deterministic A/A
comparison at temperature 0). Uses raw stdlib http.client responses from
http://<XBOX_IP>:8080 only. Never restarts/deploys (Xbox Device Portal HOLD).

Fails closed with a clear reason on missing telemetry or unreachable console.
Prints a compact PASS/FAIL table and the raw exit code.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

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

SLOT_A_DEFAULT = "Qwythos-9B-v2-Q3_K_S"
SLOT_B_DEFAULT = "Accio-Lab_occamy-1.0-Q3_K_S"
PROMPT_A = "In one paragraph, describe a quiet mountain lake at sunrise."
PROMPT_B = "In one paragraph, describe a neon city after rain."


@dataclass
class Resp:
    status: int
    headers: dict
    body: bytes
    elapsed_ms: float

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")


class RawHttp:
    def __init__(self, host: str, port: int, timeout: float):
        self.host, self.port, self.timeout = host, port, timeout

    def request(self, method: str, path: str, payload: dict | None = None) -> Resp:
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Connection": "close"}
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        t0 = time.perf_counter()
        try:
            conn.request(method, path, body=body, headers=headers)
            r = conn.getresponse()
            data = r.read()
            return Resp(r.status, {k.lower(): v for k, v in r.getheaders()},
                        data, (time.perf_counter() - t0) * 1000.0)
        finally:
            conn.close()

    def get(self, path: str) -> Resp:
        return self.request("GET", path)

    def post(self, path: str, payload: dict | None = None) -> Resp:
        return self.request("POST", path, payload)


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
        print("%-14s %-5s %s" % ("GATE", "RESULT", "DETAIL"))
        for gate, result, detail in self.rows:
            print("%-14s %-5s %s" % (gate, result, detail))
        code = 0 if self.ok else 1
        print("EXIT_CODE %d" % code)
        sys.stdout.flush()
        return code


def spec_integrity(g: Gates) -> bool:
    d = hashlib.sha256(json.dumps(FROZEN_SPEC, **CANON).encode()).hexdigest() if FROZEN_SPEC else ""
    ok = bool(SPEC_SHA256) and d == SPEC_SHA256
    ok = g.check("SPEC", ok, "sha256=%s pinned=%s" % (d or "<empty>", SPEC_SHA256 or "<empty>"))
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


def as_num(v: Any) -> float | None:
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def poll(pred: Callable[[], tuple[bool, str]], timeout: float, interval: float = 0.25) -> tuple[bool, str]:
    end = time.time() + timeout
    last = ""
    while time.time() < end:
        ok, last = pred()
        if ok:
            return True, last
        time.sleep(interval)
    return False, last


def health(client: RawHttp) -> dict | None:
    r = client.get("/health")
    if r.status != 200:
        return None
    try:
        o = json.loads(r.text)
        return o if isinstance(o, dict) else None
    except Exception:
        return None


def mem_bytes(h: dict | None) -> float | None:
    for k in ("app_memory_usage_bytes", "ram_bytes", "process_ram_bytes"):
        if isinstance(h, dict) and h.get(k) is not None:
            return as_num(h[k])
    return None


def gen(client: RawHttp, prompt: str) -> dict | None:
    r = client.post("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}],
                                             "max_tokens": 24, "temperature": 0, "stream": False})
    if r.status != 200:
        return None
    try:
        b = json.loads(r.text)
    except Exception:
        return None
    ch = jget(b, "choices", default=[])
    msg = jget(ch[0], "message", default={}) if ch else {}
    return {"content": msg.get("content", "") if isinstance(msg, dict) else "",
            "completion_tokens": jget(b, "usage", "completion_tokens", default=0),
            "token_ids": jget(b, "token_ids", jget(b, "tokens", default=[])) or []}


def clean(g: Gates, gate: str, res: dict | None) -> bool:
    if not res:
        return g.fail(gate, "generation failed / non-200")
    text = res.get("content", "")
    ct = as_num(res.get("completion_tokens")) or 0
    return g.check(gate, "****" not in text and len(text.strip()) >= FROZEN_SPEC["coherent_min_chars"]
                   and ct >= FROZEN_SPEC["min_completion_tokens"],
                   "chars=%d completion_tokens=%d degen=%s" %
                   (len(text.strip()), int(ct), "****" in text))


def unload(client: RawHttp, timeout: float) -> tuple[bool, float | None, dict | None]:
    resp = client.post("/v1/models/unload")
    ok, _ = poll(lambda: (str(jget(health(client) or {}, "state", default="")) in ("no_model", "unknown"), ""),
                 timeout)
    h = health(client) or {}
    return ok and resp.status == 200, mem_bytes(h), h


def load(client: RawHttp, name: str, timeout: float) -> tuple[bool, dict | None]:
    resp = client.post("/v1/models/load", {"model": name})
    ok, _ = poll(lambda: (str(jget(health(client) or {}, "state", default="")) == "ready", ""), timeout)
    h = health(client) or {}
    return ok and resp.status == 200, h


def identity_ok(h: dict | None, expected: str) -> bool:
    return str(jget(h or {}, "model", default="")) == expected


def main() -> int:
    ap = argparse.ArgumentParser(description="External dual-slot swap verifier (fail-closed).")
    ap.add_argument("--host", default=os.environ.get("XBOX_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("XBOX_PORT", 8080)))
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--load-timeout", type=float, default=180.0)
    ap.add_argument("--model-a", default=SLOT_A_DEFAULT)
    ap.add_argument("--model-b", default=SLOT_B_DEFAULT)
    ap.add_argument("--crash-log", default="")
    args = ap.parse_args()

    g = Gates("DUAL SLOT SWAP / PHASE 3 EXTERNAL VERIFIER")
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
            g.fail("P3-ALL", "console unreachable at %s:%d" % (args.host, args.port))
            return g.report()
        g.check("NET", probe.status == 200, "GET /health status=%d" % probe.status)
        if probe.status != 200:
            g.fail("P3-ALL", "GET /health returned %d" % probe.status)
            return g.report()

        # Empty-process baseline.
        ok, base, _ = unload(client, args.load_timeout)
        g.check("P3-BASELINE", ok and base is not None, "baseline mem=%s" % base)
        base = base or 0.0

        # --- Slot A (first residency) ---
        ok, ha = load(client, args.model_a, args.load_timeout)
        g.check("P3-A1-LOAD", ok and identity_ok(ha, args.model_a),
                "model=%r state=%s" % (jget(ha or {}, "model"), jget(ha or {}, "state")))
        g.check("P3-A1-DISK", as_num(jget(ha or {}, "disk_read_ops")) is not None
                and as_num(jget(ha or {}, "disk_read_ops")) <= FROZEN_SPEC["max_postload_disk_read_ops"],
                "postload disk_read_ops=%s" % jget(ha or {}, "disk_read_ops"))
        a1 = gen(client, PROMPT_A)
        clean(g, "P3-A1-GEN", a1)

        # --- Unload A: residual #1 ---
        ok, after_a, hz = unload(client, args.load_timeout)
        r1 = max(0.0, (after_a or 0.0) - base)
        g.check("P3-UNLOAD-A", ok and as_num(jget(hz or {}, "dxgi_local_bytes")) == 0.0,
                "dxgi after unload=%s" % jget(hz or {}, "dxgi_local_bytes"))
        g.check("P3-RESIDUAL-1", r1 <= FROZEN_SPEC["max_residual_bytes"],
                "%.2f MiB (cap %.2f)" % (r1 / 1048576.0, FROZEN_SPEC["max_residual_bytes"] / 1048576.0))

        # --- Slot B residency ---
        ok, hb = load(client, args.model_b, args.load_timeout)
        g.check("P3-B-LOAD", ok and identity_ok(hb, args.model_b),
                "model=%r state=%s" % (jget(hb or {}, "model"), jget(hb or {}, "state")))
        g.check("P3-B-DISK", as_num(jget(hb or {}, "disk_read_ops")) is not None
                and as_num(jget(hb or {}, "disk_read_ops")) <= FROZEN_SPEC["max_postload_disk_read_ops"],
                "postload disk_read_ops=%s" % jget(hb or {}, "disk_read_ops"))
        bg = gen(client, PROMPT_B)
        clean(g, "P3-B-GEN", bg)

        # --- Unload B: residual #2 ---
        ok, after_b, hz2 = unload(client, args.load_timeout)
        r2 = max(0.0, (after_b or 0.0) - base)
        g.check("P3-UNLOAD-B", ok and as_num(jget(hz2 or {}, "dxgi_local_bytes")) == 0.0,
                "dxgi after unload=%s" % jget(hz2 or {}, "dxgi_local_bytes"))
        g.check("P3-RESIDUAL-2", r2 <= FROZEN_SPEC["max_residual_bytes"],
                "%.2f MiB (cap %.2f)" % (r2 / 1048576.0, FROZEN_SPEC["max_residual_bytes"] / 1048576.0))

        # --- Slot A (final residency) and intactness ---
        ok, ha2 = load(client, args.model_a, args.load_timeout)
        g.check("P3-A2-LOAD", ok and identity_ok(ha2, args.model_a),
                "model=%r state=%s" % (jget(ha2 or {}, "model"), jget(ha2 or {}, "state")))
        a2 = gen(client, PROMPT_A)
        clean(g, "P3-A2-GEN", a2)
        if a1 and a2:
            ta, tb_ = a1.get("token_ids") or [], a2.get("token_ids") or []
            if ta and tb_:
                intact = ta == tb_
            else:
                intact = (a1["content"] == a2["content"]
                          and a1["completion_tokens"] == a2["completion_tokens"])
            g.check("P3-A-INTACT", intact,
                    "A1==A2 (%s)" % ("token ids" if ta and tb_ else "deterministic text"))
        else:
            g.fail("P3-A-INTACT", "missing A generation(s)")

        # Current app crash.log only from the operator-supplied path; no stale text.
        crash_text, crash_src = None, ""
        if args.crash_log:
            if os.path.isfile(args.crash_log):
                crash_text = open(args.crash_log, errors="replace").read()
                crash_src = args.crash_log
            else:
                crash_src = "missing file: %s" % args.crash_log
        if crash_text is None:
            g.fail("P3-CRASH",
                   "no current app crash.log evidence (pass --crash-log); %s" % crash_src)
        else:
            entries = [ln for ln in crash_text.splitlines()
                       if ln.strip() and not ln.strip().startswith("#")]
            g.check("P3-CRASH", len(entries) == 0,
                    "crash entries=%d source=%s" % (len(entries), crash_src))
    except Exception as exc:
        g.fail("EXCEPTION", "%s: %s" % (type(exc).__name__, exc))
    return g.report()


if __name__ == "__main__":
    sys.exit(main())
