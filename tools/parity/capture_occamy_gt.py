#!/usr/bin/env python3
"""Capture exact llama.cpp --mmap step-0 parity fixture for occamy-1.0."""
from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys

LOGIT_RE = re.compile(r"logits?\s*\[\s*\d+\s*,\s*(\d+)\s*\]\s*=\s*([-+0-9.eE]+)")

PROMPTS = [
    "The capital of France is",
    "<|im_start|>user\nSay hello in one sentence.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nWrite a short paragraph about the ocean at dawn.<|im_end|>\n<|im_start|>assistant\n",
]


def capture(binary: str, gguf: str, prompt: str, vocab_size: int = 248320) -> dict:
    p = subprocess.run([binary, gguf, prompt], capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        raise RuntimeError(f"llama_step0 exit {p.returncode}: {p.stderr[-600:]}")
    logits = [0.0] * vocab_size
    count = 0
    for m in LOGIT_RE.finditer(p.stdout):
        idx = int(m.group(1))
        if 0 <= idx < vocab_size:
            logits[idx] = float(m.group(2))
            count += 1
    if count < vocab_size // 2:
        raise RuntimeError(f"incomplete logits ({count}/{vocab_size})")
    m_ids = re.search(r"TOKEN_IDS(.*)", p.stderr)
    if not m_ids:
        raise RuntimeError("missing TOKEN_IDS in stderr")
    ids = [int(x) for x in m_ids.group(1).split()]
    order = sorted(range(vocab_size), key=lambda i: -logits[i])
    return {
        "token_ids": ids,
        "logits": logits,
        "top5": [{"id": i, "logit": logits[i]} for i in order[:5]],
        "top20": [{"id": i, "logit": logits[i]} for i in order[:20]],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-step0", default="/tmp/opencode/parity/llama_step0")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", default="tools/parity/ground_truth_b.json")
    ap.add_argument("--vocab", type=int, default=248320)
    args = ap.parse_args()

    out = {
        "status": "measured",
        "model": "bartowski/Accio-Lab_occamy-1.0-GGUF Q3_K_M",
        "step": 0,
        "runtime": "llama.cpp b10964; --mmap --no-mlock -c 64 -n 1, greedy, seed 0",
        "collected": datetime.date.today().isoformat(),
        "prompts": {},
        "tokenizer_ground_truth": {},
    }
    for pr in PROMPTS:
        rec = capture(args.llama_step0, args.gguf, pr, args.vocab)
        out["prompts"][pr] = rec
        out["tokenizer_ground_truth"][pr] = rec["token_ids"]
        print(
            f"prompt={pr[:36]!r} n_tok={len(rec['token_ids'])} "
            f"top1={rec['top5'][0]['id']} ({rec['top5'][0]['logit']:.4f})",
            file=sys.stderr,
            flush=True,
        )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
