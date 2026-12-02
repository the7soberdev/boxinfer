#!/usr/bin/env python3
"""Build tools/parity/ground_truth.json from exact llama.cpp step-0 logits.

Usage:
  python3 tools/parity/build_ground_truth.py \
      --llama-step0 /tmp/opencode/parity/llama_step0 \
      --gguf /tmp/opencode/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf \
      --out tools/parity/ground_truth.json

Only --mmap --no-mlock -c 64 semantics are used by llama_step0.cpp.
"""
import argparse, json, re, subprocess, sys, datetime

PROMPTS = [
    "The capital of France is",
    "<|im_start|>user\nSay hello in one sentence.<|im_end|>\n<|im_start|>assistant\n",
]
# Verified by llama_step0.cpp (llama_tokenize, add_special=false) AND by
# tools/parity/dump_prompt_ids.cpp against this GGUF's own tokenizer.ggml.*
# metadata. This GGUF has no BOS token.
TOKEN_IDS = {
    PROMPTS[0]: [760, 6511, 314, 9338, 369],
    PROMPTS[1]: [248045, 846, 198, 44240, 23066, 303, 799, 11316, 13, 248046,
                 198, 248045, 74455, 198],
}
LOGIT_RE = re.compile(r"logits?\s*\[\s*\d+\s*,\s*(\d+)\s*\]\s*=\s*([-+0-9.eE]+)")


def capture(binary: str, gguf: str, prompt: str):
    p = subprocess.run([binary, gguf, prompt], capture_output=True, text=True, timeout=900)
    if p.returncode != 0:
        raise RuntimeError("llama_step0 exit %d: %s" % (p.returncode, p.stderr[-400:]))
    logits = [0.0] * 248320
    for m in LOGIT_RE.finditer(p.stdout):
        logits[int(m.group(1))] = float(m.group(2))
    ids = [int(x) for x in re.search(r"TOKEN_IDS(.*)", p.stderr).group(1).split()]
    if ids != TOKEN_IDS[prompt]:
        raise RuntimeError("tokenizer mismatch: llama=%s ours=%s" % (ids, TOKEN_IDS[prompt]))
    order = sorted(range(len(logits)), key=lambda i: -logits[i])
    return {
        "token_ids": ids,
        "logits": logits,
        "top5": [{"id": i, "logit": logits[i]} for i in order[:5]],
        "top20": [{"id": i, "logit": logits[i]} for i in order[:20]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-step0", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", default="tools/parity/ground_truth.json")
    ap.add_argument("--commit", default="")
    a = ap.parse_args()

    out = {
        "status": "verified",
        "model": "bartowski/empero-ai_Qwythos-9B-v2-GGUF Q3_K_S (4,806,242,848 B)",
        "step": 0,
        "runtime": "llama.cpp b10964 (commit %s); --mmap --no-mlock -c 64 -n 1, greedy, seed 0" % a.commit,
        "collected": datetime.date.today().isoformat(),
        "prompts": {},
        "tokenizer_ground_truth": {
            "source": "GGUF metadata tokenizer.ggml.* (byte-level BPE), no BOS token",
            PROMPTS[0]: TOKEN_IDS[PROMPTS[0]],
            PROMPTS[1]: TOKEN_IDS[PROMPTS[1]],
        },
    }
    for p in PROMPTS:
        out["prompts"][p] = capture(a.llama_step0, a.gguf, p)
        top = out["prompts"][p]["top5"]
        print("top5 ids:", [x["id"] for x in top], file=sys.stderr)
    with open(a.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
