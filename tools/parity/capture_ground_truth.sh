#!/usr/bin/env bash
# Capture step-0 top-5 logits from llama.cpp for the exact Qwythos GGUF.
# Usage: GGUF=/path/model.gguf LLAMA_CLI=/path/llama-cli ./capture_ground_truth.sh
# Writes ground_truth.json. DO NOT edit ground_truth.json by hand.
set -euo pipefail
GGUF="${GGUF:-/models/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf}"
LLAMA_CLI="${LLAMA_CLI:-/tmp/llama.cpp/build/bin/llama-cli}"
PROMPT='<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n'
OUT="$(dirname "$0")/ground_truth.json"

if [[ ! -f "$GGUF" ]]; then echo "GGUF not found: $GGUF" >&2; exit 2; fi
if [[ ! -x "$LLAMA_CLI" ]]; then echo "llama-cli not found: $LLAMA_CLI" >&2; exit 2; fi
FREE_KB=$(df -k "$(dirname "$GGUF")" | tail -1 | awk '{print $4}')
if (( FREE_KB < 2*1024*1024 )); then echo "Refusing: <2 GiB free for scratch" >&2; exit 2; fi

"$LLAMA_CLI" -m "$GGUF" -p "$PROMPT" --no-warmup -n 1 --logits-all -c 512 --seed 0 \
  > /tmp/xllm-tests/llama_step0.txt 2>&1

python3 - "$OUT" <<'PY'
import json,re,sys
txt=open('/tmp/xllm-tests/llama_step0.txt',errors='replace').read()
# llama-cli prints "logits[0, n] = ..." or a top-K table when --logits-all is on.
rows=[]
for m in re.finditer(r'(?:logits).*?\[\s*0\s*,\s*(\d+)\s*\]\s*=\s*([-+0-9.eE]+)', txt):
    rows.append((int(m.group(1)),float(m.group(2))))
if not rows:
    for m in re.finditer(r'item\s+(\d+).*?logit\s*=\s*([-+0-9.eE]+)', txt):
        rows.append((int(m.group(1)),float(m.group(2))))
rows=sorted(rows,key=lambda r:-r[1])[:5]
out={
 "status":"measured" if rows else "parse_failed",
 "model":"bartowski/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf",
 "prompt":"<|im_start|>user\\nHello<|im_end|>\\n<|im_start|>assistant\\n<think>\\n",
 "step":0,"top5":[{"id":i,"logit":v} for i,v in rows],
 "raw":"/tmp/xllm-tests/llama_step0.txt"
}
json.dump(out,open(sys.argv[1],'w'),indent=2)
print("wrote",sys.argv[1],"top5:",rows[:5])
PY
