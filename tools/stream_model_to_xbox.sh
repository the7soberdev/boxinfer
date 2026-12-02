#!/bin/bash
# Stream the exact Qwythos-9B-v2 Q3_K_S GGUF from Hugging Face to the Xbox in
# resumable 4 MiB chunks. No 4.81 GB file is written to the Linux host.
set -euo pipefail
MODEL_NAME='Qwythos-9B-v2-Q3_K_S.gguf'
MODEL_SIZE=4806242848
CHUNK=$((4 * 1024 * 1024))
URL='https://huggingface.co/bartowski/empero-ai_Qwythos-9B-v2-GGUF/resolve/main/empero-ai_Qwythos-9B-v2-Q3_K_S.gguf'
XBOX="${XBOX_URL:-http://${XBOX_HOST:-127.0.0.1}:8080}"

echo "begin upload $MODEL_NAME ($MODEL_SIZE bytes)"
curl -sS -m 30 -X POST "$XBOX/v1/models/upload?name=$MODEL_NAME&offset=0&size=$MODEL_SIZE"
echo

off=0
while [ "$off" -lt "$MODEL_SIZE" ]; do
  end=$((off + CHUNK - 1))
  if [ "$end" -ge "$MODEL_SIZE" ]; then end=$((MODEL_SIZE - 1)); fi
  want=$((end - off + 1))
  attempt=1
  finish_flag=""
  if [ "$end" -eq "$((MODEL_SIZE - 1))" ]; then finish_flag="&finish=1"; fi
  while [ "$attempt" -le 5 ]; do
    if curl -L --fail -sS -r "${off}-${end}" "$URL" | \
       curl -sS --fail -X POST -H 'Expect:' \
         -H "Content-Length: $want" --data-binary @- \
         "$XBOX/v1/models/upload?offset=$off$finish_flag"; then
      break
    fi
    echo "retry chunk offset=$off attempt=$attempt" >&2
    attempt=$((attempt + 1))
    sleep 2
  done
  if [ "$attempt" -gt 5 ]; then echo "chunk failed at $off" >&2; exit 1; fi
  off=$((off + want))
  if [ $((off / CHUNK % 32)) -eq 0 ]; then echo "uploaded $off / $MODEL_SIZE"; fi
done

echo "upload status"
curl -sS -m 30 "$XBOX/v1/models/upload/status"
echo
