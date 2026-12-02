#!/usr/bin/env bash
# Off-box, no-network verification of all Phase 2 server-side modules.
set -uo pipefail
cd "$(dirname "$0")"

# Keep artifacts out of the repo (and out of parallel agents' commits).
export BUILD="${BUILD:-/tmp/opencode/server-tests}"

make clean >/dev/null
if ! make all; then
    echo "BUILD FAILED"
    exit 1
fi

status=0
for t in test_http test_gbnf test_openai test_cache test_upload test_chat_bridge; do
    if ! timeout 60 "$BUILD/$t"; then status=1; fi
done
exit "$status"
