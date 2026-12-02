#!/usr/bin/env bash
# Build and run all local kernel parity mirrors (Linux, no Xbox required).
set -euo pipefail
cd "$(dirname "$0")/../.."

g++ -O2 -std=c++17 -o /tmp/q3k_unpack_test tests/kernels/q3k_unpack_test.cpp
/tmp/q3k_unpack_test

echo

g++ -O2 -std=c++17 -o /tmp/full_kernels_parity_test tests/kernels/full_kernels_parity_test.cpp
/tmp/full_kernels_parity_test
