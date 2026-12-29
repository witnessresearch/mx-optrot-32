#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=== 1. Compiling C++20 AVX-512 Fused MXFP4 Kernel & Verifier ==="
g++ -O3 -std=c++20 -march=native -shared -fPIC bench_avx512.cpp -o libmxfp4_avx512.so
g++ -O3 -std=c++20 -march=native -DBUILD_BENCH_MAIN bench_avx512.cpp -o bench_avx512

echo "=== 2. Running 1,000,000-Block Bit-Exact OCP MXFP4 v1.0 Compliance Verification ==="
./bench_avx512

echo "=== 3. Running Backward-Pass Stochastic Rounding Verification ==="
python3 eval_suite.py --model_dir . --data_dir . --mode sr_only

echo "=== 4. Verifying SHA-256 Checksums ==="
sha256sum -c SHA256SUMS.txt

echo "=== All verification checks passed! ==="
