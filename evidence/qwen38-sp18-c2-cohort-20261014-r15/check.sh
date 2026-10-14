#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLIE_DS4_NATIVE_PREFILL_CANDIDATE=ON \
  -DLIE_DS4_PACKED_Q8_CANDIDATE=OFF \
  -DLIE_DS4_SHARED_Q8_VECTOR_CANDIDATE=ON \
  -DLIE_Q8_SOURCE_TILE_CANDIDATE=OFF \
  -DLIE_Q8_NATIVE_PAIR_CANDIDATE=OFF \
  -DLIE_DS4_IQ2_EXPANDED_CANDIDATE=OFF \
  -DBUILD_TESTING=OFF -DLIE_QWEN4EXP_GPU_TESTS=OFF \
  -DLIE_TARGET_PLATFORM=dgx-spark -DLIE_CORE_ONLY=OFF \
  -DLIE_CUDA_KERNELS=ON -DLIE_GUFO_RUNTIME=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DLIE_BUILD_ID=qwen38-sp18-c2-cohort-20261014-r15
cmake --build /build --target synapse-lie-bench -j2
/build/synapse-lie-bench --model /model.gguf \
  --prompt-file /evidence/corpus.txt --output /evidence/c2-walk.jsonl \
  --ctx-start 2048 --ctx-max 2048 --ctx-alloc 8192 \
  --gen-tokens 32 --concurrency 2 --prefill-chunk 2048 \
  --warmups 0 --repetitions 1
sha256sum /src/src/cuda_qwen4exp_executor.c /src/src/cuda_qwen4exp_runtime.c \
  /src/include/lie/cuda_qwen4exp_runtime.h /build/synapse-lie-bench \
  /evidence/corpus.txt > /evidence/sha256sums.txt
