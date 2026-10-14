#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE='-O3 -DNDEBUG -g' \
  -DLIE_DS4_NATIVE_PREFILL_CANDIDATE=ON -DLIE_DS4_PACKED_Q8_CANDIDATE=OFF -DLIE_DS4_SHARED_Q8_VECTOR_CANDIDATE=ON -DLIE_Q8_SOURCE_TILE_CANDIDATE=ON -DBUILD_TESTING=OFF -DLIE_QWEN4EXP_GPU_TESTS=ON \
  -DLIE_TARGET_PLATFORM=dgx-spark -DLIE_CORE_ONLY=ON \
  -DLIE_CUDA_KERNELS=ON -DLIE_GUFO_RUNTIME=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DLIE_BUILD_ID=qwen38-ds4-native-decode-20261013-r2
cmake --build /build --target synapse-lie-bench test-qwen4exp-q8-dense test-qwen4exp-ds4-q8-decode -j2
