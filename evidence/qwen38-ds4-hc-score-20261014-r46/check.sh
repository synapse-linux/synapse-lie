#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
for arm in control candidate; do
 if [[ "$arm" == control ]]; then mask=0; else mask=1; fi
cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLIE_Q8_PAIRED_STAGE_CANDIDATE=OFF -DLIE_DS4_HC_Q8_PHASE_MASK="$mask" \
 -DLIE_DS4_NATIVE_PREFILL_CANDIDATE=ON -DLIE_DS4_PACKED_Q8_CANDIDATE=OFF \
 -DLIE_DS4_SHARED_Q8_VECTOR_CANDIDATE=ON -DLIE_Q8_SOURCE_TILE_CANDIDATE=OFF \
 -DLIE_Q8_NATIVE_PAIR_CANDIDATE=OFF -DLIE_DS4_IQ2_EXPANDED_CANDIDATE=OFF \
 -DLIE_DS4_GDN_SCAN_CANDIDATE=OFF -DLIE_DS4_GDN_DECODE_CANDIDATE=ON -DLIE_DS4_CUBLAS_PREFILL_CANDIDATE=OFF -DLIE_DS4_HC_WRITEBACK_CANDIDATE=1 \
 -DBUILD_TESTING=ON -DLIE_QWEN4EXP_GPU_TESTS=OFF -DLIE_TARGET_PLATFORM=dgx-spark \
 -DLIE_CORE_ONLY=OFF -DLIE_CUDA_KERNELS=ON -DLIE_GUFO_RUNTIME=OFF \
 -DLIE_GUFO_HEADER_CHECK=OFF -DLIE_TENSORFOLD_PATH=OFF -DLIE_XGRAMMAR=OFF \
 -DLIE_UNICODE_ICU=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
 -DCMAKE_CUDA_ARCHITECTURES=121 -DLIE_BUILD_ID=qwen38-ds4-loan-diagnostic-20261014-r23
cmake --build /build -j2 --target synapse-lie-bench
cp /build/synapse-lie-bench /evidence/${arm}-bench
cp /build/CMakeCache.txt /evidence/${arm}-CMakeCache.txt
sha256sum /evidence/${arm}-bench >> /evidence/binaries.sha256
for case in 0 1 2; do
 /evidence/${arm}-bench --suite score --model /model.gguf --prompt-ids /evidence/case-${case}.ids \
  --output /evidence/${arm}-case-${case}.jsonl --pp 2048 --tg 512 --ctx-alloc 4096 --prefill-chunk 2048
done
done
