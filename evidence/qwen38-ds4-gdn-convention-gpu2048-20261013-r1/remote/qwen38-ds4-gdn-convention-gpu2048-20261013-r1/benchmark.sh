#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
for case in 0 1 2 3; do
 for arm in candidate; do
  if [[ "$arm" == control ]]; then exe=/control/synapse-lie-bench; else exe=/build/synapse-lie-bench; fi
  "$exe" --backend antirez-q2 --model /model/Qwen3.8-Flash-Next-Q2.gguf \
    --tokens "/evidence/case-${case}.ids" --context 262144 --chunk 2048 \
    --output-tokens 512 --kv-bits 8 --io-workers 64 --ple-read-ahead on \
    --expert-decode grouped --shared-experts both \
    --packed-gate-up-prefill on --packed-down-prefill on \
    --packed-expert-decode both --packed-dense-decode on \
    --gdn-projection both --qsa-projection both --fp8-prefill-budget-mib 4096 \
    --warmups 0 --repetitions 1 --timeout 600 \
    --output "/evidence/${arm}-case-${case}.jsonl"
 done
done
