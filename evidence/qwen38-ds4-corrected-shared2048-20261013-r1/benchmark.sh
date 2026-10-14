#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
for arm in control candidate; do
  if [[ "$arm" == control ]]; then exe=/build/synapse-lie-bench; else exe=/control/synapse-lie-bench; fi
  "$exe" --backend antirez-q2 \
    --model /model/Qwen3.8-Flash-Next-Q2.gguf \
    --tokens /evidence/prompt-2048.ids --context 262144 --chunk 2048 \
    --output-tokens 256 --kv-bits 8 --io-workers 64 --ple-read-ahead on \
    --expert-decode grouped --shared-experts both \
    --packed-gate-up-prefill on --packed-down-prefill on \
    --packed-expert-decode both --packed-dense-decode on \
    --gdn-projection both --qsa-projection both \
    --fp8-prefill-budget-mib 4096 \
    --warmups 1 --repetitions 3 --timeout 1800 \
    --output "/evidence/${arm}-all-features-2k.jsonl"
done
