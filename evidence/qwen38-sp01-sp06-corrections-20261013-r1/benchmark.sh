#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
case "${1:-}" in
  baseline) packed=both ;;
  candidate) packed=both ;;
  *) exit 2 ;;
esac
/build/synapse-lie-bench --backend antirez-q2 \
  --model /model/Qwen3.8-Flash-Next-Q2.gguf \
  --tokens /evidence/prompt-8192.ids --context 262144 --chunk 2048 \
  --output-tokens 256 --kv-bits 8 --io-workers 64 --ple-read-ahead on \
  --expert-decode grouped --shared-experts both \
  --packed-gate-up-prefill on --packed-down-prefill on \
  --packed-expert-decode "$packed" \
  --gdn-projection both --qsa-projection both \
  --fp8-prefill-budget-mib 4096 \
  --warmups 1 --repetitions 3 --timeout 1800 \
  --output "/evidence/${1}-all-features-8k.jsonl"
