#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
/build/synapse-lie-bench --backend antirez-q2 \
  --model /model/Qwen3.8-Flash-Next-Q2.gguf \
  --tokens /evidence/prompt-8192.ids --context 262144 --chunk 2048 \
  --output-tokens 8 --kv-bits 0 --io-workers 4 --ple-read-ahead on \
  --warmups 0 --repetitions 1 --memory-budget-mib 90000 \
  --host-budget-mib 90000 --timeout 900 --packed-gate-up-prefill on \
  --output /evidence/packed-8k.jsonl
