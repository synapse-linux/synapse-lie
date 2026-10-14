#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
test "$(sha256sum /build/synapse-lie-bench | cut -d' ' -f1)" = 9af06bac4b6bdbf5c2c2bc275f0fd4983f3180297f39c260d2f41c1c5ee2eedd
/build/synapse-lie-bench --model /model.gguf \
  --prompt-file /evidence/corpus.txt --output /evidence/long-walk.jsonl \
  --ctx-start 8192 --ctx-max 262015 --step-mul 2 \
  --ctx-alloc 262144 --gen-tokens 128 --concurrency 1 \
  --prefill-chunk 2048 --warmups 0 --repetitions 1 \
  --csv /evidence/long.csv --graphs /evidence/long-plots
sha256sum /build/synapse-lie-bench /evidence/corpus.txt /evidence/long-walk.jsonl \
  /evidence/long.csv > /evidence/sha256sums.txt
