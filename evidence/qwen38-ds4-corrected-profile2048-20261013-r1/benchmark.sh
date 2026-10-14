#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
NSYS=$(command -v nsys || true)
if [[ -z "$NSYS" ]]; then
  for p in /opt/nvidia/nsight-systems/*/bin/nsys /opt/nvidia/nsight-systems/*/target-linux-sbsa-armv8/nsys; do
    if [[ -x "$p" ]]; then NSYS="$p"; break; fi
  done
fi
[[ -n "$NSYS" ]] || exit 127
for arm in candidate; do
  if [[ "$arm" == control ]]; then exe=/control/synapse-lie-bench; else exe=/build/synapse-lie-bench; fi
"$NSYS" profile --trace=cuda-sw --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node:host-only --stats=false --force-overwrite=false \
  --output "/evidence/${arm}" \
  "$exe" --backend antirez-q2 \
  --model /model/Qwen3.8-Flash-Next-Q2.gguf \
  --tokens /evidence/prompt-2048.ids --context 262144 --chunk 2048 \
  --output-tokens 256 --kv-bits 8 --io-workers 64 --ple-read-ahead on \
  --expert-decode grouped --shared-experts both \
  --packed-gate-up-prefill on --packed-down-prefill on \
  --packed-expert-decode both --packed-dense-decode on \
  --gdn-projection both --qsa-projection both \
  --fp8-prefill-budget-mib 4096 --warmups 0 --repetitions 1 \
  --timeout 600 --output "/evidence/${arm}-all-features-2k.jsonl"
"$NSYS" export --type sqlite --output "/evidence/${arm}.sqlite" "/evidence/${arm}.nsys-rep"
done
