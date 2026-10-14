#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
arm="$1"
[[ "$arm" == raw || "$arm" == packed ]] || exit 2
NSYS=$(command -v nsys || true)
if [[ -z "$NSYS" ]]; then
  for p in /opt/nvidia/nsight-systems/*/bin/nsys /opt/nvidia/nsight-systems/*/target-linux-sbsa-armv8/nsys; do
    if [[ -x "$p" ]]; then NSYS="$p"; break; fi
  done
fi
[[ -n "$NSYS" ]] || exit 127
packed_option=()
if [[ "$arm" == packed ]]; then packed_option=(--packed-gate-up-prefill on); fi
"$NSYS" profile --trace=cuda-sw --sample=none --cpuctxsw=none --cuda-graph-trace=node:host-only --stats=false --force-overwrite=false --output "/evidence/profile-$arm" \
  /build/synapse-lie-bench --backend antirez-q2 --model /model/Qwen3.8-Flash-Next-Q2.gguf \
  --tokens /evidence/prompt-8192.ids --context 262144 --chunk 2048 --output-tokens 1 \
  --kv-bits 0 --io-workers 4 --ple-read-ahead on --warmups 0 --repetitions 1 \
  --memory-budget-mib 90000 --host-budget-mib 90000 --timeout 900 \
  "${packed_option[@]}" --output "/evidence/profile-$arm.jsonl"
"$NSYS" export --type sqlite --output "/evidence/profile-$arm.sqlite" "/evidence/profile-$arm.nsys-rep"
