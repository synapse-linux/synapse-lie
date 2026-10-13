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
"$NSYS" profile --trace=cuda-sw --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node:host-only --stats=false --force-overwrite=false \
  --output /evidence/fixture /build/test-qwen4exp-q2-grouped
"$NSYS" export --type sqlite --output /evidence/fixture.sqlite /evidence/fixture.nsys-rep
