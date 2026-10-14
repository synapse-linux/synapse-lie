#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
if [[ $# != 1 ]]; then
  echo 'Usage: build-glm53-q8-rocblas-scan.sh OUTPUT' >&2
  exit 2
fi
source_dir=$(cd "$(dirname "$0")/.." && pwd)
HSA_VISIBLE_DEVICES=-1 /opt/rocm/bin/hipcc --offload-arch=gfx1151 \
  -O3 -std=c++17 -Wno-deprecated-declarations \
  "$source_dir/tools/glm53-q8-rocblas-scan.hip.cpp" -o "$1" \
  -lrocblas -lhipblas
