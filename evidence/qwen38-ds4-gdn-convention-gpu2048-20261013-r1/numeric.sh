#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
/build/test-cuda-gdn --gguf-tiled > /evidence/gguf-numeric.jsonl
/build/test-cuda-gdn > /evidence/tensorfold-numeric.jsonl
