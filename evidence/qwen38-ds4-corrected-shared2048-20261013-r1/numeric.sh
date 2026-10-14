#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
/build/test-qwen4exp-ds4-moe-decode --correctness-only > /evidence/shared-numeric.jsonl
