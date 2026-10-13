#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
/build/test-qwen4exp-q8-dense > /evidence/dense-numeric.jsonl
