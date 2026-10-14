#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
/build/test-qwen4exp-q8-dense > /evidence/dense-numeric.jsonl
/build/test-qwen4exp-ds4-q8-decode --packed-source > /evidence/ds4-packed-numeric.jsonl
