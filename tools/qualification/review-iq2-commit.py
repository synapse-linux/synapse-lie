#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reuse the complete-array/FP64 checker for the distinct IQ2 commit fixture."""
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "iq2_full_array_review", Path(__file__).with_name("review-iq2-halfwave.py"))
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)

if __name__ == "__main__":
    root = Path(sys.argv[1])
    expected = sys.argv[2]
    result = dict(passed=False, plan_sha256=expected, model_inference=False,
                  quality_assessed=False, performance_assessed=True)
    try:
        result.update(shared.check(root, expected, schema="synapse-lie.iq2-direct-commit.v1"),
                      passed=True)
    except Exception as error:
        result["error"] = repr(error)
    (root / "independent-review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    raise SystemExit(0 if result["passed"] else 1)
