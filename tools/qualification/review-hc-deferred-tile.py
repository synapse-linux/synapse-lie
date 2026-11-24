# SPDX-License-Identifier: MIT
"""Exact tile128 ABI/schema; full arrays and FP64 use the retained HC reader."""
from pathlib import Path
import json
import sys
import traceback
import importlib.util

spec = importlib.util.spec_from_file_location(
    "retained_deferred_HC_reader", Path(__file__).with_name("review-hc-deferred-surface.py"))
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)


def graph_record(row):
    return shared.graph_record(row, tile128=True)


def graph_join(rows):
    return shared.graph_join(rows, tile128=True)


def check(root, expected_plan_sha):
    return shared.check(root, expected_plan_sha, tile128=True)


if __name__ == "__main__":
    shared.need(len(sys.argv) == 3, "Expected run directory and exact plan SHA")
    try:
        result = check(sys.argv[1], sys.argv[2])
    except BaseException as error:
        result = dict(passed=False, error=repr(error), traceback=traceback.format_exc())
    Path(sys.argv[1], "independent-review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    raise SystemExit(0 if result["passed"] else 1)
