#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check opt-in MTP burst timing against the CPU executor contract fixture."""

import json
import os
from pathlib import Path
import subprocess
import sys


FIELDS = ("draft_begin_ns", "draft_ns", "verify_ns", "match_ns",
          "commit_ns", "correction_ns", "reconcile_ns", "publish_ns")


def run(binary, trace):
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0"
    env["UBSAN_OPTIONS"] = "halt_on_error=1"
    if trace:
        env["LIE_GLM53_MTP_BURST_TRACE"] = "1"
    else:
        env.pop("LIE_GLM53_MTP_BURST_TRACE", None)
    result = subprocess.run([str(binary)], capture_output=True, text=True,
                            env=env, check=True)
    if ("CPU GLM executor ABI fixture:" not in result.stdout or
            "checks pass" not in result.stdout):
        raise ValueError("CPU executor fixture did not finish")
    return result.stderr


def main():
    binary = Path(sys.argv[1]).resolve()
    if "glm53_mtp_burst" in run(binary, False):
        raise ValueError("MTP timing emitted without the opt-in flag")
    lines = run(binary, True).splitlines()
    rows = [json.loads(line) for line in lines]
    if len(rows) != 4 or any(row["event"] != "glm53_mtp_burst_timing"
                             for row in rows):
        raise ValueError("Expected four successful mock MTP burst records")
    if not any(row["drafted"] == 0 for row in rows):
        raise ValueError("One-row MTP fallback was not exercised")
    for row in rows:
        if (row["position"] != 3 or row["limit"] not in (1, 4) or
                row["accepted"] > row["drafted"] or
                row["emitted"] > row["accepted"] + 1 or
                any(type(row[field]) is not int or row[field] < 0
                    for field in FIELDS) or
                sum(row[field] for field in FIELDS) != row["total_ns"]):
            raise ValueError(f"Invalid MTP timing or token accounting: {row}")
    print("MTP burst trace: opt-in, additive timing and mock token accounting pass")


if __name__ == "__main__":
    main()
