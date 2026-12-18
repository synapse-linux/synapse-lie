#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify Q4 HTTP tasks against the native timed device image and sealed inputs."""
import argparse
import json
from pathlib import Path

import c1_ar_key_quality as quality
import c1_q4_key_target as timing
from report import read

PLAN = "400490870e45a8ac7d708a7fdf5e0ef02be62e008dbec70db25237c463887016"


def report(evidence):
    root = evidence / "g01-q4-ar-key-quality-20261217-r1"
    base = evidence / timing.LABEL
    prior = timing.report(evidence)
    return quality.replay(evidence, root, PLAN, prior, "q4", (base / "remote/bench").read_bytes(),
                          read(base / "proof.json")["sha256"]["server"],
                          backing=read(base / "plan.json")["storage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
