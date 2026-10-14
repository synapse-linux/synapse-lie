#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit host-only exact-shape Q8 BK4 BN64 dispatch against saved HIP code."""

import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "tools/glm53-audit-q8-bk4-wave24-codegen.py"
SPEC = importlib.util.spec_from_file_location("glm53_q8_codegen", HELPER)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    a, b = AUDIT.options(args.control_dir), AUDIT.options(args.candidate_dir)
    delta = {key: [a.get(key, "OFF"), b.get(key, "OFF")]
             for key in sorted(a.keys() | b.keys())
             if a.get(key, "OFF") != b.get(key, "OFF")}
    if delta != {"LIE_GLM53_Q8_BK4_BN64": ["OFF", "ON"]}:
        raise ValueError(f"Unexpected GLM option delta: {delta}")
    with TemporaryDirectory(prefix="glm53-q8-bk4-bn64-") as directory:
        temp = Path(directory)
        control_bn128 = AUDIT.inspect(args.control_dir, temp / "control128",
                                      "W8A8BlockedWmmaGEMMKernel<128, 128, 4, 4, 2")
        control_bn64 = AUDIT.inspect(args.control_dir, temp / "control64",
                                     "W8A8BlockedWmmaGEMMKernel<128, 64, 4, 4, 2")
        candidate_bn64 = AUDIT.inspect(args.candidate_dir, temp / "candidate64",
                                       "W8A8BlockedWmmaGEMMKernel<128, 64, 4, 4, 2")
    if control_bn64["kernel"]["function_sha256"] != candidate_bn64["kernel"]["function_sha256"]:
        raise ValueError("BN64 device body changed across dispatch-only comparison")
    result = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-q8-bk4-bn64-codegen.v1",
              "scope": "GPU-masked Release -O3 local build; original-Q8 BK4 BN64 dispatch only, no model run.",
              "cmake_option_delta": delta, "control_bn128": control_bn128,
              "control_bn64": control_bn64, "candidate_bn64": candidate_bn64,
              "bn64_device_body_byte_identical_between_builds": True,
              "limitations": "BN64 doubles token-grid CTAs for the same input and may duplicate weight loads. Static resources cannot establish end-to-end prefill gain."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
