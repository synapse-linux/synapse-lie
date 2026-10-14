#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit the isolated original-IQ2 routed LDS-table prefill build pair."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "tools/glm53-audit-q2-wave4-codegen.py"
TARGET = "RoutedF16GEMMKernel<(glm53_qwen_routed::WeightType)16, 128, 128, 2, true, false, false, false, 8>("


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    spec = importlib.util.spec_from_file_location("routed_isa_audit", AUDIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    option_delta = {
        key: [module.options(args.control_dir).get(key, "OFF"),
              module.options(args.candidate_dir).get(key, "OFF")]
        for key in set(module.options(args.control_dir)) | set(module.options(args.candidate_dir))
        if module.options(args.control_dir).get(key, "OFF") !=
           module.options(args.candidate_dir).get(key, "OFF")
    }
    expected = {"LIE_GLM53_IQ2_LDS_TABLE": ["OFF", "ON"]}
    if option_delta != expected:
        raise ValueError(f"Expected one isolated option: {option_delta}")
    with TemporaryDirectory(prefix="glm53-iq2-lds-isa-") as directory:
        temp = Path(directory)
        controls = module.inspect(args.control_dir, temp / "control")
        candidates = module.inspect(args.candidate_dir, temp / "candidate")
    before, after = controls["functions"], candidates["functions"]
    if before.keys() != after.keys():
        raise ValueError("Device symbol sets changed")
    changed = [name for name in before if before[name]["body_sha256"] !=
               after[name]["body_sha256"]]
    if len(changed) != 1 or TARGET not in changed[0]:
        raise ValueError(f"Unexpected changed device symbols: {changed}")

    pair = {}
    for label, build, audit in (("control", args.control_dir, controls),
                                ("candidate", args.candidate_dir, candidates)):
        binary = build / "synapse-lie-bench"
        env = os.environ | {key: "-1" for key in
                            ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
        info = json.loads(subprocess.run([str(binary), "--build-info"],
                                         check=True, capture_output=True,
                                         text=True, env=env).stdout)
        pair[label] = {
            "path": str(binary), "sha256": sha(binary), "bytes": binary.stat().st_size,
            "build_id": info["build_id"], "object_sha256": audit["object_sha256"],
            "target": audit["functions"][changed[0]],
        }
    pair.update({"sole_option_delta": option_delta,
                 "different_device_symbol_count": len(changed),
                 "non_target_device_symbol_count": 0,
                 "device_symbol_count": len(before)})
    result = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-iq2-lds-table-codegen.v1",
              "method": "GPU-masked gfx1151 Release object ISA and build-identity comparison",
              "target_demangled": changed[0], "pair": pair,
              "performance_run_performed": False,
              "interpretation": "Only original-IQ2 paired BM128/BN128 prefill changes; ISA counts and resources are not a speed measurement."}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
