#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit the isolated original-IQ2 live-tile prefill build pair."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import importlib.util


def load_audit():
    path = Path(__file__).with_name("glm53-audit-q2-wave4-codegen.py")
    spec = importlib.util.spec_from_file_location("glm53_routed_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_id(path):
    result = subprocess.run([str(path), "--build-info"], check=True,
                            capture_output=True, text=True)
    return json.loads(result.stdout)["build_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")

    audit = load_audit()
    before = audit.options(args.control_dir)
    after = audit.options(args.candidate_dir)
    delta = {key: [before.get(key), after.get(key)]
             for key in sorted(before.keys() | after.keys())
             if before.get(key) != after.get(key)}
    if delta != {"LIE_GLM53_IQ2_LIVE_TILES": ["OFF", "ON"]}:
        raise ValueError(f"Unexpected GLM option delta: {delta}")

    live_objects = list((args.candidate_dir /
                         "CMakeFiles/lie_glm53_qwen_routed_live.dir").rglob(
                             "qwen_routed_live.hip.cpp.o"))
    if len(live_objects) != 1:
        raise ValueError(f"Expected one isolated IQ2 object: {live_objects}")
    with TemporaryDirectory(prefix="glm53-iq2-live-") as directory:
        temp = Path(directory)
        control = audit.inspect(args.control_dir, temp / "control")
        candidate = audit.inspect(args.candidate_dir, temp / "candidate")
        stage = temp / "stage/CMakeFiles/lie_glm53_qwen_routed.dir"
        stage.mkdir(parents=True)
        shutil.copyfile(live_objects[0], stage / "qwen_routed.hip.cpp.o")
        live = audit.inspect(temp / "stage", temp / "live")

    old = control.pop("functions")
    new = candidate.pop("functions")
    if old != new:
        raise ValueError("Existing routed device functions changed")
    if len(old) != 17:
        raise ValueError(f"Unexpected existing routed function count: {len(old)}")
    kernels = [(name, item) for name, item in live.pop("functions").items()
               if "RoutedF16GEMMKernel<" in name]
    if len(kernels) != 1 or "WeightType)16, 128, 128, 2, true, false, false, false, 8, false>" not in kernels[0][0]:
        raise ValueError(f"Expected one original IQ2 BM128/BN128 kernel: {kernels}")
    baseline = [(name, item) for name, item in old.items()
                if "WeightType)16, 128, 128, 2, true, false, false, false, 8, false>" in name]
    if len(baseline) != 1:
        raise ValueError(f"Expected one baseline IQ2 kernel: {baseline}")
    if kernels[0][1]["resources"]["vgpr_spill_count"] or kernels[0][1]["resources"]["sgpr_spill_count"]:
        raise ValueError("Isolated IQ2 kernel spilled registers")

    result = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-iq2-live-codegen.v1",
        "scope": "Local GPU-masked gfx1151 Release compilation, not model inference",
        "cmake_option_delta": delta,
        "control": control,
        "candidate": candidate,
        "existing_routed_device_functions_unchanged": len(old),
        "baseline_kernel": {"name": baseline[0][0], **baseline[0][1]},
        "live_object": live,
        "live_kernel": {"name": kernels[0][0], **kernels[0][1]},
        "control_bench_sha256": file_sha(args.control_dir / "synapse-lie-bench"),
        "candidate_bench_sha256": file_sha(args.candidate_dir / "synapse-lie-bench"),
        "control_build_id": build_id(args.control_dir / "synapse-lie-bench"),
        "candidate_build_id": build_id(args.candidate_dir / "synapse-lie-bench"),
        "limitations": "Static resources and code identity do not establish latency or numerical accuracy."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
