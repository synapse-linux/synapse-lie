#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit the four-wave original-format GLM sparse-PV candidate, GPU masked."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
BASE = Path(__file__).with_name("glm53-audit-pv-osplit-codegen.py")
EXPECTED_DELTA = {
    "LIE_GLM53_PV_4WAVE_SPLIT4": ["OFF", "ON"],
    "LIE_GLM53_PV_OSPLIT2": ["ON", "OFF"],
}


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
    spec = importlib.util.spec_from_file_location("glm53_pv_audit", BASE)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    left, right = audit.options(args.control_dir), audit.options(args.candidate_dir)
    delta = {name: [left.get(name, "OFF"), right.get(name, "OFF")]
             for name in sorted(left.keys() | right.keys())
             if left.get(name, "OFF") != right.get(name, "OFF")}
    assert delta == EXPECTED_DELTA, delta
    with TemporaryDirectory(prefix="glm53-pv-4wave-audit-") as folder:
        control = audit.inspect(args.control_dir, Path(folder) / "control")
        candidate = audit.inspect(args.candidate_dir, Path(folder) / "candidate")
    assert control["unaffected_function_sha256"] == candidate["unaffected_function_sha256"]
    assert control["kernel"]["function_sha256"] != candidate["kernel"]["function_sha256"]
    for arm in (control, candidate):
        resources = arm["kernel"]["resources"]
        assert not resources["private_segment_fixed_size"]
        assert not resources["sgpr_spill_count"] and not resources["vgpr_spill_count"]
    assert candidate["kernel"]["resources"]["group_segment_fixed_size"] < (
        control["kernel"]["resources"]["group_segment_fixed_size"])
    source = ROOT / "src/models/glm53/qwen_latent_prefill.hip.cpp"
    report = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-pv-4wave-codegen.v1",
        "scope": "GPU-masked gfx1151 Release object-code audit; no model inference or speed claim.",
        "source_sha256": sha(source),
        "cmake_sha256": sha(ROOT / "cmake/glm53/CMakeLists.txt"),
        "kyojin_reference": "Yamz-Labs/kyojin@9b43d671640f, dsa_triton.py default 32-head/4-warp two-pass PV tile; original LIE GGUF and 64-head value reuse retained",
        "sole_glm_option_delta": delta,
        "arms": {name: {
            "binary_sha256": arm["binary_sha256"],
            "binary_bytes": arm["binary_bytes"],
            "build_id": arm["build_id"],
            "device_image_sha256": arm["device_image_sha256"],
            "kernel": arm["kernel"],
            "unaffected_function_sha256": arm["unaffected_function_sha256"],
        } for name, arm in (("control", control), ("candidate", candidate))},
        "limits": "Compiler register/LDS reports are occupancy clues only. Only a matched original-model PP/TG test can show a gain; no numerical diagnostic is a performance veto.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"control": control["kernel"]["resources"],
                      "candidate": candidate["kernel"]["resources"]}, sort_keys=True))


if __name__ == "__main__":
    main()
