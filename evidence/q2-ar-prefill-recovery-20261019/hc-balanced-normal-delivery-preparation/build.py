# SPDX-License-Identifier: MIT
"""Build isolated prospective host delivery; never apply it or access a GPU."""
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
attempt = sys.argv[1]
assert attempt.startswith("attempt") and attempt[7:].isdigit()
OUT = HOME / attempt
OUT.mkdir(exist_ok=False)
BUILD = ROOT / ("build/q2-hc-balanced-delivery-prospective-" + attempt)
PROSPECTIVE = BUILD / "prospective"
parent_path = HOME.parent / "r568-hc-moe-balanced-model-preparation/build-receipt.json"
parent = json.loads(parent_path.read_bytes())
unchanged = {path: parent["source_sha256"][path] for path in (
    "src/models/qwen_hc.c", "include/lie/qwen_hc_moe_next.h",
    "kernels/hip/qwen_flash/hc_moe_balanced.hpp", "kernels/hip/qwen_flash/hc_moe_half_body.inc",
    "kernels/hip/qwen_flash/hc_moe_balanced_map.h", "kernels/hip/qwen_flash/hc_moe_balanced_prepare.inc")}
assert all(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
           for path, expected in unchanged.items())
commands = [
    ("prepare", [sys.executable, "-B", "tools/qualification/prepare-hc-balanced-delivery.py", str(PROSPECTIVE)]),
    ("configure", ["cmake", "-S", "tools/qualification/hc_balanced_delivery", "-B", str(BUILD),
                   "-DLIE_PROSPECTIVE=" + str(PROSPECTIVE), "-DCMAKE_BUILD_TYPE=Debug",
                   "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"]),
    ("build", ["cmake", "--build", str(BUILD), "--parallel", "2"]),
    ("CTest", ["ctest", "--test-dir", str(BUILD), "--output-on-failure", "--timeout", "120", "-j", "1"]),
    ("patch-check", ["git", "apply", "--check", str(PROSPECTIVE / "prospective.patch")]),
]
records = []
for label, command in commands:
    with (OUT / (label + ".log")).open("xb") as output:
        code = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT).returncode
    records.append(dict(label=label, argv=command, cwd=str(ROOT), actual_exit_code=code))
    (OUT / "commands.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records[-1]), flush=True)
    if code:
        raise SystemExit(code)
proof = json.loads((PROSPECTIVE / "source-proof.json").read_bytes())
for path, expected in proof["original_sha256"].items():
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
assert all(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
           for path, expected in unchanged.items())
logs = {}
for label, _ in commands:
    data = (OUT / (label + ".log")).read_bytes()
    logs[label] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                       base64=base64.b64encode(data).decode())
(OUT / "logs.raw.json").write_text(json.dumps(logs, indent=2) + "\n")
for leaf in ["source-proof.json", "prospective-sources.raw.json"]:
    (OUT / leaf).write_bytes((PROSPECTIVE / leaf).read_bytes())
conflicts = json.loads((BUILD / "conflicts.json").read_bytes())
assert len(conflicts) == 3 and all(item["passed"] for item in conflicts)
(OUT / "conflicts.json").write_bytes((BUILD / "conflicts.json").read_bytes())
ctest_log = (OUT / "CTest.log").read_text()
assert re.search(r"100% tests passed(?:,\s*0 tests failed)?\s+out of 32\b", ctest_log)
record = dict(passed=True, GPU_used=False, model_inference=False,
              canonical_source_changed=False, normal_default_changed=False, patch_applied=False,
              state="PROSPECTIVE_NORMAL_ENTRY_HOST_QUALIFIED_MODEL_DECISION_AND_GPU_DELIVERY_PENDING",
              actual_CTests=32, normal_and_ASan_UBSan_LSan=True,
              C17=True, CXX_standard=20, max_jobs=2, build=str(BUILD.relative_to(ROOT)),
              actual_16_argument_entry=True, process_static_and_normal_override_checks=True,
              source_definition_configurations=6, build_policy_cases=64,
              actual_compiler_conflict_refusals=3,
              original_C17_selector_unchanged=True, original_numerical_sources_unchanged=True,
              original_C17_and_numerical_source_sha256=unchanged,
              R568_build_receipt_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
              actual_GPU_launch_verified=False, GPU_images_compiled=False, performance_assessed=False,
              source_proof_sha256=hashlib.sha256((OUT / "source-proof.json").read_bytes()).hexdigest(),
              commands=records, future_grant=False)
(OUT / "result.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(dict(passed=True, actual_CTests=32, GPU_used=False, patch_applied=False)), flush=True)
