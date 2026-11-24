# SPDX-License-Identifier: MIT
"""Repair host CMake test coverage; preserve all first-run exits and inputs."""
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
OLD = HOME / "attempt1"
OUT = HOME / "policy-recheck"
resume_saved_commands = OUT.exists()
OUT.mkdir(exist_ok=True)
BUILD = ROOT / "build/q2-hc-balanced-delivery-prospective-attempt1"
PROSPECTIVE = BUILD / "prospective"
unchanged_binaries = {name: hashlib.sha256((BUILD / name).read_bytes()).hexdigest()
                      for name in ["hc-balanced-delivery-parent-plain", "hc-balanced-delivery-parent-sanitized",
                                   "hc-balanced-delivery-automatic-plain", "hc-balanced-delivery-automatic-sanitized"]}
prior = json.loads((OLD / "commands.json").read_bytes())
assert [item["actual_exit_code"] for item in prior] == [0, 0, 0, 8]
assert "97% tests passed, 1 tests failed out of 32" in (OLD / "CTest.log").read_text()
assert "31 - hc-balanced-delivery-build-policy (Failed)" in (OLD / "CTest.log").read_text()
proof = json.loads((PROSPECTIVE / "source-proof.json").read_bytes())
commands = [
    ("build-diagnostic", ["cmake", "--build", str(BUILD), "--parallel", "2", "--target",
                          "hc-balanced-delivery-diagnostic-plain", "hc-balanced-delivery-diagnostic-sanitized"]),
    ("CTest-policy", ["ctest", "--test-dir", str(BUILD), "--output-on-failure",
                      "-R", "^hc-balanced-delivery-(build-policy|diagnostic-(plain|sanitized)-.*)$",
                      "--timeout", "120"]),
    ("patch-check", ["git", "apply", "--check", str(PROSPECTIVE / "prospective.patch")]),
]
records = []
if resume_saved_commands:
    records = json.loads((OUT / "commands.json").read_bytes())
    assert [item["label"] for item in records] == [item[0] for item in commands]
    assert all(item["actual_exit_code"] == 0 for item in records)
else:
    for label, command in commands:
        with (OUT / (label + ".log")).open("xb") as output:
            code = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT).returncode
        records.append(dict(label=label, argv=command, cwd=str(ROOT), actual_exit_code=code))
        (OUT / "commands.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(records[-1]), flush=True)
        if code:
            raise SystemExit(code)
text = (OUT / "CTest-policy.log").read_text()
assert re.search(r"100% tests passed(?:,\s*0 tests failed)?\s+out of 11\b", text)
passed_names = re.findall(r"^\s*\d+/11 Test\s+#\d+: (\S+)\s+\.+\s+Passed\s+", text, re.M)
expected_names = {f"hc-balanced-delivery-diagnostic-{mode}-{setting}"
                  for mode in ["plain", "sanitized"] for setting in ["unset", "0", "1", "invalid", "empty"]}
assert len(passed_names) == 11 and set(passed_names) == expected_names | {"hc-balanced-delivery-build-policy"}
assert "***Failed" not in text
build_log = (OUT / "build-diagnostic.log").read_text()
assert all(name not in build_log for name in unchanged_binaries)
compile_commands = json.loads((BUILD / "compile_commands.json").read_bytes())
old_inputs = json.loads((OLD / "build-inputs.raw.json").read_bytes())
old_commands = json.loads(base64.b64decode(next(value["base64"] for key, value in old_inputs.items()
                                                if key.endswith("compile_commands.json"))))
def object_path(item):
    return item["output"] if "output" in item else item["command"].split(" -o ")[1].split()[0]
old_commands = {object_path(item): item["command"] for item in old_commands}
retained_compile_commands = {}
scope = {}
for item in compile_commands:
    if any(name + ".dir" in item["command"] for name in unchanged_binaries):
        key = object_path(item)
        assert old_commands[key] == item["command"]
        retained_compile_commands[key] = item["command"]
    if not item["file"].endswith("prospective-entry-test.cpp"):
        continue
    command = item["command"]
    kind = next(name for name in ["parent", "automatic", "diagnostic"] if f"hc-balanced-delivery-{name}-" in command)
    assert f"-DLIE_QWEN_HC_MOE_BALANCED_ENABLED={int(kind == 'automatic')}" in command
    assert f"-DLIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC={int(kind == 'diagnostic')}" in command
    scope[item["output"] if "output" in item else command.split(" -o ")[1].split()[0]] = kind
assert len(scope) == 6
assert len(retained_compile_commands) == 8
for path, expected in proof["original_sha256"].items():
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
parent_path = HOME.parent / "r568-hc-moe-balanced-model-preparation/build-receipt.json"
parent = json.loads(parent_path.read_bytes())
unchanged = {path: parent["source_sha256"][path] for path in (
    "src/models/qwen_hc.c", "include/lie/qwen_hc_moe_next.h",
    "kernels/hip/qwen_flash/hc_moe_balanced.hpp", "kernels/hip/qwen_flash/hc_moe_half_body.inc",
    "kernels/hip/qwen_flash/hc_moe_balanced_map.h", "kernels/hip/qwen_flash/hc_moe_balanced_prepare.inc")}
assert all(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
           for path, expected in unchanged.items())
raw = {}
for path in [*OLD.glob("*.log"), *OUT.glob("*.log")]:
    data = path.read_bytes()
    raw[str(path.relative_to(HOME))] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                                          base64=base64.b64encode(data).decode())
(HOME / "logs.raw.json").write_text(json.dumps(raw, indent=2) + "\n")
for leaf in ["source-proof.json", "prospective-sources.raw.json"]:
    (HOME / leaf).write_bytes((PROSPECTIVE / leaf).read_bytes())
conflicts = json.loads((BUILD / "conflicts.json").read_bytes())
assert len(conflicts) == 3 and all(item["passed"] for item in conflicts)
(HOME / "conflicts.json").write_bytes((BUILD / "conflicts.json").read_bytes())
record = dict(passed=True, GPU_used=False, model_inference=False, patch_applied=False,
              canonical_source_changed=False, normal_default_changed=False,
              state="PROSPECTIVE_NORMAL_ENTRY_HOST_QUALIFIED_MODEL_DECISION_AND_GPU_DELIVERY_PENDING",
              initial_CTest_exit=8, initial_CTests_passed=31, initial_CTests_failed=1,
              initial_diagnostic_tests_missing_required_define=10,
              initial_valid_tests_retained=21,
              focused_recheck_exit=0, focused_cases_rechecked=11,
              accepted_distinct_CTests=32, full_suite_rerun=False, CXX_objects_rebuilt=True,
              rebuilt_targets=["hc-balanced-delivery-diagnostic-plain", "hc-balanced-delivery-diagnostic-sanitized"],
              retained_host_binary_sha256=unchanged_binaries,
              before_recheck_binary_hashes_saved=False,
              unaffected_targets_not_rebuilt_verified_by_log=True,
              unaffected_original_compile_commands_exact=retained_compile_commands,
              actual_compile_scope=scope, reporter_replayed_without_rerunning_tests=resume_saved_commands,
              original_reporter_exit=1, original_reporter_failure_retained=True,
              normal_and_ASan_UBSan_LSan=True, actual_16_argument_entry=True,
              process_static_and_normal_override_checks=True,
              source_definition_configurations=6, build_policy_cases=64,
              actual_compiler_conflict_refusals=3,
              C17=True, CXX_standard=20, max_jobs=2,
              original_C17_and_numerical_source_sha256=unchanged,
              R568_build_receipt_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
              actual_GPU_launch_verified=False, GPU_images_compiled=False, performance_assessed=False,
              original_CTest_log_sha256=hashlib.sha256((OLD / "CTest.log").read_bytes()).hexdigest(),
              corrected_policy_source_sha256=hashlib.sha256((ROOT / "tools/qualification/hc_balanced_delivery/policy.cmake").read_bytes()).hexdigest(),
              source_proof_sha256=hashlib.sha256((HOME / "source-proof.json").read_bytes()).hexdigest(),
              original_commands=prior, recheck_commands=records, future_grant=False)
(HOME / "result.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(dict(passed=True, accepted_distinct_CTests=32, full_suite_rerun=False,
                      GPU_used=False, patch_applied=False)), flush=True)
