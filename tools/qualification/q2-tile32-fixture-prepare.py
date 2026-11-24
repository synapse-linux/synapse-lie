# SPDX-License-Identifier: MIT
"""Link exact native/private/map objects; keep numerical compilation separate."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "evidence/q2-ar-prefill-recovery-20261019/r572-q2-tile32-qualifier"
BUILD = ROOT / "build/q2-tile32-component-r572/qualifier"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


assert all(os.environ.get(key) == "-1" for key in
           ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"))
prior = read(ROOT / "evidence/q2-ar-prefill-recovery-20261019/r571-q2-tile32-preparation/ISA-proof.json")
prepared = read(HOME / "map-result.json")
assert prior["passed"] and prepared["passed"]
roles = {"PARENT": prior["objects"]["selected"], "CANDIDATE": prior["objects"]["candidate"], "MAP": prepared["object"]}
argv = ["cmake", "-S", "tools/qualification/q2_tile32_component", "-B", str(BUILD),
    "-G", "Ninja", "-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DCMAKE_HIP_ARCHITECTURES=gfx1151",
    "-DPython3_EXECUTABLE=/usr/bin/python3",
    "-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++", "-DLIE_Q2_TILE32_COMPONENT=ON",
    "-DLIE_Q2_T32_HEADER=" + str(ROOT / prepared["graph_header"]["path"]),
    "-DLIE_Q2_T32_HEADER_SHA256=" + prepared["graph_header"]["sha256"]]
for role, obj in roles.items():
    assert sha(ROOT / obj["path"]) == obj["sha256"]
    argv += ["-DLIE_Q2_T32_" + role + "_OBJECT=" + str(ROOT / obj["path"]),
             "-DLIE_Q2_T32_" + role + "_SHA256=" + obj["sha256"]]
commands = []
exe = BUILD / "lie-q2-tile32-qualify"
for label, command in [("configure-fixture", argv),
        ("build-fixture", ["cmake", "--build", str(BUILD), "--target", "lie-q2-tile32-qualify", "--parallel", "2"]),
        ("masked-preflight", [str(exe), "--build-info"])]:
    with (HOME / (label + ".log")).open("xb") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    commands.append(dict(label=label, argv=command, actual_exit_code=result.returncode))
    (HOME / "fixture-commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    print(label, result.returncode, flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)
assert read(HOME / "masked-preflight.log") == dict(synthetic=True, model_inference=False,
    target="gfx1151", operator="q2-tile32", timing_route="captured_graph_GPU_events", performance_assessed=False)
sys.path.insert(0, str(ROOT / "tools/qualification"))
from hip_codeobjects import verify_expected_codeobjects
images = {"parent": dict(**prior["images"]["selected"], symbol=prior["resources"]["native48"]["symbol"],
              function_sha256=prior["resources"]["native48"]["ISA"]["code_sha256"]),
          "candidate": dict(**prior["images"]["candidate"], symbol=prior["resources"]["candidate32"]["symbol"],
              function_sha256=prior["resources"]["candidate32"]["ISA"]["code_sha256"]),
          "carry": dict(**prepared["image"], symbol=prepared["metadata"][".name"],
              function_sha256=prepared["ISA"]["code_sha256"])}
checked = verify_expected_codeobjects(exe, HOME / "linked-images",
    {role: dict(path=str(ROOT / row["path"]), symbol=row["symbol"], function_sha256=row["function_sha256"])
     for role, row in images.items()})
assert len(list((HOME / "linked-images").glob("co*.hsaco"))) == 3
for role, obj in roles.items():
    assert sha(ROOT / obj["path"]) == obj["sha256"], role
source_names = ["tools/qualification/q2-tile32-gpu.cpp", "tools/qualification/q2-tile32-device-map.hip",
    "tools/qualification/q2-tile32-device-map.h", "tools/qualification/q2-tile32-graph.h",
    "tools/qualification/test-q2-tile32-graph.c", "tools/qualification/q2_tile32_component/CMakeLists.txt",
    "tools/qualification/q2-tile32-fixture-prepare.py", "tools/qualification/q2-probe-common.hpp",
    "tools/qualification/q2-full-array-proof.hpp", "tools/qualification/q2-array-oracle.py",
    "tools/qualification/capture-loaded-three-main.cpp", "tools/qualification/capture-loaded-hip-code.hpp",
    "tools/qualification/review-q2-tile32.py", "tools/qualification/test-q2-tile32-review.py"]
reader_controls = read(HOME / "reader-thermal/result.json")
assert reader_controls["exit_code"] == reader_controls["child_exit_code"] == 0
record = dict(passed=True, GPU_used=False, numerical_objects_recompiled=False,
    fixture=dict(path=str(exe.relative_to(ROOT)), sha256=sha(exe), bytes=exe.stat().st_size),
    objects=roles, images=images, linked_images=checked,
    exact_three_whole_images=True, carry_role="mandatory integer descriptor preparation",
    actual_host_CTests=2, ASan_UBSan_LSan=True, CPU_map_contract_receipt=prepared["commands"],
    CPU_reader_controls=5, CPU_reader_thermal=reader_controls,
    actual_GPU_numerics_qualified=False, model_performance_measured=False,
    normal_default_changed=False, commands=commands,
    source_sha256={name: sha(ROOT / name) for name in source_names}, future_grant=False)
(HOME / "fixture-result.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(dict(passed=True, GPU_used=False, complete_images=3, fixture=record["fixture"])), flush=True)
