# SPDX-License-Identifier: MIT
"""Build the private width comparison; never execute a GPU numerical kernel."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "evidence/q2-ar-prefill-recovery-20261019/r571-q2-tile32-preparation"
BUILD = ROOT / "build/q2-tile32-r571"
HOME.mkdir(parents=True, exist_ok=True)
for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    assert os.environ.get(key) == "-1", key


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


commands = []


def run(label, argv):
    with (HOME / (label + ".log")).open("xb") as stream:
        result = subprocess.run(list(map(str, argv)), cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=900)
    commands.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=result.returncode))
    (HOME / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    print(label, result.returncode, flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


BUILD.mkdir(exist_ok=False)
(BUILD / "tmp").mkdir()
os.environ["TMPDIR"] = str(BUILD / "tmp")
run("configure", ["cmake", "-S", "tools/qualification/q2_tile32", "-B", BUILD,
    "-G", "Ninja", "-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DCMAKE_HIP_ARCHITECTURES=gfx1151",
    "-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++", "-DLIE_Q2_TILE32_BUILD_NUMERICAL=ON",
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    "-DLIE_Q2_DATA_DIR=" + str(ROOT / "build/q2-compact-real-counts-r526")])
run("build", ["cmake", "--build", BUILD, "--parallel", "2"])
run("CTest", ["ctest", "--test-dir", BUILD, "-V", "--output-on-failure"])
sources = ["kernels/hip/qwen_flash/routed.hpp", "kernels/hip/qwen_flash/routed.hip",
    "src/models/qwen_route.c", "src/models/qwen_routed.c",
    "tools/qualification/q2-tile32-map.h", "tools/qualification/q2-tile32-probe.h",
    "tools/qualification/q2-tile32-probe.hip", "tools/qualification/test-q2-tile32.c",
    "tools/qualification/q2_tile32/CMakeLists.txt", "tools/qualification/q2-tile32-prepare.py"]
objects = {role: next(BUILD.glob("CMakeFiles/q2_tile32_" + role + ".dir/**/*.hip.o"))
           for role in ("original", "candidate")}
(HOME / "build-result.json").write_text(json.dumps(dict(passed=True, GPU_used=False,
    actual_CTests=2, ASan_UBSan_LSan=True, numerical_GPU_qualified=False,
    performance_measured=False, launch_verified=False, normal_default_changed=False,
    source_sha256={name: sha(ROOT / name) for name in sources},
    objects={role: dict(path=str(path.relative_to(ROOT)), sha256=sha(path)) for role, path in objects.items()},
    commands=commands, future_grant=False), indent=2) + "\n")
print("Private Q2 BN32 objects and host contracts prepared; no GPU launch.", flush=True)
