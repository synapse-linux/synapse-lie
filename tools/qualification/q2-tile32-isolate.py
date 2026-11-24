# SPDX-License-Identifier: MIT
"""Preserve the first audit failure; rebuild only the isolated new GPU object."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "evidence/q2-ar-prefill-recovery-20261019/r571-q2-tile32-preparation"
BUILD = ROOT / "build/q2-tile32-r571"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


assert all(os.environ.get(key) == "-1" for key in
           ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"))
record = json.loads((HOME / "build-result.json").read_bytes())
failure = json.loads((HOME / "audit-thermal/result.json").read_bytes())
assert record["passed"] and failure["child_exit_code"] == 1
shutil.copyfile(HOME / "build-result.json", HOME / "first-build-result.json")
old_object = ROOT / record["objects"]["candidate"]["path"]
assert sha(old_object) == record["objects"]["candidate"]["sha256"]
shutil.copyfile(old_object, HOME / "first-candidate.o")
probe = ROOT / "tools/qualification/q2-tile32-probe.hip"
old = probe.read_text().replace(
    "// Keep the selected native object separate: adding a kernel to its module can\n"
    "// move shared lookup tables and change old PC-relative instruction immediates.\n",
    "// Existing functions and their numerical bodies are compiled unchanged.\n")
old = old.replace("#include <hip/hip_runtime.h>\n#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1\n"
    '#include "../../kernels/hip/qwen_flash/routed.hpp"\n#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY\n',
    '#include "../../kernels/hip/qwen_flash/routed.hip"\n')
assert hashlib.sha256(old.encode()).hexdigest() == record["source_sha256"][str(probe.relative_to(ROOT))]
(HOME / "first-probe-source.raw.json").write_text(json.dumps(dict(
    sha256=hashlib.sha256(old.encode()).hexdigest(), encoding="base64",
    data=base64.b64encode(old.encode()).decode()), indent=2) + "\n")
for name, expected in record["source_sha256"].items():
    if name != str(probe.relative_to(ROOT)):
        assert sha(ROOT / name) == expected, name
argv = ["cmake", "--build", str(BUILD), "--target", "q2_tile32_candidate", "--parallel", "2"]
with (HOME / "build-isolated.log").open("xb") as stream:
    result = subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
(HOME / "isolate-command.json").write_text(json.dumps(dict(argv=argv,
    actual_exit_code=result.returncode), indent=2) + "\n")
if result.returncode:
    raise SystemExit(result.returncode)
record["objects"]["candidate"]["sha256"] = sha(old_object)
record["source_sha256"][str(probe.relative_to(ROOT))] = sha(probe)
record["commands"].append(dict(label="rebuild-only-isolated-candidate", argv=argv,
                                actual_exit_code=result.returncode))
record["first_audit_failure_retained"] = True
record["first_audit_exit_code"] = 1
record["CPU_sources_and_accepted_tests_unchanged"] = True
record["first_build_receipt_sha256"] = sha(HOME / "first-build-result.json")
record["correction"] = "Compile only BN32 in a separate module; reuse selected native object unchanged. First complete-module audit rejected shifted lookup-table PC-relative immediates. No GPU execution occurred."
(HOME / "build-result.json").write_text(json.dumps(record, indent=2) + "\n")
print("Rebuilt only isolated BN32; prior CPU checks and first failure retained.", flush=True)
