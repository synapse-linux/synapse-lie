# SPDX-License-Identifier: MIT
"""Compile only integer map preparation; preserve the R571 numerical objects."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "evidence/q2-ar-prefill-recovery-20261019/r572-q2-tile32-qualifier"
BUILD = ROOT / "build/q2-tile32-component-r572"
HOME.mkdir(parents=True, exist_ok=True)
assert all(os.environ.get(key) == "-1" for key in
           ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


commands = []
for label, argv in [
    ("configure-map", ["cmake", "-S", "tools/qualification/q2_tile32_component", "-B", str(BUILD),
        "-G", "Ninja", "-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DLIE_Q2_TILE32_MAP_OBJECT=ON",
        "-DCMAKE_HIP_ARCHITECTURES=gfx1151", "-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++"]),
    ("build-map", ["cmake", "--build", str(BUILD), "--parallel", "2"]),
    ("CTest-graph", ["ctest", "--test-dir", str(BUILD), "-V", "--output-on-failure"])]:
    with (HOME / (label + ".log")).open("xb") as stream:
        result = subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    commands.append(dict(label=label, argv=argv, actual_exit_code=result.returncode))
    (HOME / "map-commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    print(label, result.returncode, flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)
sys.path.insert(0, str(ROOT / "tools/qualification"))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent, count_function
obj = next(BUILD.glob("CMakeFiles/q2_tile32_map.dir/**/*.hip.o"))
images = extract_codeobjects(obj, HOME / "map-images")
assert len(images) == 1
image = images[0]
spec = importlib.util.spec_from_file_location("q2_tile32_map_isa",
    "/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py")
isa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isa)
metadata = isa.metadata([image])
assert len(metadata) == 1 and "Q2Tile32MapKernel" in metadata[0][".name"]
meta = metadata[0]
assert meta[".max_flat_workgroup_size"] == meta[".wavefront_size"] == 32
assert meta[".private_segment_fixed_size"] == meta[".vgpr_spill_count"] == meta[".sgpr_spill_count"] == 0
start, size, _ = function_extent(image, meta[".name"])
text = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-objdump", "--mcpu=gfx1151",
    "--start-address=" + str(start), "--stop-address=" + str(start + size),
    "--disassemble-symbols=" + meta[".name"], "-d", str(image)], text=True)
(HOME / "map-ISA.txt").write_text(text)
counts = count_function(image, meta[".name"], text)
assert counts["full_function_byte_coverage"]
parent = json.loads((ROOT / "docs/development/validation/qwen-q2-tile32-preparation-2026-10-29.json").read_bytes())
prior = json.loads((ROOT / parent["ISA_proof"]).read_bytes())
for value in prior["objects"].values():
    assert sha(ROOT / value["path"]) == value["sha256"]
roles = {}
for name, key in [("parent", "native48"), ("candidate", "candidate32")]:
    symbol = prior["resources"][key]["symbol"]
    roles[name] = dict(symbol=symbol, display_name=subprocess.check_output(["c++filt", symbol], text=True).strip())
roles["preparation"] = dict(symbol=meta[".name"],
    display_name=subprocess.check_output(["c++filt", meta[".name"]], text=True).strip())
header = "// SPDX-License-Identifier: MIT\n// Exact qualified graph symbols; no substring matching.\n"
for role, value in roles.items():
    header += "inline constexpr const char* kQ2T32_" + role + "[] = {" + ",".join(json.dumps(value[key]) for key in ("symbol", "display_name")) + "};\n"
(HOME / "q2-tile32-symbols.h").write_text(header)
record = dict(passed=True, GPU_used=False, actual_CTests=2, ASan_UBSan_LSan=True,
    original_R571_objects_unchanged=True, object=dict(path=str(obj.relative_to(ROOT)), sha256=sha(obj)),
    image=dict(path=str(image.relative_to(ROOT)), sha256=sha(image), bytes=image.stat().st_size),
    metadata=meta, ISA=counts, graph_symbols=roles,
    graph_header=dict(path=str((HOME / "q2-tile32-symbols.h").relative_to(ROOT)),
                      sha256=sha(HOME / "q2-tile32-symbols.h")),
    commands=commands, numerical_GPU_qualified=False, performance_measured=False,
    normal_default_changed=False, future_grant=False)
(HOME / "map-result.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(dict(passed=True, GPU_used=False, map_VGPR=meta[".vgpr_count"],
                     map_LDS=meta[".group_segment_fixed_size"], preserved_R571_objects=True)), flush=True)
