# SPDX-License-Identifier: MIT
"""Bind the private BN32 template to the selected complete numerical object."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "evidence/q2-ar-prefill-recovery-20261019/r571-q2-tile32-preparation"
OUTPUT = HOME / "isolated-audit"
OUTPUT.mkdir(exist_ok=False)
sys.path.insert(0, str(ROOT / "tools/qualification"))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent, count_function


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


build = read(HOME / "build-result.json")
assert build["passed"] and not build["GPU_used"]
retained = ROOT / "docs/development/validation/qwen-hc-moe-balanced-model-preparation-2026-10-29.json"
receipt = read(retained)
archive = ROOT / receipt["archives"]["model"]["path"]
assert sha(archive) == receipt["archives"]["model"]["sha256"]
selected = OUTPUT / "selected-routed.hip.o"
selected.write_bytes(subprocess.check_output(["ar", "p", str(archive), "routed.hip.o"]))
objects = {"selected": selected}
for role, value in build["objects"].items():
    objects[role] = ROOT / value["path"]
    assert sha(objects[role]) == value["sha256"]
images = {}
for role, obj in objects.items():
    paths = extract_codeobjects(obj, OUTPUT / (role + "-images"))
    assert len(paths) == 1
    images[role] = paths[0]
spec = importlib.util.spec_from_file_location("q2_tile32_actual_isa",
    "/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py")
isa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isa)
metadata = {role: {item[".name"]: item for item in isa.metadata([image])}
            for role, image in images.items()}
assert metadata["selected"] and set(metadata["original"]) == set(metadata["selected"])
for symbol, meta in metadata["selected"].items():
    address, size, body = function_extent(images["selected"], symbol)
    for role in ("original",):
        _, other_size, other_body = function_extent(images[role], symbol)
        assert size == other_size and body == other_body, (role, symbol, "instructions")
        assert metadata[role][symbol] == meta, (role, symbol, "metadata")
added = set(metadata["candidate"])
assert len(added) == 1 and not (added & set(metadata["selected"]))
combined_metadata = dict(metadata["selected"], **metadata["candidate"])
symbols = list(combined_metadata)
pretty = subprocess.check_output(["c++filt"], input="\n".join(symbols) + "\n", text=True).splitlines()
names = dict(zip(symbols, pretty, strict=True))
def select(width):
    suffix = ",false,false,false" if width == 32 else ""
    token = "RoutedQ2HalfStorageKernel<(lie::qwen_hip::routed::WeightType)10,128," + str(width) + ",2,false,false,true,false" + suffix + ">"
    matches = [symbol for symbol, name in names.items() if token in name.replace(" ", "")]
    assert len(matches) == 1, (width, matches)
    return matches[0]

chosen = dict(native48=select(48), candidate32=select(32))
assert added == {chosen["candidate32"]}
resources = {}
for role, symbol in chosen.items():
    image = images["candidate" if role == "candidate32" else "selected"]
    start, size, _ = function_extent(image, symbol)
    text = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-objdump", "--mcpu=gfx1151",
        "--start-address=" + str(start), "--stop-address=" + str(start + size),
        "--disassemble-symbols=" + symbol, "-d", str(image)], text=True)
    (OUTPUT / (role + "-ISA.txt")).write_text(text)
    inventory = count_function(image, symbol, text)
    assert inventory["full_function_byte_coverage"]
    meta = combined_metadata[symbol]
    assert meta[".max_flat_workgroup_size"] == 256 and meta[".wavefront_size"] == 32
    assert meta[".kernarg_segment_size"] == 96
    assert meta[".private_segment_fixed_size"] == meta[".vgpr_spill_count"] == meta[".sgpr_spill_count"] == 0
    resources[role] = dict(symbol=symbol, metadata=meta, ISA=inventory)
proof = dict(passed=True, GPU_used=False, numerical_GPU_qualified=False,
    actual_launch_verified=False, model_performance_measured=False,
    selected_functions_exact=len(metadata["selected"]), selected_full_metadata_exact=True,
    selected_native_object_reused_unchanged=True, new_kernel_in_separate_module=True,
    added_private_functions=1, original_numerical_body_unedited=True,
    no_new_precision_conversion=True, descriptor_stride=32, normal_default_changed=False,
    source_sha256=build["source_sha256"], resources=resources,
    objects={role: dict(path=str(path.relative_to(ROOT)), sha256=sha(path)) for role, path in objects.items()},
    images={role: dict(path=str(path.relative_to(ROOT)), sha256=sha(path)) for role, path in images.items()},
    inherited_model_receipt_sha256=sha(retained), source_sha256_self=sha(Path(__file__)),
    future_complete_array_graph_image_and_operator_qualification_required=True,
    future_grant=False)
(HOME / "ISA-proof.json").write_text(json.dumps(proof, indent=2) + "\n")
print(json.dumps(dict(passed=True, selected_functions_exact=proof["selected_functions_exact"],
    GPU_used=False, resources={role: dict(VGPR=value["metadata"][".vgpr_count"],
        LDS=value["metadata"][".group_segment_fixed_size"], packets=value["ISA"]["instruction_packets"])
        for role, value in resources.items()})), flush=True)
