#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify shared HIP support, C17 metadata and exact private source edits."""
import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("glm_support", ROOT / "tools/prepare-glm53-quant-support.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p = json.loads((ROOT / "third_party/gufo/quantized-support-port.json").read_text())
    recipe = json.loads((ROOT / "adapters/gufo-state/quantized-support-owned-edits.json").read_text())
    ref = ROOT / p["reference_directory"]
    for name, expected in p["reference_files"].items():
        assert digest((ref / name).read_bytes()) == expected, name
    owned = (ROOT / "kernels/hip/quantized_support.hpp").read_text()
    edits = recipe["edits"][1:]
    original = (ref / "common.hpp").read_text()
    changed = original
    for edit in edits:
        assert changed.count(edit["old"]) == 1
        changed = changed.replace(edit["old"], edit["new"])
    restored = changed
    for edit in reversed(edits):
        assert restored.count(edit["new"]) == 1
        restored = restored.replace(edit["new"], edit["old"])
    assert restored == original
    for part, expected in p["sections"].items():
        matches = [edit for edit in edits if digest(edit["old"].encode()) == expected]
        assert len(matches) == 1, part
        body = matches[0]["old"]
        if part == "reductions":
            body=body.replace("enum class block_reduce_method {", "template<int width = WARP_SIZE>\nstatic __device__ __forceinline__ half2 warp_reduce_max(half2 x);\n\nenum class block_reduce_method {")
            body=body.replace("template<int width = WARP_SIZE>\nstatic __device__ __forceinline__ half2 warp_reduce_max(half2 x) {", "template<int width>\nstatic __device__ __forceinline__ half2 warp_reduce_max(half2 x) {")
        if part == "scalar":
            # The scalar edit contains the exact memcpy body already owned by
            # matrix_fragments.hpp. Select its definition without the comments.
            start = body.index("template <int nbytes, int alignment = 0>")
            brace = body.index("{", start)
            end, depth = brace + 1, 1
            while depth:
                depth += (body[end] == "{") - (body[end] == "}")
                end += 1
            memcpy = body[start:end]
            assert memcpy in (ROOT / "kernels/hip/matrix_fragments.hpp").read_text()
            body = body.replace(memcpy, "using ::lie::hip_matrix::ggml_hip_memcpy_1;")
            body = body.replace("ggml_hip_fp32_to_ue4m3(float x)",
                                "ggml_hip_fp32_to_ue4m3([[maybe_unused]] float x)")
        assert body in owned, part
    pushes = re.findall(r'#pragma push_macro\("(\w+)"\)', owned)
    pops = re.findall(r'#pragma pop_macro\("(\w+)"\)', owned)
    assert pushes == p["support_macro_states"] == list(reversed(pops))
    assert len(pushes) == len(set(pushes))
    assert not any(name in owned for name in ("ggml_tensor", "ggml_backend", "unique_ptr", "gufo::"))
    assert '#include "architecture.inc"' in owned
    traits = (ROOT / "kernels/hip/quantized_traits.hpp").read_text()
    geometry = (ROOT / "include/lie/quantized_geometry.h").read_text()
    assert "LIE_QUANTIZED_GEOMETRY(LIE_DEFINE_QUANTIZED_TRAIT)" in traits
    for row in p["compiled_geometry"]:
        entry = "X(" + ",".join(str(row.get(k, 0)) for k in ("storage", "qk", "qr", "qi")) + ")"
        assert entry in geometry, row["name"]
    assert geometry.count("    X(") == len(p["compiled_geometry"]) == 23
    assert "ggml_" not in geometry and "hip/" not in geometry
    init = [edit for edit in edits if digest(edit["old"].encode()) == p["original_init_sha256"]]
    assert len(init) == 1 and "lie_fast_division_make(d_64, &values)" in init[0]["new"]
    assert init[0]["old"] in (ROOT / "tests/reference/fast_division_original.hpp").read_text()
    contract = (ROOT / "include/lie/fast_division.h").read_text()
    assert "hip/" not in contract and "ggml_" not in contract and "malloc" not in contract
    glm_manifest = json.loads((ROOT / "config/glm53-qwen-quant-port.json").read_text())
    glm_source = ROOT.parent / "glm53-matrix-selection-plan/.deps/glm53-qwen-quant-kernels-v2"
    files = module.prepare(glm_source, glm_manifest, recipe, p)
    assert files["common.hpp"].decode() == changed
    assert files["qfn_mmq_prelude.h"] == ((glm_source / "qfn_mmq_prelude.h").read_bytes()
                                             + module.PRELUDE_APPEND.encode())
    report = {"passed": True, "common_edits": len(edits),
              "exact_support_sections": len(p["sections"]),
              "compiled_geometries": len(p["compiled_geometry"]),
              "support_macro_states_restored": len(pushes),
              "glm_verified_files": len(files),
              "only_common_and_global_prelude_changed": True,
              "gpu_execution": False, "numerical_parity_assessed": False,
              "performance_assessed": False}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
