#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify one encoded layout/codebook owner and exact private alias bindings."""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "third_party/gufo/quantized-formats-port.json").read_text())
    recipe = json.loads((ROOT / "adapters/gufo-state/quantized-formats-owned-edits.json").read_text())
    ref = ROOT / manifest["reference_directory"]
    for name, expected in manifest["reference_files"].items():
        assert digest((ref / name).read_bytes()) == expected, name
    original = (ref / "ggml-common.h").read_text()
    glm = manifest["glm_original"]
    assert digest(Path(glm["path"]).read_bytes()) == glm["sha256"]
    assert Path(glm["path"]).read_text() == original
    divide = original.index("////////////////////////////////////////////////////////////////////////////////")
    sections = {"formats": original[:divide],
                "codebooks": original[original.index("#ifndef GGML_COMMON_IMPL", divide):]}
    headers = {}
    for part, entry in manifest["header_sections"].items():
        body = re.sub(r'^#include[^\n]*\n', '', sections[part], flags=re.M)
        assert digest(body.encode()) == entry["original_without_includes_sha256"]
        header = (ROOT / entry["path"]).read_text()
        assert body in header
        pushes = re.findall(r'#pragma push_macro\("(\w+)"\)', header)
        pops = re.findall(r'#pragma pop_macro\("(\w+)"\)', header)
        assert pushes == entry["macro_states"] == list(reversed(pops))
        assert len(pushes) == len(set(pushes))
        assert not any(name in header for name in ("ggml_tensor", "ggml_backend", "gufo::"))
        headers[part] = header
    modified = original
    for edit in recipe["edits"][1:]:
        name = edit["new"].split("::")[-1].rstrip(";")
        assert digest(edit["old"].encode()) == manifest["exact_sections"][name]
        assert edit["old"] in headers["formats" if name in manifest["encoded_types"] else "codebooks"]
        assert modified.count(edit["old"]) == 1
        modified = modified.replace(edit["old"], edit["new"])
    compat = (ROOT / "adapters/hip/quantized-formats-compat.hpp").read_text()
    assert compat == "// SPDX-License-Identifier: MIT\n" + modified
    restored = modified
    for edit in recipe["edits"][1:]:
        assert restored.count(edit["new"]) == 1
        restored = restored.replace(edit["new"], edit["old"])
    assert restored == original
    # GLM includes aliases first. The original nested ggml-common.h include
    # then retains its guards/constant contract without redeclaring layouts.
    assert "#define GGML_COMMON_DECL\n" in compat and "#define GGML_COMMON_IMPL\n" in compat
    for file, namespace, first_include in (
        ("qwen_mmq.hip.cpp", "glm53_qwen_mmq", '"mmq_kernel.inc"'),
        ("qwen_quant.hip.cpp", "glm53_qwen", '"mmvq.hpp"'),
    ):
        source = (ROOT / "src/models/glm53" / file).read_text()
        assert source.index('#include "quantized_formats.hpp"') < source.index("namespace " + namespace)
        assert source.index('#include "quantized_codebooks.hpp"') < source.index("namespace " + namespace)
        assert source.index('#include "quantized-formats-compat.hpp"') < source.index("#include " + first_include)
    imports = {
        "q8_math.hpp": ["block_q8_0"], "vector_math.hpp": ["block_q8_1"],
        "moe_layout.hpp": ["block_q5_1", "block_q2_K", "block_q4_K", "block_q5_K", "block_iq2_xxs"],
        "iq2_magnitudes.hpp": ["iq2xxs_grid"],
    }
    for file, names in imports.items():
        source = (ROOT / "kernels/hip/qwen_flash" / file).read_text()
        for name in names:
            assert "::lie::hip_formats::" + name in source
    report = {"passed": True, "encoded_types": len(manifest["encoded_types"]),
              "codebooks": len(manifest["codebooks"]),
              "macro_states_restored": {k: len(v["macro_states"]) for k, v in manifest["header_sections"].items()},
              "all_private_bytes_outside_definitions_preserved": True,
              "model_admission_changed": False, "gpu_execution": False,
              "numerical_parity_assessed": False, "performance_assessed": False}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
