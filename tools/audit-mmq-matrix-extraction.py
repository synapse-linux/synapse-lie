#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify shared MMQ source, retained host tail and exact private bindings."""
import argparse
import difflib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

module = load("prepare-glm53-mmq-matrix-aliases")
quantizer = load("prepare-glm53-mmq-quantizer-aliases")

def function(source, name):
    match = re.search(r"static (?:int|mmq_q8_1_ds_layout) " + name + r"\(", source)
    assert match, name
    start = match.start()
    end, depth = source.index("{", start) + 1, 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p = json.loads((ROOT / "third_party/gufo/mmq-matrix-port.json").read_text())
    recipe = json.loads((ROOT / "adapters/gufo-state/mmq-matrix-owned-edits.json").read_text())
    ref = ROOT / p["reference_directory"]
    for name, expected in p["reference_files"].items():
        assert module.digest((ref / name).read_bytes()) == expected, name
    original = (ref / "mmq.hpp").read_text()
    prefix = original[:original.index("struct mmq_args {")]
    assert recipe["edits"][1]["old"] == prefix
    assert module.digest(original[len(prefix):].encode()) == p["host_pool_tail_sha256"]
    selected = (ROOT / p["glm_selected_source"]["path"]).read_bytes()
    assert module.digest(selected) == p["glm_selected_source"]["sha256"]
    # Replay the previously retained Q4 half-output and quantizer-layout stage.
    qp = json.loads((ROOT / "third_party/gufo/mmq-quantizer-port.json").read_text())
    qr = json.loads((ROOT / "adapters/gufo-state/mmq-quantizer-owned-edits.json").read_text())
    half = (ROOT / qp["glm_inputs"]["q4k_half"]["path"]).read_bytes()
    replay = quantizer.overlay(half, qp, qr, "q4k_half")
    assert replay == selected
    body = selected.decode()
    compat = (ROOT / "adapters/hip/mmq-matrix-compat.inc").read_bytes()
    for name, expected in p["host_functions"].items():
        host = function(body, name)
        assert module.digest(host.encode()) == expected
        assert host in prefix and host in compat.decode()
        body = body.replace(host, "")
    body = re.sub(r"^#pragma once\n|^#include[^\n]*\n|^using namespace ggml_hip_mma;\n", "", body, flags=re.M).strip() + "\n"
    owned = (ROOT / "kernels/hip/mmq_matrix.hpp").read_text()
    assert module.digest(body.encode()) == p["shared_body_sha256"]
    expected_body = body
    for edit in p["declaration_edits"]:
        assert expected_body.count(edit["old"]) == 1
        expected_body = expected_body.replace(edit["old"], edit["new"])
    assert module.digest(expected_body.encode()) == p["owned_body_sha256"]
    assert owned.split("// BEGIN pinned shared numerical body\n", 1)[1].split("// END pinned shared numerical body\n", 1)[0] == expected_body
    assert not any(s in owned for s in ("ggml_backend_hip_context", "ggml_hip_pool", "ggml_tensor", "hipMalloc", "hipFree", "get_ctx_for_device"))
    assert "using ggml_type=std::uint32_t;" in owned
    pushes = re.findall(r'#pragma push_macro\("(\w+)"\)', owned)
    pops = re.findall(r'#pragma pop_macro\("(\w+)"\)', owned)
    assert pushes == p["macro_states"] == list(reversed(pops))
    assert len(pushes) == len(set(pushes))
    for name, value in p["storage_ids"].items():
        assert f"inline constexpr ggml_type {name}={value};" in owned
    for name, value in p["constants"].items():
        kind = "float" if isinstance(value, float) else "int"
        suffix = "f" if kind == "float" else ""
        assert f"inline constexpr {kind} {name}={value}{suffix};" in owned
    for name in p["private_aliases"]:
        assert "using ::lie::hip_mmq::" + name + ";" in compat.decode()
    assert compat.decode() == "// SPDX-License-Identifier: MIT\n" + recipe["edits"][1]["new"]
    changed = original.replace(prefix, recipe["edits"][1]["new"])
    assert changed.endswith(original[len(prefix):])
    assert changed.replace(recipe["edits"][1]["new"], prefix, 1) == original
    for extension in p["half_extension_edits"]:
        assert prefix.count(extension["old"]) == 1
        prefix = prefix.replace(extension["old"], extension["new"])
    assert prefix.rstrip() + "\n" == selected.decode()
    assert "bool kHalfOutput = false" in body and "if constexpr (kHalfOutput)" in body
    assert "(kHalfOutput ? reinterpret_cast<float *>(reinterpret_cast<half *>(dst) + offset_dst) : dst + offset_dst)" in body
    assert "#if defined(__gfx1151__)\nusing ::lie::hip_mmq::iq2_xxs_apply_sign4;\n#endif" in compat.decode()
    cmake = (ROOT / p["mmq_cmake_reference"]["path"]).read_bytes()
    assert module.digest(cmake) == p["mmq_cmake_reference"]["sha256"]
    assert p["selected_HIP_standard"] == 20
    cmake_source = cmake.decode()
    for edit in recipe["edits"]:
        if not edit["path"].endswith("/CMakeLists.txt"):
            continue
        assert cmake_source.count(edit["old"]) == 1
        cmake_source = cmake_source.replace(edit["old"], edit["new"])
    assert "HIP_STANDARD 20" in cmake_source and "HIP_STANDARD 17" not in cmake_source
    # The quantizer includes MMQ transitively. Enumerate actual local includes
    # instead of assuming that the direct MMQ caller is the only consumer.
    def reaches_mmq(path, seen):
        if path.name == "mmq.hpp":
            return True
        if path in seen or not path.is_file():
            return False
        seen.add(path)
        return any(reaches_mmq(path.parent / name, seen)
                   for name in re.findall(r'^#include "([^"\n]+)"', path.read_text(), re.M))
    consumers = sorted(path.name for path in ref.glob("*.cpp") if reaches_mmq(path, set()))
    assert consumers == sorted(p["transitive_mmq_consumers"])
    for name in consumers:
        text = (ref / name).read_text()
        for edit in recipe["edits"]:
            if edit["path"].endswith("/" + name):
                assert text.count(edit["old"]) == 1
                text = text.replace(edit["old"], edit["new"])
        assert text.index('#include "mmq_matrix.hpp"') < text.index("namespace qfn_mmq")
    output, report = module.overlay(selected, p, compat)
    assert output == compat
    try:
        module.overlay(selected + b"\n", p, compat)
    except ValueError:
        pass
    else:
        raise AssertionError("source drift accepted")
    report.update({"passed": True, "shared_body_bytes": len(body.encode()),
                   "macro_states_restored": len(pushes),
                   "original_Qwen_host_tail_preserved": True,
                   "selected_GLM_body_exact": True,
                   "qwen_float_default_preserved": True,
                   "gpu_execution": False, "numerical_parity_assessed": False,
                   "performance_assessed": False})
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
