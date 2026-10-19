#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit exact shared dot bodies, separate IQ2 variants and private aliases."""
import argparse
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

packed = load("prepare-glm53-packed-dot-aliases")
quant = load("prepare-glm53-quantized-dot-aliases")

def tokens(source):
    return re.findall(r"\w+|[^\s\w]", re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "third_party/gufo/quantized-dot-port.json").read_text())
    primitive = json.loads((ROOT / "third_party/gufo/packed-dot-port.json").read_text())
    recipe = json.loads((ROOT / "adapters/gufo-state/quantized-dot-owned-edits.json").read_text())
    ref = ROOT / manifest["reference_directory"]
    for name, expected in manifest["reference_files"].items():
        assert quant.digest((ref / name).read_bytes()) == expected, name
    owned = (ROOT / "kernels/hip/quantized_dot.hpp").read_text()
    source = (ref / "vecdotq.hpp").read_text()
    edits = recipe["edits"][1:]
    assert len(edits) == len(manifest["functions"]) + 1 == 23
    for (name, expected), edit in zip(manifest["functions"].items(), edits[:-1]):
        start, end = packed.function(source, name)
        body = source[start:end]
        assert quant.digest(body.encode()) == expected
        assert body == edit["old"] and body in owned, name
        expected_owner = "::lie::hip_dot" + ("::iq2_ordered" if name == "vec_dot_iq2_xxs_q8_1" else "")
        assert edit["new"] == "using " + expected_owner + "::" + name + ";"
    assert quant.digest(edits[-1]["old"].encode()) == manifest["Q4MoeFragment_sha256"]
    assert edits[-1]["old"] in owned and edits[-1]["new"] == "using ::lie::hip_dot::Q4MoeFragment;"
    vendor = (ref / "vendors/hip.h").read_text()
    for name, expected in manifest["byte_helpers"].items():
        match = re.search(r"static __device__ __forceinline__ [^\n]+ " + name + r"\(", vendor)
        assert match
        first = match.start()
        last, depth = vendor.index("{", first) + 1, 1
        while depth:
            depth += (vendor[last] == "{") - (vendor[last] == "}")
            last += 1
        body = vendor[first:last]
        assert quant.digest(body.encode()) == expected and body in owned
    changed = source
    for edit in edits:
        assert changed.count(edit["old"]) == 1
        changed = changed.replace(edit["old"], edit["new"])
    restored = changed
    for edit in reversed(edits):
        assert restored.count(edit["new"]) == 1
        restored = restored.replace(edit["new"], edit["old"])
    assert restored == source
    pushes = re.findall(r'#pragma push_macro\("(\w+)"\)', owned)
    pops = re.findall(r'#pragma pop_macro\("(\w+)"\)', owned)
    assert pushes == list(reversed(pops)) and len(pushes) == len(set(pushes))
    assert set(pushes) == set(manifest["constants"])
    for name, value in manifest["constants"].items():
        kind = "float" if isinstance(value, float) else "int"
        suffix = "f" if kind == "float" else ""
        assert f"inline constexpr {kind} {name}={value}{suffix};" in owned
    assert not any(s in owned for s in ("ggml_type", "ggml_tensor", "ggml_hip_pool", "ggml_backend", "gufo::", "hipMalloc", "hipFree"))
    variants = {}
    for variant, entry in manifest["glm_inputs"].items():
        original = (ROOT / entry["original_path"]).read_bytes()
        assert quant.digest(original) == entry["original_sha256"]
        before, _ = packed.overlay(original, primitive, variant)
        after, report = quant.overlay(before, manifest, variant)
        text = before.decode()
        iq_start, iq_end = packed.function(text, "vec_dot_iq2_xxs_q8_1")
        iq_body = text[iq_start:iq_end]
        owned_scope = owned.split("namespace iq2_" + variant + " {\n", 1)[1].split("\nnamespace ", 1)[0]
        first, last = packed.function(owned_scope, "vec_dot_iq2_xxs_q8_1")
        owned_iq = owned_scope[first:last]
        assert tokens(iq_body) == tokens(owned_iq)
        # Exact inverse replacement verifies every byte outside the moved bodies.
        inverse = after.decode()
        for name in manifest["functions"]:
            start, end = packed.function(text, name)
            owner = "::lie::hip_dot" + ("::iq2_" + variant if name == "vec_dot_iq2_xxs_q8_1" else "")
            alias = "using " + owner + "::" + name + ";"
            assert inverse.count(alias) == 1
            inverse = inverse.replace(alias, text[start:end])
        assert inverse.encode() == before
        try:
            quant.overlay(before + b"\n", manifest, variant)
        except ValueError:
            pass
        else:
            raise AssertionError("source drift accepted")
        variants[variant] = report
    for file, info in manifest["owned_reuse"].items():
        text = (ROOT / file).read_text()
        for name in info["names"]:
            owner = "::lie::hip_dot" + ("::iq2_ordered" if name == "vec_dot_iq2_xxs_q8_1" else "")
            assert "using " + owner + "::" + name + ";" in text
    assert "#include \"quantized_dot.hpp\"" in recipe["edits"][0]["new"]
    report = {"passed": True, "format_functions": len(manifest["functions"]),
              "iq2_variants": 2, "Q4MoeFragment": True,
              "macro_states_restored": len(pushes), "glm_variants": variants,
              "existing_owned_consumers_reuse": manifest["owned_reuse"],
              "all_other_source_bytes_preserved": True,
              "gpu_execution": False, "numerical_parity_assessed": False,
              "performance_assessed": False}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
