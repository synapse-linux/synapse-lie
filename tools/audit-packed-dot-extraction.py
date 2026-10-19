#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify the owned packed-dot body, exact adapter edits and IQ2 preservation."""
import argparse
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "packed_overlay", ROOT / "tools/prepare-glm53-packed-dot-aliases.py")
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "third_party/gufo/packed-dot-port.json").read_text())
    recipe = json.loads((ROOT / "adapters/gufo-state/packed-dot-owned-edits.json").read_text())
    ref = ROOT / manifest["reference_directory"]
    for name, digest in manifest["reference_files"].items():
        assert overlay.digest((ref / name).read_bytes()) == digest, name
    owned = (ROOT / "kernels/hip/packed_dot.hpp").read_text()
    original = (ref / "vecdotq.hpp").read_text()
    edits = recipe["edits"][1:]
    assert len(edits) == len(manifest["functions"]) == 22
    for (name, digest), edit in zip(manifest["functions"].items(), edits):
        start, end = overlay.function(original, name)
        body = original[start:end]
        assert overlay.digest(body.encode()) == digest
        assert body == edit["old"] and body in owned, name
        assert edit["new"] == "using ::lie::hip_quantized::" + name + ";"
    for name, value in manifest["constants"].items():
        assert f"inline constexpr int {name}={value};" in owned
    for name, key in (("ggml_hip_dp4a", "dp4a_sha256"),
                      ("__vsubss4", "saturating_subtract_sha256")):
        start, end = overlay.function(owned, name)
        assert overlay.digest(owned[start:end].encode()) == manifest[key]
    pushes = re.findall(r'#pragma push_macro\("(\w+)"\)', owned)
    pops = re.findall(r'#pragma pop_macro\("(\w+)"\)', owned)
    assert pushes == list(reversed(pops)) and len(pushes) == len(set(pushes))
    assert not any(s in owned for s in ("ggml_tensor", "ggml_backend", "gufo::", "block_q"))
    variants = {}
    for variant, entry in manifest["glm_inputs"].items():
        data = (ROOT / entry["path"]).read_bytes()
        changed, report = overlay.overlay(data, manifest, variant)
        independent = data.decode()
        for edit in edits:
            assert independent.count(edit["old"]) == 1
            independent = independent.replace(edit["old"], edit["new"])
        assert changed == independent.encode()
        # Inverse replacement proves all bytes outside the removed definitions
        # are unchanged, including every format wrapper and IQ2 rounding path.
        restored = changed.decode()
        for edit in edits:
            assert restored.count(edit["new"]) == 1
            restored = restored.replace(edit["new"], edit["old"])
        assert restored.encode() == data
        try:
            overlay.overlay(data + b"\n", manifest, variant)
        except ValueError:
            pass
        else:
            raise AssertionError("source drift accepted")
        variants[variant] = report
    prelude = recipe["edits"][0]
    assert (ref / "qfn_mmq_prelude.h").read_text().count(prelude["old"]) == 1
    assert '#include "packed_dot.hpp"' in prelude["new"]
    for file, names in manifest["existing_owned_imports"].items():
        data = (ROOT / "kernels/hip/qwen_flash" / file).read_text()
        for name in names:
            assert "using ::lie::hip_quantized::" + name + ";" in data
    report = {"passed": True, "identical_helper_bodies": len(edits),
              "restored_macro_states": len(pushes), "glm_variants": variants,
              "all_other_source_bytes_preserved": True,
              "gpu_execution": False, "numerical_parity_assessed": False,
              "performance_assessed": False}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
