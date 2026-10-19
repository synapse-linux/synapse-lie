#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify shared MMQ activation quantizer and original layout/host preservation."""
import argparse
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "quantizer_overlay", ROOT / "tools/prepare-glm53-mmq-quantizer-aliases.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "third_party/gufo/mmq-quantizer-port.json").read_text())
    recipe = json.loads((ROOT / "adapters/gufo-state/mmq-quantizer-owned-edits.json").read_text())
    ref = ROOT / manifest["reference_directory"]
    for name, digest in manifest["reference_files"].items():
        assert module.digest((ref / name).read_bytes()) == digest, name
    common = (ref / "common.hpp").read_text()
    assert re.search(r"#define WARP_SIZE\s+32\b", common)
    assert re.search(r"#define QK8_1\s+32\b", (ref / "ggml-common.h").read_text())
    owned = (ROOT / "kernels/hip/mmq_quantizer.hpp").read_text()
    layout, kernel = recipe["edits"][1:]
    assert layout["old"] in owned and kernel["old"] in owned
    assert module.digest(layout["old"].encode()) == manifest["layout_sha256"]
    assert module.digest(kernel["old"].encode()) == manifest["kernel_sha256"]
    assert "inline constexpr int QK8_1=32, WARP_SIZE=32;" in owned
    assert not any(s in owned for s in ("ggml_tensor", "ggml_backend", "gufo::"))
    for edit in recipe["edits"]:
        original = (ref / edit["path"].split("/mmq/")[1]).read_text()
        assert original.count(edit["old"]) == 1
        changed = original.replace(edit["old"], edit["new"])
        assert changed.count(edit["new"]) == 1
        assert changed.replace(edit["new"], edit["old"]) == original
    q = manifest["glm_quantizer"]
    data = (ROOT / q["path"]).read_bytes()
    assert module.digest(data) == q["sha256"]
    assert data.decode().strip() == kernel["old"]
    shim = (ROOT / "adapters/hip/mmq-quantizer-compat.inc").read_text()
    assert shim == "// SPDX-License-Identifier: MIT\n" + kernel["new"] + "\n"
    variants = {}
    for variant, source in manifest["glm_inputs"].items():
        data = (ROOT / source["path"]).read_bytes()
        changed = module.overlay(data, manifest, recipe, variant)
        assert changed.decode().replace(layout["new"], layout["old"]).encode() == data
        try:
            module.overlay(data + b"\n", manifest, recipe, variant)
        except ValueError:
            pass
        else:
            raise AssertionError("source drift accepted")
        variants[variant] = module.digest(changed)
    pushes = re.findall(r'#pragma push_macro\("(\w+)"\)', owned)
    pops = re.findall(r'#pragma pop_macro\("(\w+)"\)', owned)
    assert pushes == list(reversed(pops)) and len(pushes) == len(set(pushes))
    report = {"passed": True, "exact_kernel_bytes": len(kernel["old"]),
              "exact_layout_bytes": len(layout["old"]), "glm_variants": variants,
              "host_launch_source_preserved": True, "restored_macro_states": pushes,
              "gpu_execution": False, "numerical_parity_assessed": False,
              "performance_assessed": False}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
