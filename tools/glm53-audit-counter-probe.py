#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit the exact gfx1151 instructions in the GLM synthetic counter control."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


LLVM = Path("/opt/rocm/lib/llvm/bin")
NAMES = ("glm53_counter_base", "glm53_counter_valu",
         "glm53_counter_lds", "glm53_counter_load")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    with TemporaryDirectory() as temporary:
        copy = Path(temporary) / "probe"
        shutil.copyfile(args.binary, copy)
        run(str(LLVM / "llvm-objdump"), "--offloading", str(copy))
        images = list(copy.parent.glob("probe.*gfx1151"))
        if len(images) != 1:
            raise ValueError("expected one gfx1151 code object")
        image = images[0]
        notes = run(str(LLVM / "llvm-readelf"), "--notes", str(image))
        symbols = {}
        for name in NAMES:
            asm = run(str(LLVM / "llvm-objdump"), "-d",
                      "--disassemble-symbols=" + name, str(image))
            opcodes = Counter(re.findall(r"^\s+([a-z][a-z0-9_]+)\s", asm,
                                         flags=re.MULTILINE))
            if not opcodes:
                raise ValueError("missing device symbol: " + name)
            block = next((part for part in
                          re.split(r"(?=^  - \.args:)", notes, flags=re.MULTILINE)
                          if f".name:           {name}" in part), None)
            if block is None:
                raise ValueError("missing AMD metadata: " + name)
            resources = {}
            for key in ("group_segment_fixed_size", "private_segment_fixed_size",
                        "vgpr_count", "vgpr_spill_count", "sgpr_spill_count"):
                match = re.search(r"^    \." + key + r":\s+(\d+)",
                                  block, re.MULTILINE)
                if match is None:
                    raise ValueError(f"missing {key} for {name}")
                resources[key] = int(match.group(1))
            symbols[name] = {"opcodes": dict(sorted(opcodes.items())),
                             "resources": resources}
        base = symbols[NAMES[0]]["opcodes"]
        valu = symbols[NAMES[1]]["opcodes"]
        lds = symbols[NAMES[2]]["opcodes"]
        load = symbols[NAMES[3]]["opcodes"]
        assert valu.get("v_add_nc_u32_e32", 0) - base.get("v_add_nc_u32_e32", 0) == 32
        assert lds.get("ds_bpermute_b32", 0) - base.get("ds_bpermute_b32", 0) == 32
        assert load.get("flat_load_b32", 0) - base.get("flat_load_b32", 0) == 32
        assert all(symbols[name]["opcodes"].get("global_store_b32") == 1
                   for name in NAMES)
        assert all(symbols[name]["resources"]["private_segment_fixed_size"] == 0
                   and symbols[name]["resources"]["vgpr_spill_count"] == 0
                   and symbols[name]["resources"]["sgpr_spill_count"] == 0
                   for name in NAMES)
        output = {
            "SPDX-License-Identifier": "MIT",
            "schema": "synapse-lie.glm53-counter-probe-codegen.v1",
            "binary_sha256": sha(args.binary),
            "source_sha256": sha(args.source),
            "gfx1151_image_sha256": sha(image),
            "expected_waves_per_dispatch": 512,
            "isolated_static_opcodes_per_wave": {
                "VALU_extra_v_add_nc_u32_e32": 32,
                "LDS_extra_ds_bpermute_b32": 32,
                "LOAD_extra_flat_load_b32": 32,
            },
            "symbols": symbols,
            "scope": "Synthetic counter calibration only; no model, throughput or bandwidth inference.",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
