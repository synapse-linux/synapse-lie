#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check that the ordered-IQ2 overlay changes only original-IQ2 decode ISA."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from elftools.elf.elffile import ELFFile


LLVM = Path("/opt/rocm/llvm/bin")
FIELDS = ("group_segment_fixed_size", "private_segment_fixed_size",
          "sgpr_count", "sgpr_spill_count", "vgpr_count", "vgpr_spill_count")


def run(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def options(build):
    result = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("LIE_GLM53_") and ":" in line and "=" in line:
            key, value = line.split("=", 1)
            result[key.split(":", 1)[0]] = value
    return result


def binary_identity(build):
    binary = build / "synapse-lie-bench"
    if not binary.is_file():
        raise ValueError(f"Missing complete benchmark binary: {binary}")
    output = subprocess.run([str(binary), "--build-info"], check=True,
                            capture_output=True, text=True,
                            env=os.environ | {"HSA_VISIBLE_DEVICES": "-1"}).stdout
    row = json.loads(output.splitlines()[0])
    if row.get("event") != "identity" or not row.get("build_id"):
        raise ValueError(f"Missing benchmark build identity: {binary}")
    return {"binary_sha256": sha(binary.read_bytes()), "build_id": row["build_id"],
            "bytes": binary.stat().st_size, "path": str(binary)}


def inspect(build, temp):
    objects = list((build / "CMakeFiles/lie_glm53_qwen_quant.dir").rglob(
        "qwen_quant.hip.cpp.o"))
    if len(objects) != 1:
        raise ValueError(f"Expected one quant HIP object in {build}")
    temp.mkdir()
    copy = temp / "quant.o"
    shutil.copyfile(objects[0], copy)
    run(str(LLVM / "llvm-objdump"), "--offloading", str(copy))
    bundles = list(temp.glob("quant.o.*.hipv4-*gfx1151"))
    if len(bundles) != 1:
        raise ValueError("Expected one gfx1151 device image")
    bundle = bundles[0]
    notes = run(str(LLVM / "llvm-readelf"), "--notes", str(bundle))
    functions = {}
    with bundle.open("rb") as stream:
        elf = ELFFile(stream)
        for symbol in elf.get_section_by_name(".symtab").iter_symbols():
            if symbol["st_info"]["type"] != "STT_FUNC" or not symbol["st_size"]:
                continue
            name = run(str(LLVM / "llvm-cxxfilt"), symbol.name).strip()
            section = elf.get_section(symbol["st_shndx"])
            offset = symbol["st_value"] - section["sh_addr"]
            body = section.data()[offset:offset + symbol["st_size"]]
            item = {"body_sha256": sha(body), "bytes": len(body)}
            if "mul_mat_vec_q_moe<" in name or "Q2DownRowsKernel<" in name:
                block = next((part for part in re.split(r"(?=^  - \.args:)",
                        notes, flags=re.M) if f".name:           {symbol.name}" in part), None)
                if block is None:
                    raise ValueError(f"Missing AMD metadata for {name}")
                item["resources"] = {}
                for field in FIELDS:
                    match = re.search(r"^    \." + field + r":\s+(\d+)", block, re.M)
                    if match is None:
                        raise ValueError(f"Missing {field} for {name}")
                    item["resources"][field] = int(match.group(1))
                assembly = run(str(LLVM / "llvm-objdump"), "-d",
                               "--disassemble-symbols=" + symbol.name, str(bundle))
                opcodes = Counter(re.findall(r"^\s*([a-z][a-z0-9_]+)\s", assembly, re.M))
                item["static_opcodes"] = dict(sorted(opcodes.items()))
            functions[name] = item
    return {"object_sha256": sha(objects[0].read_bytes()),
            "device_image_sha256": sha(bundle.read_bytes()), "functions": functions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", required=True, type=Path)
    parser.add_argument("--candidate-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    a, b = options(args.control_dir), options(args.candidate_dir)
    delta = {key: [a.get(key, "OFF"), b.get(key, "OFF")]
             for key in sorted(a.keys() | b.keys()) if a.get(key, "OFF") != b.get(key, "OFF")}
    if delta != {"LIE_GLM53_IQ2_ORDERED_DECODE": ["OFF", "ON"]}:
        raise ValueError(f"Unexpected option delta: {delta}")
    with TemporaryDirectory(prefix="glm53-iq2-ordered-") as directory:
        temp = Path(directory)
        control = inspect(args.control_dir, temp / "control")
        candidate = inspect(args.candidate_dir, temp / "candidate")
    old, new = control.pop("functions"), candidate.pop("functions")
    added, removed = sorted(new.keys() - old.keys()), sorted(old.keys() - new.keys())
    altered = [name for name in sorted(old.keys() & new.keys())
               if old[name]["body_sha256"] != new[name]["body_sha256"]]
    expected = [name for name in old if
                "mul_mat_vec_q_moe<(glm53_qwen::ggml_type)16, 1, false>" in name or
                "Q2DownRowsKernel<(glm53_qwen::ggml_type)16, 4, false>" in name]
    if added or removed or sorted(altered) != sorted(expected) or len(expected) != 2:
        raise ValueError(f"Unexpected device ISA scope: altered={altered}, "
                         f"expected={expected}, added={added}, removed={removed}")
    for name in expected:
        if old[name]["resources"]["vgpr_spill_count"] or new[name]["resources"]["vgpr_spill_count"]:
            raise ValueError(f"VGPR spill in {name}")
        if old[name]["resources"]["sgpr_spill_count"] or new[name]["resources"]["sgpr_spill_count"]:
            raise ValueError(f"SGPR spill in {name}")
    result = {"SPDX-License-Identifier": "MIT", "schema": "synapse-lie.glm53-iq2-ordered-codegen.v1",
              "scope": "GPU-masked local gfx1151 Release objects, no model inference",
              "option_delta": delta, "control_object": control, "candidate_object": candidate,
              "shared_device_functions": len(old.keys() & new.keys()),
              "changed_device_functions": {name: {"control": old[name], "candidate": new[name]}
                                           for name in expected},
              "unchanged_other_device_functions": len(old) - len(expected),
              "control": binary_identity(args.control_dir),
              "candidate": binary_identity(args.candidate_dir)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
