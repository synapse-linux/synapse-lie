#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit four-wave original-Q2 down ownership in GPU-masked HIP objects."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from elftools.elf.elffile import ELFFile


LLVM = Path("/opt/rocm/llvm/bin")
FIELDS = ("group_segment_fixed_size", "private_segment_fixed_size",
          "sgpr_count", "sgpr_spill_count", "vgpr_count", "vgpr_spill_count")


def command(*args):
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    return result.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def options(path):
    result = {}
    for line in (path / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("LIE_GLM53_") and ":" in line and "=" in line:
            key, value = line.split("=", 1)
            result[key.split(":", 1)[0]] = value
    return result


def inspect(build, temp):
    objects = list((build / "CMakeFiles/lie_glm53_qwen_routed.dir").rglob(
        "qwen_routed.hip.cpp.o"))
    if len(objects) != 1:
        raise ValueError(f"Expected one routed HIP object in {build}")
    source = objects[0]
    temp.mkdir()
    copy = temp / "routed.o"
    shutil.copyfile(source, copy)
    command(str(LLVM / "llvm-objdump"), "--offloading", str(copy))
    bundles = list(temp.glob("routed.o.*.hipv4-*gfx1151"))
    if len(bundles) != 1:
        raise ValueError("Expected one gfx1151 device image")
    bundle = bundles[0]
    notes = command(str(LLVM / "llvm-readelf"), "--notes", str(bundle))
    functions = {}
    with bundle.open("rb") as stream:
        elf = ELFFile(stream)
        symbols = elf.get_section_by_name(".symtab")
        for symbol in symbols.iter_symbols():
            if symbol["st_info"]["type"] != "STT_FUNC" or not symbol["st_size"]:
                continue
            demangled = command(str(LLVM / "llvm-cxxfilt"), symbol.name).strip()
            section = elf.get_section(symbol["st_shndx"])
            offset = symbol["st_value"] - section["sh_addr"]
            body = section.data()[offset:offset + symbol["st_size"]]
            item = {"body_sha256": sha(body), "bytes": len(body)}
            if "RoutedF16GEMMKernel<" in demangled:
                block = next((part for part in re.split(r"(?=^  - \.args:)", notes, flags=re.M)
                              if f".name:           {symbol.name}" in part), None)
                if block is None:
                    raise ValueError(f"Missing AMD metadata for {demangled}")
                item["resources"] = {}
                for field in FIELDS:
                    match = re.search(r"^    \." + field + r":\s+(\d+)", block, re.M)
                    if match is None:
                        raise ValueError(f"Missing {field} for {demangled}")
                    item["resources"][field] = int(match.group(1))
                assembly = command(str(LLVM / "llvm-objdump"), "-d",
                                   "--disassemble-symbols=" + symbol.name, str(bundle))
                opcode_sequence = re.findall(r"^\s*([a-z][a-z0-9_]+)\s", assembly, re.M)
                opcodes = Counter(opcode_sequence)
                item["opcode_sequence_sha256"] = sha("\n".join(opcode_sequence).encode())
                item["static_wmma"] = sum(v for k, v in opcodes.items() if "wmma" in k)
                item["static_global_load"] = sum(v for k, v in opcodes.items()
                                                 if k.startswith("global_load"))
                item["static_ds_load"] = sum(v for k, v in opcodes.items()
                                             if k.startswith("ds_load"))
                item["static_scratch_load"] = sum(v for k, v in opcodes.items()
                                                  if "scratch_load" in k)
                item["static_scratch_store"] = sum(v for k, v in opcodes.items()
                                                   if "scratch_store" in k)
            functions[demangled] = item
    return {"object_sha256": sha(source.read_bytes()),
            "device_image_sha256": sha(bundle.read_bytes()), "functions": functions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    a, b = options(args.control_dir), options(args.candidate_dir)
    delta = {key: [a.get(key, "OFF"), b.get(key, "OFF")]
             for key in sorted(a.keys() | b.keys())
             if a.get(key, "OFF") != b.get(key, "OFF")}
    if delta != {"LIE_GLM53_Q2_DOWN_WAVE4": ["OFF", "ON"]}:
        raise ValueError(f"Unexpected option delta: {delta}")
    with TemporaryDirectory(prefix="glm53-q2-wave4-") as directory:
        temp = Path(directory)
        control = inspect(args.control_dir, temp / "control")
        candidate = inspect(args.candidate_dir, temp / "candidate")
    old = control.pop("functions")
    new = candidate.pop("functions")
    shared = old.keys() & new.keys()
    altered = [name for name in sorted(shared) if old[name]["body_sha256"] !=
               new[name]["body_sha256"]]
    added = sorted(new.keys() - old.keys())
    removed = sorted(old.keys() - new.keys())
    q2 = [name for name in sorted(shared) if
          "RoutedF16GEMMKernel<(glm53_qwen_routed::WeightType)10, 128, 64, 2," in name
          and ", false, false, true, false, 8>(" in name]
    wave4 = [name for name in added if
             "RoutedF16GEMMKernel<(glm53_qwen_routed::WeightType)10, 128, 64, 2," in name
             and ", false, false, true, false, 4>(" in name]
    if len(q2) != 1:
        raise ValueError(f"Expected one selected Q2 down control; found {len(q2)}")
    if len(added) != 1 or not wave4:
        raise ValueError(f"Expected one added Q2 wave4 kernel: {added}")
    if removed:
        raise ValueError(f"Unexpected removed device functions: {removed}")
    changed_isa = [name for name in altered if
                   old[name].get("opcode_sequence_sha256") !=
                   new[name].get("opcode_sequence_sha256") or
                   old[name].get("resources") != new[name].get("resources")]
    if changed_isa:
        raise ValueError(f"Unexpected resource/opcode changes: {changed_isa}")
    result = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-q2-wave4-codegen.v1",
              "scope": "GPU-masked local gfx1151 Release object comparison; no model inference",
              "cmake_option_delta": delta, "control_object": control,
              "candidate_object": candidate, "shared_functions": len(shared),
              "byte_different_shared_functions": altered,
              "resource_or_opcode_different_shared_functions": changed_isa,
              "control_kernel": old[q2[0]], "candidate_kernel": new[wave4[0]],
              "control_name": q2[0], "candidate_name": wave4[0],
              "limitations": "Static resource and instruction counts do not prove numerical equivalence or full-request speed."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
