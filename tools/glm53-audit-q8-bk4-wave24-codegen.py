#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare original-Q8 BK4 wave ownership in saved gfx1151 HIP objects."""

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
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} exit {result.returncode}: {result.stderr}")
    return result.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def options(path):
    found = {}
    for line in (path / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("LIE_GLM53_") and ":" in line and "=" in line:
            key, value = line.split("=", 1)
            found[key.split(":", 1)[0]] = value
    return found


def inspect(build, temp, tile):
    objects = list((build / "CMakeFiles/lie_glm53_qwen_dense.dir").rglob(
        "qwen_dense.hip.cpp.o"))
    if len(objects) != 1:
        raise ValueError(f"Expected one dense HIP object in {build}")
    source = objects[0]
    temp.mkdir()
    copy = temp / "dense.o"
    shutil.copyfile(source, copy)
    command(str(LLVM / "llvm-objdump"), "--offloading", str(copy))
    bundles = list(temp.glob("dense.o.*.hipv4-*gfx1151"))
    if len(bundles) != 1:
        raise ValueError("Expected one gfx1151 device image")
    bundle = bundles[0]
    notes = command(str(LLVM / "llvm-readelf"), "--notes", str(bundle))
    found = []
    with bundle.open("rb") as stream:
        elf = ELFFile(stream)
        symbols = elf.get_section_by_name(".symtab")
        for symbol in symbols.iter_symbols():
            if symbol["st_info"]["type"] != "STT_FUNC" or not symbol["st_size"]:
                continue
            demangled = command(str(LLVM / "llvm-cxxfilt"), symbol.name).strip()
            if tile not in demangled:
                continue
            block = next((part for part in re.split(r"(?=^  - \.args:)", notes, flags=re.M)
                          if f".name:           {symbol.name}" in part), None)
            if block is None:
                raise ValueError("Missing AMD metadata for selected Q8 kernel")
            resources = {}
            for field in FIELDS:
                match = re.search(r"^    \." + field + r":\s+(\d+)", block, re.M)
                if match is None:
                    raise ValueError(f"Missing {field}")
                resources[field] = int(match.group(1))
            section = elf.get_section(symbol["st_shndx"])
            offset = symbol["st_value"] - section["sh_addr"]
            body = section.data()[offset:offset + symbol["st_size"]]
            assembly = command(str(LLVM / "llvm-objdump"), "-d",
                               "--disassemble-symbols=" + symbol.name, str(bundle))
            opcodes = Counter(re.findall(r"^\s*([a-z][a-z0-9_]+)\s", assembly, re.M))
            found.append({"demangled": demangled, "function_sha256": sha(body),
                          "function_bytes": len(body), "resources": resources,
                          "static_wmma": sum(v for k, v in opcodes.items() if "wmma" in k),
                          "static_global_load": sum(v for k, v in opcodes.items()
                                                    if k.startswith("global_load")),
                          "static_ds_load": sum(v for k, v in opcodes.items()
                                                if k.startswith("ds_load"))})
    if len(found) != 1:
        raise ValueError(f"Expected one selected Q8 kernel; found {len(found)}")
    return {"object_sha256": sha(source.read_bytes()),
            "device_image_sha256": sha(bundle.read_bytes()), "kernel": found[0]}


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
    if delta != {"LIE_GLM53_Q8_BK4_WAVE24": ["OFF", "ON"]}:
        raise ValueError(f"Unexpected GLM option delta: {delta}")
    with TemporaryDirectory(prefix="glm53-q8-bk4-codegen-") as directory:
        temp = Path(directory)
        control = inspect(args.control_dir, temp / "control",
                          "W8A8BlockedWmmaGEMMKernel<128, 128, 4, 4, 2")
        candidate = inspect(args.candidate_dir, temp / "candidate",
                            "W8A8BlockedWmmaGEMMKernel<128, 128, 4, 2, 4")
    result = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-q8-bk4-wave24-codegen.v1",
              "scope": "GPU-masked local Release -O3 object-code comparison only; no model inference or performance qualification.",
              "cmake_option_delta": delta, "control": control, "candidate": candidate,
              "limitations": "Static registers, spills and instruction counts cannot establish throughput or full-request gain."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
