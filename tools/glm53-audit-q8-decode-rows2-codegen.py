#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare GPU-masked gfx1151 Q8 decode objects for two-row ownership."""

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


def sha(data):
    return hashlib.sha256(data).hexdigest()


def command(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def options(build):
    return {line.split(":", 1)[0]: line.split("=", 1)[1]
            for line in (build / "CMakeCache.txt").read_text().splitlines()
            if line.startswith("LIE_GLM53_") and ":BOOL=" in line}


def inspect(build, temp):
    objects = list((build / "CMakeFiles/lie_glm53_qwen_quant.dir").rglob(
        "qwen_quant.hip.cpp.o"))
    if len(objects) != 1:
        raise ValueError(f"expected one Qwen quant HIP object in {build}")
    temp.mkdir()
    copy = temp / "quant.o"
    shutil.copyfile(objects[0], copy)
    command(str(LLVM / "llvm-objdump"), "--offloading", str(copy))
    images = list(temp.glob("quant.o.*.hipv4-*gfx1151"))
    if len(images) != 1:
        raise ValueError("expected one gfx1151 device image")
    image = images[0]
    notes = command(str(LLVM / "llvm-readelf"), "--notes", str(image))
    functions = {}
    with image.open("rb") as stream:
        elf = ELFFile(stream)
        for symbol in elf.get_section_by_name(".symtab").iter_symbols():
            if symbol["st_info"]["type"] != "STT_FUNC" or not symbol["st_size"]:
                continue
            name = command(str(LLVM / "llvm-cxxfilt"), symbol.name).strip()
            if "q8_decode_pipeline" not in name:
                continue
            section = elf.get_section(symbol["st_shndx"])
            offset = symbol["st_value"] - section["sh_addr"]
            body = section.data()[offset:offset + symbol["st_size"]]
            block = next((part for part in re.split(r"(?=^  - \.args:)", notes, flags=re.M)
                          if f".name:           {symbol.name}" in part), None)
            if block is None:
                raise ValueError(f"missing AMD metadata for {name}")
            resources = {}
            for field in FIELDS:
                match = re.search(r"^    \." + field + r":\s+(\d+)", block, re.M)
                if match is None:
                    raise ValueError(f"missing {field} for {name}")
                resources[field] = int(match.group(1))
            assembly = command(str(LLVM / "llvm-objdump"), "-d",
                               "--disassemble-symbols=" + symbol.name, str(image))
            opcodes = re.findall(r"^\s*([a-z][a-z0-9_]+)\s", assembly, re.M)
            counts = Counter(opcodes)
            functions[name] = {
                "body_sha256": sha(body), "bytes": len(body), "resources": resources,
                "opcode_sequence_sha256": sha("\n".join(opcodes).encode()),
                "static_instructions": len(opcodes),
                "static_global_load": sum(v for k, v in counts.items() if k.startswith("global_load")),
                "static_scratch_load": sum(v for k, v in counts.items() if "scratch_load" in k),
                "static_scratch_store": sum(v for k, v in counts.items() if "scratch_store" in k),
            }
    return {"object_sha256": sha(objects[0].read_bytes()),
            "device_image_sha256": sha(image.read_bytes()), "functions": functions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    before, after = options(args.control_dir), options(args.candidate_dir)
    delta = {key: [before.get(key, "OFF"), after.get(key, "OFF")]
             for key in sorted(before.keys() | after.keys())
             if before.get(key, "OFF") != after.get(key, "OFF")}
    if delta != {"LIE_GLM53_Q8_DECODE_ROWS2": ["OFF", "ON"]}:
        raise ValueError(f"unexpected option delta: {delta}")
    with TemporaryDirectory(prefix="glm53-q8-rows2-") as directory:
        root = Path(directory)
        control = inspect(args.control_dir, root / "control")
        candidate = inspect(args.candidate_dir, root / "candidate")
    old = control.pop("functions")
    new = candidate.pop("functions")
    added = sorted(new.keys() - old.keys())
    removed = sorted(old.keys() - new.keys())
    selected = [name for name in old if "q8_decode_pipeline<4096u>" in name]
    rows2 = [name for name in added if "q8_decode_pipeline_rows2<4096u>" in name]
    if len(selected) != 1 or len(rows2) != 1 or len(added) != 1 or removed:
        raise ValueError(f"unexpected Q8 device symbols: {selected}, {added}, {removed}")
    changed_shared = [name for name in old.keys() & new.keys()
                      if old[name]["resources"] != new[name]["resources"] or
                      old[name]["opcode_sequence_sha256"] != new[name]["opcode_sequence_sha256"]]
    if changed_shared:
        raise ValueError(f"shared Q8 kernel ISA changed: {changed_shared}")
    result = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-q8-decode-rows2-codegen.v1",
              "scope": "GPU-masked local gfx1151 Release object comparison; no model inference",
              "cmake_option_delta": delta, "control_object": control,
              "candidate_object": candidate, "shared_q8_kernels": len(old),
              "changed_shared_q8_isa": changed_shared,
              "control_name": selected[0], "control_kernel": old[selected[0]],
              "candidate_name": rows2[0], "candidate_kernel": new[rows2[0]],
              "limitations": "Static instructions per CTA do not prove dynamic traffic, numerical equivalence or model speed."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
