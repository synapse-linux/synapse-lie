#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit matched GPU-masked GLM sparse-PV output-split builds."""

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


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    return result.stdout


def digest(data):
    return hashlib.sha256(data).hexdigest()


def options(build):
    found = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("LIE_GLM53_") and ":" in line and "=" in line:
            key, value = line.split("=", 1)
            found[key.split(":", 1)[0]] = value
    return found


def objects(build):
    return {str(path.relative_to(build)): digest(path.read_bytes())
            for path in sorted(build.rglob("*.o")) if "CMakeFiles" in path.parts}


def inspect(build, temp):
    source = next((build / "CMakeFiles/lie_glm53_qwen_latent.dir").rglob(
        "qwen_latent_prefill.hip.cpp.o"))
    temp.mkdir()
    copy = temp / "latent.o"
    shutil.copyfile(source, copy)
    run(str(LLVM / "llvm-objdump"), "--offloading", str(copy))
    bundles = list(temp.glob("latent.o.*.hipv4-*gfx1151"))
    if len(bundles) != 1:
        raise ValueError("Expected one gfx1151 device image")
    bundle = bundles[0]
    notes = run(str(LLVM / "llvm-readelf"), "--notes", str(bundle))
    found = []
    unaffected = {}
    with bundle.open("rb") as stream:
        elf = ELFFile(stream)
        for symbol in elf.get_section_by_name(".symtab").iter_symbols():
            if symbol["st_info"]["type"] != "STT_FUNC" or not symbol["st_size"]:
                continue
            name = run(str(LLVM / "llvm-cxxfilt"), symbol.name).strip()
            if any(f"glm53_qwen_latent::{item}(" in name for item in
                   ("narrow_scaled_query", "latent_qk_stats")):
                section = elf.get_section(symbol["st_shndx"])
                offset = symbol["st_value"] - section["sh_addr"]
                unaffected[name.split("(", 1)[0]] = digest(
                    section.data()[offset:offset + symbol["st_size"]])
            if "glm53_qwen_latent::latent_pv(" not in name:
                continue
            block = next((part for part in re.split(r"(?=^  - \.args:)", notes, flags=re.M)
                          if f".name:           {symbol.name}" in part), None)
            if block is None:
                raise ValueError("Missing AMD sparse-PV metadata")
            resources = {}
            for field in FIELDS:
                match = re.search(r"^    \." + field + r":\s+(\d+)", block, re.M)
                if match is None:
                    raise ValueError(f"Missing {field}")
                resources[field] = int(match.group(1))
            section = elf.get_section(symbol["st_shndx"])
            offset = symbol["st_value"] - section["sh_addr"]
            body = section.data()[offset:offset + symbol["st_size"]]
            assembly = run(str(LLVM / "llvm-objdump"), "-d",
                           "--disassemble-symbols=" + symbol.name, str(bundle))
            opcodes = Counter(re.findall(r"^\s*([a-z][a-z0-9_]+)\s", assembly, re.M))
            found.append({"demangled": name, "function_sha256": digest(body),
                          "function_bytes": len(body), "resources": resources,
                          "static_wmma": sum(v for k, v in opcodes.items() if "wmma" in k),
                          "static_global_load": sum(v for k, v in opcodes.items()
                                                    if k.startswith("global_load")),
                          "static_ds_load": sum(v for k, v in opcodes.items()
                                                if k.startswith("ds_load"))})
    if len(found) != 1:
        raise ValueError(f"Expected one sparse PV kernel, found {len(found)}")
    if len(unaffected) != 2:
        raise ValueError("Missing QK or query-narrowing device function")
    build_info = json.loads(run(str(build / "synapse-lie-bench"), "--build-info"))
    return {"binary_sha256": digest((build / "synapse-lie-bench").read_bytes()),
            "binary_bytes": (build / "synapse-lie-bench").stat().st_size,
            "build_id": build_info["build_id"], "objects_sha256": objects(build),
            "kernel": found[0], "unaffected_function_sha256": unaffected,
            "device_image_sha256": digest(bundle.read_bytes())}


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
             for key in sorted(a.keys() | b.keys()) if a.get(key, "OFF") != b.get(key, "OFF")}
    if delta != {"LIE_GLM53_PV_OSPLIT2": ["OFF", "ON"]}:
        raise ValueError(f"Unexpected GLM option delta: {delta}")
    with TemporaryDirectory(prefix="glm53-pv-osplit-") as directory:
        temporary = Path(directory)
        control = inspect(args.control_dir, temporary / "control")
        candidate = inspect(args.candidate_dir, temporary / "candidate")
    if control["kernel"]["resources"]["vgpr_spill_count"] or candidate["kernel"]["resources"]["vgpr_spill_count"]:
        raise ValueError("Sparse PV register spill in matched build pair")
    if control["unaffected_function_sha256"] != candidate["unaffected_function_sha256"]:
        raise ValueError("QK or query-narrowing device code changed")
    result = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-pv-osplit-codegen.v1",
              "scope": "GPU-masked local Release object-code audit only; no model inference or performance claim.",
              "sole_glm_option_delta": delta, "arms": {"control": control, "candidate": candidate}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
