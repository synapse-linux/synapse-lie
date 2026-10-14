#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Record the isolated gfx1151 sparse-PV probability-sharing build pair."""

import argparse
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
NAMES = ("latent_qk_stats", "latent_pv", "prepare_pv_probabilities")
FIELDS = ("group_segment_fixed_size", "private_segment_fixed_size",
          "sgpr_count", "sgpr_spill_count", "vgpr_count", "vgpr_spill_count")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def output(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def options(build):
    return {line.split(":", 1)[0]: line.split("=", 1)[1]
            for line in (build / "CMakeCache.txt").read_text().splitlines()
            if line.startswith("LIE_GLM53_") and ":BOOL=" in line}


def inspect(build):
    binary = build / "synapse-lie-bench"
    env = os.environ | {key: "" for key in
                        ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
    identity = json.loads(subprocess.run([binary, "--build-info"], env=env,
                                         check=True, capture_output=True, text=True).stdout)
    objects = list((build / "CMakeFiles/lie_glm53_qwen_latent.dir").rglob(
        "qwen_latent_prefill.hip.cpp.o"))
    if len(objects) != 1:
        raise ValueError(f"expected one latent HIP object in {build}")
    with TemporaryDirectory(prefix="glm53-pv-audit-") as folder:
        copied = Path(folder) / "latent.o"
        shutil.copyfile(objects[0], copied)
        output(str(LLVM / "llvm-objdump"), "--offloading", str(copied))
        images = list(Path(folder).glob("latent.o.*.hipv4-*gfx1151"))
        if len(images) != 1:
            raise ValueError("expected exactly one gfx1151 device image")
        image = images[0]
        notes = output(str(LLVM / "llvm-readelf"), "--notes", str(image))
        functions = {}
        with image.open("rb") as stream:
            elf = ELFFile(stream)
            for symbol in elf.get_section_by_name(".symtab").iter_symbols():
                if symbol["st_info"]["type"] != "STT_FUNC" or not symbol["st_size"]:
                    continue
                name = output(str(LLVM / "llvm-cxxfilt"), symbol.name).strip()
                match = next((key for key in NAMES if f"::{key}(" in name), None)
                if match is None:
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
                    found = re.search(r"^    \." + field + r":\s+(\d+)", block, re.M)
                    if found is None:
                        raise ValueError(f"missing {field} for {name}")
                    resources[field] = int(found.group(1))
                functions[match] = {"body_sha256": digest(body), "bytes": len(body),
                                    "resources": resources}
        return {"binary_sha256": digest(binary.read_bytes()), "binary_bytes": binary.stat().st_size,
                "build_id": identity["build_id"], "device_image_sha256": digest(image.read_bytes()),
                "functions": functions}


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
    if delta != {"LIE_GLM53_PV_PRECOMPUTE_PROBS": ["OFF", "ON"]}:
        raise ValueError(f"unexpected GLM option delta: {delta}")
    control, candidate = inspect(args.control_dir), inspect(args.candidate_dir)
    old, new = control["functions"], candidate["functions"]
    if (set(old) != set(NAMES[:2]) or set(new) != set(NAMES) or
            old["latent_qk_stats"] != new["latent_qk_stats"] or
            old["latent_pv"]["body_sha256"] == new["latent_pv"]["body_sha256"]):
        raise ValueError("unexpected sparse-PV device symbols")
    for kernel in new.values():
        resources = kernel["resources"]
        if (resources["private_segment_fixed_size"] or resources["vgpr_spill_count"] or
                resources["sgpr_spill_count"]):
            raise ValueError("candidate sparse-PV kernel spills")
    receipt = {"SPDX-License-Identifier": "MIT", "schema": "synapse-lie.glm53-pv-precompute-codegen.v1",
               "option_delta": delta, "control": control, "candidate": candidate,
               "extra_workspace_bytes_at_slice64": 64 * 64 * 2112 * 2,
               "gpu_executed": False}
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": digest(args.output.read_bytes())}))


if __name__ == "__main__":
    main()
