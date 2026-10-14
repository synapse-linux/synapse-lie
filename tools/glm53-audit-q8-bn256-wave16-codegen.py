#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pin a GPU-masked original-Q8 BN256/BN128 bench build pair."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
from tempfile import TemporaryDirectory

from elftools.elf.elffile import ELFFile


ROOT = Path(__file__).resolve().parents[1]
COMMON = runpy.run_path(str(ROOT / "tools/glm53-audit-q8-bk4-wave24-codegen.py"))
INSPECT = COMMON["inspect"]
OPTIONS = COMMON["options"]
LLVM = COMMON["LLVM"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dense_object(build):
    objects = list((build / "CMakeFiles/lie_glm53_qwen_dense.dir").rglob(
        "qwen_dense.hip.cpp.o"))
    if len(objects) != 1:
        raise ValueError(f"Expected one dense object in {build}; found {len(objects)}")
    return objects[0]


def function_bodies(build, temp):
    temp.mkdir()
    source = dense_object(build)
    copy = temp / "dense.o"
    shutil.copyfile(source, copy)
    subprocess.run([str(LLVM / "llvm-objdump"), "--offloading", str(copy)],
                   check=True, capture_output=True)
    bundles = list(temp.glob("dense.o.*.hipv4-*gfx1151"))
    if len(bundles) != 1:
        raise ValueError("Expected one gfx1151 device image")
    bodies = {}
    with bundles[0].open("rb") as stream:
        elf = ELFFile(stream)
        symbols = elf.get_section_by_name(".symtab")
        for symbol in symbols.iter_symbols():
            if symbol["st_info"]["type"] != "STT_FUNC" or not symbol["st_size"]:
                continue
            section = elf.get_section(symbol["st_shndx"])
            offset = symbol["st_value"] - section["sh_addr"]
            body = section.data()[offset:offset + symbol["st_size"]]
            bodies[symbol.name] = hashlib.sha256(body).hexdigest()
    return bodies


def identity(build):
    executable = build / "synapse-lie-bench"
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
               CUDA_VISIBLE_DEVICES="-1")
    result = subprocess.run([str(executable), "--build-info"], check=True,
                            capture_output=True, text=True, env=env)
    row = json.loads(result.stdout)
    if row.get("program") != "synapse-lie-bench":
        raise ValueError("Unexpected bench identity")
    return {"path": str(executable), "sha256": digest(executable),
            "bytes": executable.stat().st_size, "build_id": row["build_id"],
            "identity_exit_code": result.returncode}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    control_options, candidate_options = OPTIONS(args.control_dir), OPTIONS(args.candidate_dir)
    delta = {key: [control_options.get(key, "OFF"), candidate_options.get(key, "OFF")]
             for key in sorted(control_options.keys() | candidate_options.keys())
             if control_options.get(key, "OFF") != candidate_options.get(key, "OFF")}
    expected = {"LIE_GLM53_Q8_BK4_BN256_WAVE16": ["OFF", "ON"]}
    if delta != expected:
        raise ValueError(f"Unexpected GLM option delta: {delta}")
    with TemporaryDirectory(prefix="glm53-q8-bn256-audit-") as directory:
        temp = Path(directory)
        kernels = {}
        for output, suffix in (("f32_output", "false, false"),
                               ("f16_output", "false, true")):
            kernels[output] = {
                "control": INSPECT(args.control_dir, temp / f"control-{output}",
                                   f"W8A8BlockedWmmaGEMMKernel<128, 128, 4, 4, 2, {suffix}>"),
                "candidate": INSPECT(args.candidate_dir, temp / f"candidate-{output}",
                                     f"W8A8BlockedWmmaGEMMKernel<128, 256, 4, 4, 4, {suffix}>"),
            }
        before = function_bodies(args.control_dir, temp / "control-functions")
        after = function_bodies(args.candidate_dir, temp / "candidate-functions")
    common = before.keys() & after.keys()
    isolation = {"control_functions": len(before), "candidate_functions": len(after),
                 "identical_common_functions": sum(before[key] == after[key] for key in common),
                 "changed_common_functions": sum(before[key] != after[key] for key in common),
                 "removed_functions": len(before.keys() - after.keys()),
                 "added_functions": len(after.keys() - before.keys())}
    if isolation != {"control_functions": 12, "candidate_functions": 14,
                     "identical_common_functions": 12, "changed_common_functions": 0,
                     "removed_functions": 0, "added_functions": 2}:
        raise ValueError(f"Dense device image changed outside two BK4 kernels: {isolation}")
    out = {"SPDX-License-Identifier": "MIT",
           "schema": "synapse-lie.glm53-q8-bn256-wave16-codegen.v1",
           "scope": "GPU-masked local gfx1151 Release builds and device-code inspection only; no inference or performance qualification",
           "option_delta": delta, "function_isolation": isolation,
           "executables": {"control": identity(args.control_dir),
                           "candidate": identity(args.candidate_dir)},
           "kernels": kernels,
           "source_sha256": {name: digest(ROOT / name) for name in (
               "cmake/glm53/CMakeLists.txt", "cmake/glm53/KyojinCandidate.cmake",
               "src/models/glm53/qwen_dense.hip.cpp",
               "src/models/glm53/w8a8_port.hip.inc")},
           "limitations": "Compilation, static resources and isolated device changes do not establish GPU launch feasibility, numerical equivalence or full-request PP/TG."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
