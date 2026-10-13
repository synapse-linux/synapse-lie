#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify the isolated original-IQ2 arithmetic-sign prefill build pair."""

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


LLVM = Path("/opt/rocm/lib/llvm/bin")
SYMBOL = "RoutedF16GEMMKernel<(glm53_qwen_routed::WeightType)16, 128, 128, 2, true"
FIELDS = ("group_segment_fixed_size", "private_segment_fixed_size",
          "sgpr_count", "sgpr_spill_count", "vgpr_count", "vgpr_spill_count")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def command(*args, env=None):
    return subprocess.run(args, check=True, capture_output=True, text=True,
                          env=env).stdout


def inspect(build, temp):
    binary = build / "synapse-lie-bench"
    info = json.loads(command(str(binary), "--build-info", env=os.environ |
                              {"HSA_VISIBLE_DEVICES": "-1"}).splitlines()[0])
    objects = list((build / "CMakeFiles/lie_glm53_qwen_routed.dir").rglob(
        "qwen_routed.hip.cpp.o"))
    if len(objects) != 1:
        raise ValueError("expected one routed HIP object")
    temp.mkdir()
    copy = temp / "routed.o"
    shutil.copyfile(objects[0], copy)
    command(str(LLVM / "llvm-objdump"), "--offloading", str(copy))
    images = list(temp.glob("routed.o.*gfx1151"))
    if len(images) != 1:
        raise ValueError("expected one gfx1151 image")
    image = images[0]
    notes = command(str(LLVM / "llvm-readelf"), "--notes", str(image))
    functions = {}
    with image.open("rb") as stream:
        elf = ELFFile(stream)
        for symbol in elf.get_section_by_name(".symtab").iter_symbols():
            if symbol["st_info"]["type"] != "STT_FUNC" or not symbol["st_size"]:
                continue
            name = command(str(LLVM / "llvm-cxxfilt"), symbol.name).strip()
            section = elf.get_section(symbol["st_shndx"])
            offset = symbol["st_value"] - section["sh_addr"]
            body = section.data()[offset:offset + symbol["st_size"]]
            item = {"bytes": len(body), "body_sha256": digest(body)}
            if SYMBOL in name:
                block = next((part for part in re.split(r"(?=^  - \.args:)",
                             notes, flags=re.M)
                              if f".name:           {symbol.name}" in part), None)
                if block is None:
                    raise ValueError("missing selected-kernel AMD metadata")
                item["resources"] = {
                    field: int(re.search(r"^    \." + field + r":\s+(\d+)",
                                         block, re.M).group(1)) for field in FIELDS}
                asm = command(str(LLVM / "llvm-objdump"), "-d",
                              "--disassemble-symbols=" + symbol.name, str(image))
                item["static_opcodes"] = {
                    key: len(re.findall(r"\b" + key + r"\b", asm)) for key in
                    ("v_mul_lo_u32", "v_bcnt_u32_b32",
                     "v_wmma_f32_16x16x16_f16")}
                item["static_global_load"] = len(re.findall(r"\bglobal_load\w*\b", asm))
            functions[name] = item
    return {"binary_sha256": digest(binary.read_bytes()),
            "binary_bytes": binary.stat().st_size, "build_id": info["build_id"],
            "object_sha256": digest(objects[0].read_bytes()),
            "device_image_sha256": digest(image.read_bytes()), "functions": functions}


def check_signs(source):
    match = re.search(r"GGML_TABLE_BEGIN\(uint64_t, ksigns64, 128\)(.*?)"
                      r"GGML_TABLE_END\(\)", source, re.S)
    table = [int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", match[1])]
    if len(table) != 128:
        raise ValueError("original ggml sign table changed")
    for code, word in enumerate(table):
        signs = code | ((code.bit_count() & 1) << 7)
        def spread(nibble):
            return (((nibble * 0x00204081) & 0x01010101) << 7) & 0xffffffff
        actual = spread(signs & 15) | (spread((signs >> 4) & 15) << 32)
        if actual != (word & 0x8080808080808080):
            raise ValueError(f"sign mask mismatch at {code}")
    return len(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", required=True, type=Path)
    parser.add_argument("--candidate-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    caches = [(path / "CMakeCache.txt").read_text() for path in
              (args.control_dir, args.candidate_dir)]
    options = [{line.split(":", 1)[0]: line.split("=", 1)[1]
                for line in text.splitlines()
                if line.startswith("LIE_GLM53_") and ":BOOL=" in line}
               for text in caches]
    delta = {key: [options[0].get(key), options[1].get(key)]
             for key in options[0].keys() | options[1].keys()
             if options[0].get(key) != options[1].get(key)}
    if delta != {"LIE_GLM53_IQ2_ARITH_SIGNS": ["OFF", "ON"]}:
        raise ValueError(f"unexpected GLM option delta: {delta}")
    for option in ("LIE_GLM53_IQ2_COMPACT_PREFETCH", "LIE_GLM53_IQ2_PAIR_BN128"):
        if any(f"{option}:BOOL=ON" not in text for text in caches):
            raise ValueError(f"required selected option absent: {option}")
    with TemporaryDirectory(prefix="glm53-iq2-arith-signs-") as folder:
        control = inspect(args.control_dir, Path(folder) / "control")
        candidate = inspect(args.candidate_dir, Path(folder) / "candidate")
    old, new = control.pop("functions"), candidate.pop("functions")
    changed = [name for name in old.keys() & new.keys()
               if old[name]["body_sha256"] != new[name]["body_sha256"]]
    if old.keys() != new.keys() or len(changed) != 1 or SYMBOL not in changed[0]:
        raise ValueError(f"unexpected device-code scope: {changed}")
    selected = {"symbol": changed[0], "control": old[changed[0]],
                "candidate": new[changed[0]]}
    for arm in ("control", "candidate"):
        resources = selected[arm]["resources"]
        if any(resources[key] for key in ("private_segment_fixed_size",
                                           "sgpr_spill_count", "vgpr_spill_count")):
            raise ValueError(f"{arm} selected kernel spills")
    source = Path(".deps/glm53-qwen-quant-kernels-v2/ggml-common.h").read_text()
    receipt = {"SPDX-License-Identifier": "MIT",
               "schema": "synapse-lie.glm53-iq2-arith-signs-codegen.v1",
               "option_delta": delta,
               "sign_codes_proven_exact": check_signs(source),
               "selected_kernel": selected, "unchanged_other_device_functions": len(old) - 1,
               "control": control, "candidate": candidate, "gpu_executed": False}
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output),
                      "sha256": digest(args.output.read_bytes())}))


if __name__ == "__main__":
    main()
