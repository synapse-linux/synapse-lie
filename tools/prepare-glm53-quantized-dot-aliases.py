#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bind exact GLM encoded-format dot wrappers, preserving its IQ2 variant."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "packed_dot", Path(__file__).with_name("prepare-glm53-packed-dot-aliases.py"))
packed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packed)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def overlay(data, manifest, variant):
    if digest(data) != manifest["glm_inputs"][variant]["packed_alias_sha256"]:
        raise ValueError("pinned packed-alias GLM input changed: " + variant)
    source = data.decode("utf-8")
    replacements = []
    for name, expected in manifest["functions"].items():
        if name == "vec_dot_iq2_xxs_q8_1":
            expected = manifest["glm_iq2_" + variant + "_sha256"]
            owner = "::lie::hip_dot::iq2_" + variant
        else:
            owner = "::lie::hip_dot"
        start, end = packed.function(source, name)
        if digest(source[start:end].encode()) != expected:
            raise ValueError("encoded-format dot body changed: " + name)
        replacements.append((start, end, "using " + owner + "::" + name + ";"))
    changed = source
    previous = len(source)
    for start, end, replacement in sorted(replacements, reverse=True):
        if end > previous:
            raise ValueError("overlapping encoded-format dot definitions")
        changed = changed[:start] + replacement + changed[end:]
        previous = start
    return changed.encode("utf-8"), {
        "variant": variant,
        "aliases": len(replacements),
        "only_format_dot_definitions_changed": True,
        "iq2_base_and_ordered_remain_distinct": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--variant", choices=("base", "ordered"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, report = overlay(args.source.read_bytes(),
                           json.loads(args.manifest.read_text()), args.variant)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_symlink() or args.output.resolve() == args.source.resolve():
        raise ValueError("generated output overlaps input or is a symlink")
    args.output.write_bytes(data)
    report["output_sha256"] = digest(data)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
