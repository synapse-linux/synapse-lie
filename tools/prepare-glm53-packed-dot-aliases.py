#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bind identical pinned GLM packed-dot helpers to the owned HIP implementation."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def function(source, name):
    """Locate a definition, including its optional one-line template prefix."""
    pattern = (r"(?:template\s*<[^\n]+>\s*)?static\s+__device__\s+"
               r"__forceinline__\s+\w+\s+" + re.escape(name) + r"\(")
    matches = list(re.finditer(pattern, source))
    if len(matches) != 1:
        raise ValueError("expected one packed-dot definition: " + name)
    start = matches[0].start()
    body = source.index("{", matches[0].end())
    end, depth = body + 1, 1
    while depth and end < len(source):
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    if depth:
        raise ValueError("unterminated packed-dot definition: " + name)
    return start, end


def overlay(data, manifest, variant):
    expected = manifest["glm_inputs"][variant]["sha256"]
    if digest(data) != expected:
        raise ValueError("pinned GLM " + variant + " vecdotq.hpp hash changed")
    original = data.decode("utf-8")
    replacements = []
    for name, expected_body in manifest["functions"].items():
        start, end = function(original, name)
        if digest(original[start:end].encode()) != expected_body:
            raise ValueError("packed-dot definition hash changed: " + name)
        replacements.append((start, end, "using ::lie::hip_quantized::" + name + ";"))
    # Work backwards so byte offsets are stable. All other source, including the
    # selected base or ordered IQ2 wrapper, is preserved without normalization.
    changed = original
    previous = len(original)
    for start, end, replacement in sorted(replacements, reverse=True):
        if end > previous:
            raise ValueError("overlapping packed-dot definitions")
        changed = changed[:start] + replacement + changed[end:]
        previous = start
    return changed.encode("utf-8"), {
        "source_sha256": expected,
        "variant": variant,
        "aliases": len(replacements),
        "only_identical_packed_helpers_replaced": True,
        "iq2_wrapper_unchanged": True,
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
    args.output.write_bytes(data)
    report["overlay_sha256"] = digest(data)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
