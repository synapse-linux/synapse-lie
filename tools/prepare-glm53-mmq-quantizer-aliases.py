#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Preserve selected GLM MMQ source while aliasing its activation layout."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def overlay(data, manifest, recipe, variant):
    expected = manifest["glm_inputs"][variant]["sha256"]
    if digest(data) != expected:
        raise ValueError("selected GLM MMQ " + variant + " source hash changed")
    edits = [edit for edit in recipe["edits"] if edit["path"].endswith("/mmq.hpp")]
    if len(edits) != 1:
        raise ValueError("expected one MMQ activation layout edit")
    edit = edits[0]
    if digest(edit["old"].encode()) != manifest["layout_sha256"]:
        raise ValueError("original MMQ activation layout hash changed")
    original = data.decode("utf-8")
    if original.count(edit["old"]) != 1:
        raise ValueError("expected one MMQ activation layout definition")
    return original.replace(edit["old"], edit["new"]).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--variant", choices=("base", "q4k_half"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = overlay(args.source.read_bytes(), json.loads(args.manifest.read_text()),
                   json.loads(args.recipe.read_text()), args.variant)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(json.dumps({"variant": args.variant, "only_layout_aliased": True,
                      "overlay_sha256": digest(data)}, sort_keys=True))


if __name__ == "__main__":
    main()
