#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replace the pinned GLM MMQ numerical body with shared private aliases."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def overlay(data, manifest, compat):
    if digest(data) != manifest["glm_selected_source"]["sha256"]:
        raise ValueError("selected GLM MMQ source differs from the frozen input")
    if digest(compat) != manifest["compat_include_sha256"]:
        raise ValueError("shared MMQ compatibility aliases changed")
    return compat, {"numerical_functions": len(manifest["numerical_functions"]),
                    "host_functions_retained": len(manifest["host_functions"]),
                    "half_output_default": False,
                    "output_sha256": digest(compat)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--compat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, report = overlay(args.source.read_bytes(),
                           json.loads(args.manifest.read_text()), args.compat.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_symlink() or args.output.resolve() == args.source.resolve():
        raise ValueError("generated MMQ output overlaps its input")
    args.output.write_bytes(data)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
