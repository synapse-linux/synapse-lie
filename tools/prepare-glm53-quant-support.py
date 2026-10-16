#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare a hash-verified GLM numerical copy with owned common support."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRELUDE_APPEND = """
// Owned numerical support; no model, context or allocator objects.
#include "quantized_support.hpp"
#include "quantized_traits.hpp"
#include "lie/fast_division.h"
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(source, manifest, recipe, support, context_recipe=None):
    if manifest["revision"] != support["source_pin"]:
        raise ValueError("GLM and shared support pins differ")
    files = {}
    for name, expected in manifest["files"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("invalid numerical manifest path")
        data = (source / path).read_bytes()
        if digest(data) != expected:
            raise ValueError("pinned GLM numerical source hash changed: " + name)
        files[name] = data
    original = files["common.hpp"]
    if digest(original) != support["glm_source_common_sha256"]:
        raise ValueError("GLM common numerical support differs")
    text = original.decode("utf-8")
    common_edits = [edit for edit in recipe["edits"]
                    if edit["path"].endswith("/common.hpp")]
    if not common_edits:
        raise ValueError("no shared common support edits")
    for edit in common_edits:
        if text.count(edit["old"]) != 1:
            raise ValueError("shared common support definition differs")
        text = text.replace(edit["old"], edit["new"])
    files["common.hpp"] = text.encode("utf-8")
    files["qfn_mmq_prelude.h"] += PRELUDE_APPEND.encode("utf-8")
    if context_recipe is not None:
        edits = [edit for edit in context_recipe["edits"] if edit["path"].endswith("/common.hpp")]
        if len(edits) != 1 or files["common.hpp"].decode("utf-8") != edits[0]["old"]:
            raise ValueError("selected GLM common context input differs")
        files["common.hpp"] = edits[0]["new"].encode("utf-8")
        files["qfn_mmq_prelude.h"] += b'\n#include "lie/gpu_scratch.h"\n'
    # All format-specific kernels and selected IQ2 base source remain exact.
    for name, expected in manifest["files"].items():
        if name not in ("common.hpp", "qfn_mmq_prelude.h"):
            assert digest(files[name]) == expected
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--support-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-recipe", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_relative_to(ROOT.parents[1]) or not (
            output.is_relative_to(ROOT.parents[1]) or output.is_relative_to(Path("/tmp"))):
        raise ValueError("source must be owned LIE; output must be an owned or temporary build tree")
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("source and generated numerical copy overlap")
    files = prepare(source, json.loads(args.manifest.read_text()),
                    json.loads(args.recipe.read_text()),
                    json.loads(args.support_manifest.read_text()),
                    json.loads(args.context_recipe.read_text()) if args.context_recipe else None)
    for name, data in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            raise ValueError("generated numerical file is a symlink: " + name)
        path.write_bytes(data)
    print(json.dumps({"files": {name: digest(data) for name, data in files.items()},
                      "only_common_and_global_prelude_changed": True,
                      "source_cache_modified": False}, sort_keys=True))


if __name__ == "__main__":
    main()
