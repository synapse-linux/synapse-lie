#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Record a matched GPU-masked build pair for the original-Q8 KDA QKV trial."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


OPTION = "LIE_GLM53_KDA_QKV_F16"
EXPECTED_OBJECTS = {
    "session.c.o", "core-bench-chunk.c.o", "lie-bench-chunk.c.o",
    "state-bench.c.o",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def options(build):
    found = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("LIE_GLM53_") and ":BOOL=" in line:
            name, value = line.split(":BOOL=", 1)
            found[name] = value
    return found


def objects(build):
    found = {}
    for path in build.rglob("*.o"):
        parts = path.relative_to(build).parts
        if "CMakeFiles" not in parts:
            continue
        target = parts[parts.index("CMakeFiles") + 1]
        if target.startswith("test_") or target.startswith("synapse-lie-glm53"):
            continue
        found[str(path.relative_to(build))] = digest(path)
    return dict(sorted(found.items()))


def arm(build):
    binary = build / "synapse-lie-bench"
    info = json.loads(subprocess.run(
        [str(binary), "--build-info"], check=True, capture_output=True,
        text=True).stdout)
    if info["mode"] != "ar" or "MTP" not in info["unsupported"]:
        raise ValueError(f"Unexpected binary mode: {build}")
    return {"binary_sha256": digest(binary), "binary_bytes": binary.stat().st_size,
            "build_id": info["build_id"], "objects_sha256": objects(build)}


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
             for key in sorted(a.keys() | b.keys())
             if a.get(key, "OFF") != b.get(key, "OFF")}
    if delta != {OPTION: ["OFF", "ON"]}:
        raise ValueError(f"Unexpected GLM option delta: {delta}")
    control, candidate = arm(args.control_dir), arm(args.candidate_dir)
    ac, bc = control["objects_sha256"], candidate["objects_sha256"]
    if ac.keys() != bc.keys():
        raise ValueError("Object set differs between builds")
    changed = {name.rsplit("/", 1)[-1] for name in ac if ac[name] != bc[name]}
    if changed != EXPECTED_OBJECTS:
        raise ValueError(f"Unexpected object-code delta: {changed}")
    result = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-kda-qkv-f16-codegen.v1",
        "scope": "GPU-masked Release build identity only; no inference or performance claim.",
        "sole_glm_option_delta": delta,
        "changed_objects": sorted(changed),
        "arms": {"control": control, "candidate": candidate},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
