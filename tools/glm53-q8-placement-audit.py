#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Count original-format Q8_0 weights without opening a model payload."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(catalog_path):
    catalog = json.loads(catalog_path.read_text())
    roles = defaultdict(lambda: {"tensors": 0, "bytes": 0, "ar_bytes": 0})
    all_bytes = ar_bytes = ar_tensors = 0
    q8_tensors = 0
    for tensor in catalog["tensors"]:
        if tensor["type"] != 8:
            continue
        ne = tensor["ne"]
        count = 1
        for extent in ne:
            if not isinstance(extent, int) or extent <= 0:
                raise ValueError("Invalid Q8 tensor extent")
            count *= extent
        if not ne or ne[0] % 32:
            raise ValueError("Invalid Q8_0 row width")
        size = count // 32 * 34
        name = tensor["name"]
        parts = name.split(".")
        layer = int(parts[1]) if parts[0] == "blk" else None
        role = parts[2] if layer is not None else parts[0]
        ar = layer != 45
        entry = roles[role]
        entry["tensors"] += 1
        entry["bytes"] += size
        entry["ar_bytes"] += size if ar else 0
        all_bytes += size
        q8_tensors += 1
        if ar:
            ar_bytes += size
            ar_tensors += 1
    return {
        "schema": "synapse-lie.glm53-q8-placement-audit.v1",
        "scope": "Original-format catalog geometry only; no model payload, GPU allocation, memory counter or performance measurement.",
        "catalog_sha256": catalog["catalog_sha256"],
        "input_file_sha256": sha256(catalog_path),
        "q8_tensors": q8_tensors,
        "q8_bytes": all_bytes,
        "ar_q8_tensors": ar_tensors,
        "ar_q8_bytes": ar_bytes,
        "mtp_only_q8_bytes": all_bytes - ar_bytes,
        "roles": dict(sorted(roles.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.catalog)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
