#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Count source-level GLM WMMA refinement launches without running a GPU."""

import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHUNK = 2048
LAYERS = 11
CAPS = (64, 128, 256, 512, 1024, 2048, 4096)
PROMPTS = (16384, 131072, 262144, 1048576)


def source_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source():
    batch = (ROOT / "src/models/glm53/dsa_batch.hip.inc").read_text()
    kernel = (ROOT / "src/models/glm53/index_scores_wmma.hip.inc").read_text()
    cmake = (ROOT / "cmake/glm53/CMakeLists.txt").read_text()
    required = (
        r"const unsigned refine_x=std::min<unsigned>\(\(key_rows\+7\)/8,\s*LIE_GLM53_INDEX_REFINE_CTA_CAP\);",
        r"dim3\(refine_x,count\),dim3\(256\)",
        r"dim3\(std::min<unsigned>\(\(\(position\+tokens\)/4\+7\)/8,\s*LIE_GLM53_INDEX_REFINE_CTA_CAP\),tokens\)",
        r"dim3\(scorer_x,\(count\+15\)/16\),dim3\(32\)",
    )
    if any(re.search(pattern, batch) is None for pattern in required):
        raise RuntimeError("GLM WMMA launch geometry changed; revise this audit")
    if "set(LIE_GLM53_INDEX_REFINE_CTA_CAP 1024 CACHE STRING" not in cmake or \
       "^(128|256|512|1024)$" not in cmake:
        raise RuntimeError("GLM WMMA refinement cap contract changed; revise this audit")
    if "row=blockIdx.x*8+wave;row<visible/4;row+=gridDim.x*8" not in kernel:
        raise RuntimeError("GLM refinement row ownership changed; revise this audit")
    return {
        "cmake/glm53/CMakeLists.txt": source_sha(ROOT / "cmake/glm53/CMakeLists.txt"),
        "src/models/glm53/dsa_batch.hip.inc": source_sha(ROOT / "src/models/glm53/dsa_batch.hip.inc"),
        "src/models/glm53/index_scores_wmma.hip.inc": source_sha(ROOT / "src/models/glm53/index_scores_wmma.hip.inc"),
    }


def grid(rows, cap):
    return min((rows + 7) // 8, cap)


def count(prompt, cap):
    refine = score = 0
    for end in range(2 * CHUNK, prompt + 1, CHUNK):
        rows = end // 4
        refine += LAYERS * CHUNK * grid(rows, cap)
        # The 512-query score path has four launches per 2K chunk, but
        # its total y dimension is still 2K / 16.
        score += LAYERS * (CHUNK // 16) * ((rows + 15) // 16)
    rows = prompt // 4
    gx = grid(rows, cap)
    return {
        "refine_ctas": refine,
        "wmma_score_ctas": score,
        "refine_over_score_ctas": round(refine / score, 6),
        "last_query_grid_x": gx,
        "last_query_rows_per_wave_max": (rows + gx * 8 - 1) // (gx * 8),
        "last_query_minimum_exact_rows_per_cta_mean": round(512 / gx, 6),
    }


def check_ownership():
    for rows in (1, 8, 9, 512, 4096, 8192, 32768, 65536, 262144):
        for cap in CAPS:
            gx = grid(rows, cap)
            covered = bytearray(rows)
            for block in range(gx):
                for wave in range(8):
                    for row in range(block * 8 + wave, rows, gx * 8):
                        covered[row] += 1
            if any(hit != 1 for hit in covered):
                raise AssertionError(f"row coverage failed: rows={rows} cap={cap}")


def main():
    hashes = check_source()
    check_ownership()
    result = {
        "schema": "synapse-lie.glm53-index-refine-grid-audit.v2",
        "scope": "Source launch counts for 2K-aligned WMMA sparse prefill and 11 DSA layers; no GPU execution, candidate count, DRAM traffic, or speed claim",
        "source_sha256": hashes,
        "current_cap": 1024,
        "selectable_caps": [128, 256, 512, 1024],
        "fixture_only_caps": [64],
        "analytical_only_caps": [2048, 4096],
        "prompts": {},
    }
    for prompt in PROMPTS:
        result["prompts"][str(prompt)] = {str(cap): count(prompt, cap) for cap in CAPS}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
