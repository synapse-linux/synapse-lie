#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare the two frozen Q2 down epilogue index maps without a GPU."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = {
    "src/models/glm53/qwen_routed.hip.cpp": "13ecd08c843e455e4c04809dcbd9afb6d368b0522af5fcfdc1be5021761bf332",
    "src/models/glm53/qwen_routed_body.hip.inc": "bf47cb344250dac76b0d08ec48362efd7dbf9375936946d61ac70eb0c2115ac4",
    "src/models/glm53/batch.hip.inc": "638ce0f77a30ce471e7a3aa9488f36a5e14d546c2e3d5a9adaa9049543f8d2aa",
    "src/models/glm53/prefill.inc": "2b0d46794dbcc4fa5e82f0e2ffe33674bbe9590663df339e0fde43cbadb8e563",
}
BM = 128


def wave_epilogue(bn):
    """F32 epilogue: wave-local 16x16 LDS tile and eight scatters."""
    result = {}
    for wave in range(8):
        for j in range(bn // 16):
            scratch = {}
            for lane in range(32):
                sub_lane, half_id = lane & 15, lane >> 4
                for l in range(8):
                    offset = sub_lane * 16 + 2 * l + half_id
                    assert offset not in scratch
                    scratch[offset] = (wave, lane, j, l)
            assert len(scratch) == 256
            for s in range(8):
                for lane in range(32):
                    flat = s * 32 + lane
                    source = scratch[flat]
                    destination = (j * 16 + (flat >> 4), wave * 16 + (flat & 15))
                    assert source not in result
                    result[source] = destination
    return result


def half_line_epilogue(bn):
    """BN>=48 half epilogue: CTA-wide LDS tile and F16 pairs."""
    assert bn >= 48
    result = {}
    stride = BM + 2
    for j in range(bn // 16):
        scratch = {}
        for wave in range(8):
            for lane in range(32):
                sub_lane, half_id = lane & 15, lane >> 4
                for l in range(8):
                    offset = sub_lane * stride + wave * 16 + 2 * l + half_id
                    assert offset not in scratch
                    scratch[offset] = (wave, lane, j, l)
        assert len(scratch) == 16 * BM
        for round_index in range(16 * BM // (256 * 2)):
            for tid in range(256):
                flat = (round_index * 256 + tid) * 2
                token_row, output_row = divmod(flat, BM)
                for pair_lane in (0, 1):
                    source = scratch[token_row * stride + output_row + pair_lane]
                    destination = (j * 16 + token_row, output_row + pair_lane)
                    assert source not in result
                    result[source] = destination
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    for name, expected in SOURCE_SHA256.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    checks = []
    for bn in (16, 32, 48):
        control = wave_epilogue(bn)
        candidate = half_line_epilogue(bn) if bn >= 48 else wave_epilogue(bn)
        assert control == candidate and len(control) == bn * BM
        assert len(set(control.values())) == len(control)
        for tokens, rows in ((bn, BM), (bn - 1, BM - 1), (1, 1)):
            a = {src: dst for src, dst in control.items() if dst[0] < tokens and dst[1] < rows}
            b = {src: dst for src, dst in candidate.items() if dst[0] < tokens and dst[1] < rows}
            assert a == b and len(a) == tokens * rows
        checks.append({"bn": bn, "accumulator_elements": len(control),
                       "distinct_destinations": len(set(control.values())),
                       "masked_edges_checked": 3,
                       "independent_epilogue_maps": bn >= 48,
                       "identical_layout": True})
    chunk_tokens, top_k, hidden = 2048, 8, 4096
    allocation = chunk_tokens * top_k * hidden * 4
    result = {
        "schema": "synapse-lie.glm53-q2-half-layout-audit.v2",
        "source_sha256": SOURCE_SHA256,
        "checks": checks,
        "f32_output_allocation_bytes": allocation,
        "f16_written_prefix_bytes": allocation // 2,
        "maximum_saved_write_bytes_per_full_chunk": allocation // 2,
        "scope": "Source index mapping only; no GPU result, numeric equivalence or rate claim",
        "prior_receipt": "glm53-q2-half-layout-audit-r1.json was tautological and is superseded",
        "exit_code": 0,
    }
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
