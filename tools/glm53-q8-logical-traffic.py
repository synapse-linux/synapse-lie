#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Calculate packed Q8 tensor bytes visited by saved GLM decode roles."""

import argparse
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROLE_SOURCE = ROOT / "include/lie/glm53_roles.def"
FORMAT_SOURCE = ROOT / "src/models/glm53/gpu_buffer_checks.hip.inc"
LAUNCH_SOURCE = ROOT / "src/models/glm53/qwen_quant.hip.cpp"
VECTOR_SOURCE = ROOT / ".deps/glm53-qwen-quant-kernels-v2/vector.inc"
DOT_SOURCE = ROOT / ".deps/glm53-qwen-quant-kernels-v2/vecdotq.hpp"
COMMON_SOURCE = ROOT / ".deps/glm53-qwen-quant-kernels-v2/common.hpp"
ROLE_NAMES = {
    "DSA_output": ("ATTN_OUTPUT",),
    "KDA_output": ("KDA_OUTPUT",),
    "KDA_V": ("KDA_V",),
    "vocabulary_head": ("OUTPUT",),
    "shared_FFN_gate": ("FFN_GATE_SHEXP",),
    "shared_FFN_up": ("FFN_UP_SHEXP",),
    "shared_FFN_down": ("FFN_DOWN_SHEXP",),
    "DSA_Q_B": ("ATTN_Q_B",),
    "dense_FFN_gate": ("FFN_GATE",),
    "dense_FFN_up": ("FFN_UP",),
    "dense_FFN_down": ("FFN_DOWN",),
    "DSA_K_B_heads": ("ATTN_K_B",),
    "KDA_F_A_G_A": ("KDA_F_A", "KDA_G_A"),
    "KDA_F_B": ("KDA_F_B",),
    "KDA_G_B": ("KDA_G_B",),
    "DSA_V_B_heads": ("ATTN_V_B",),
    "DSA_Q_A": ("ATTN_Q_A",),
    "KDA_beta": ("KDA_BETA",),
    "DSA_KV_A_MQA": ("ATTN_KV_A_MQA",),
}
ROLE_RE = re.compile(
    r'^GLM_ROLE\((\w+),\s*"[^"]+",\s*\w+,\s*(\d+),\s*(\d+),\s*'
    r'(\d+),\s*(\d+),\s*(\d+)\)', re.MULTILINE)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def analyze(role_result):
    catalog = {name: tuple(map(int, (type_id, rank, k, m, banks)))
               for name, type_id, rank, k, m, banks in
               ROLE_RE.findall(ROLE_SOURCE.read_text())}
    roles = role_result["roles"]
    if set(roles) != set(ROLE_NAMES) or sum(r["calls"] for r in roles.values()) != 56320:
        raise ValueError("Saved Q8 role inventory changed")
    long_roles = [name for name, role in roles.items()
                  if role["maximum"]["duration_ns"] > 10_000_000]
    if long_roles != ["DSA_output"]:
        raise ValueError(f"Unexpected Q8 calls over 10 ms: {long_roles}")
    if "case 8:return n%32 ? 0 : static_cast<size_t>(n/32)*34;" not in FORMAT_SOURCE.read_text():
        raise ValueError("Original Q8_0 row-byte rule changed")
    result_roles = {}
    for name, tensor_names in ROLE_NAMES.items():
        shapes = [catalog[tensor] for tensor in tensor_names]
        if any(shape != shapes[0] for shape in shapes):
            raise ValueError(f"Combined role has different tensor geometries: {name}")
        type_id, rank, k, m, bank_dim = shapes[0]
        if type_id != 8 or rank not in (2, 3) or k % 32:
            raise ValueError(f"Unexpected original Q8 tensor: {name}")
        banks = bank_dim if rank == 3 else 1
        if banks < 1:
            raise ValueError(f"Missing head bank count: {name}")
        bytes_per_call = banks * m * (k // 32) * 34
        calls = roles[name]["calls"]
        elapsed = roles[name]["sum_ns"]
        excluded_calls = 0
        if name == "DSA_output":
            # The one >10 ms Q8 dispatch in this saved decode trace.
            elapsed -= roles[name]["maximum"]["duration_ns"]
            excluded_calls = 1
        useful_bytes = (calls - excluded_calls) * bytes_per_call
        result_roles[name] = {
            "tensor_roles": tensor_names, "k": k, "m": m, "banks": banks,
            "calls": calls, "packed_bytes_per_call": bytes_per_call,
            "all_calls_packed_bytes": calls * bytes_per_call,
            "diagnostic_excluded_calls": excluded_calls,
            "below_10ms_packed_bytes": useful_bytes,
            "below_10ms_kernel_ns": elapsed,
            "logical_packed_bytes_per_ns": useful_bytes / elapsed,
        }
    stable_ns = sum(r["below_10ms_kernel_ns"] for r in result_roles.values())
    if stable_ns != 4252229851:
        raise ValueError("Diagnostic Q8 role sum differs from paired family audit")
    sources = (ROLE_SOURCE, FORMAT_SOURCE, LAUNCH_SOURCE,
               VECTOR_SOURCE, DOT_SOURCE, COMMON_SOURCE)
    return {
        "schema": "synapse-lie.glm53-q8-logical-traffic.v1",
        "scope": "Offline original-Q8_0 packed tensor footprint visited by saved .155 16K/TG128 decode roles; no DRAM or cache counter and no changed PP/TG.",
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in sources},
        "role_count": len(result_roles),
        "q8_dispatches": sum(r["calls"] for r in result_roles.values()),
        "all_calls_packed_bytes": sum(r["all_calls_packed_bytes"] for r in result_roles.values()),
        "below_10ms_packed_bytes": sum(r["below_10ms_packed_bytes"] for r in result_roles.values()),
        "below_10ms_kernel_ns": stable_ns,
        "roles": dict(sorted(result_roles.items(),
                             key=lambda item: -item[1]["below_10ms_packed_bytes"])),
        "limits": "Packed row bytes are a source-level logical footprint, not measured DRAM traffic or bandwidth. Cache reuse, repeated header loads, coalescing, outstanding requests, occupancy and dispatch overhead are unmeasured. The one long DSA-output call remains in the original benchmark; excluding it here only matches the paired diagnostic partition.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    roles = json.loads(args.roles.read_text())
    result = analyze(roles)
    result["role_result_sha256"] = sha256(args.roles)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
