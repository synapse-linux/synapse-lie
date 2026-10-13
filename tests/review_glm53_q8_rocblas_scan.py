#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review the two reached-shape rocBLAS scans without a model-quality veto."""

import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=2e-5, abs_tol=1e-5)


def main():
    evidence = Path("evidence")
    plan = read(evidence / "plan.json")
    spec = plan["binaries"]["candidate"]
    preflight = read(evidence / "preflight-scan.stdout")
    if (preflight.get("schema") != "synapse-lie.glm53-q8-rocblas-scan.v1" or
            preflight.get("gpu_required") is not False or
            preflight.get("shapes") != ["k4096-m8192", "k8192-m4096"] or
            preflight.get("tokens") != 2048 or
            preflight.get("output") != "f16" or
            preflight.get("input_pitch_extra") != 64):
        raise ValueError("masked binary preflight differs from frozen operator")
    if (spec["staged_path"] != "candidate/glm53-q8-rocblas-scan" or
            plan["command_timeout_seconds_each"] > 1200 or
            plan["window_timeout_seconds"] > 3000):
        raise ValueError("unbounded or wrong operator scope")
    for tag in ("preflight-scan", "shape-a", "shape-b"):
        result = read(evidence / f"{tag}.result.json")
        if result.get("exit_code") != 0 or result.get("guard_error") is not None:
            raise ValueError(f"{tag}: failed command or guard")

    rows = []
    for tag, shape, k, m in (("shape-a", "k4096-m8192", 4096, 8192),
                             ("shape-b", "k8192-m4096", 8192, 4096)):
        events = [json.loads(line) for line in (evidence / f"{tag}.stdout").read_text().splitlines()]
        kinds = [row.get("event") for row in events]
        if kinds[0] != "shape" or kinds[-1] != "complete" or kinds.count("shape") != 1 or kinds.count("complete") != 1:
            raise ValueError(f"{tag}: incomplete event sequence")
        head, end = events[0], events[-1]
        if (head.get("shape") != shape or head.get("k") != k or
                head.get("rows") != m or head.get("tokens") != 2048 or
                head.get("pitch") != k + 64 or head.get("arch") != "gfx1151" or
                not head.get("rocblas_version") or
                not 0 <= head.get("solutions", -1) <= 4096):
            raise ValueError(f"{tag}: wrong original-Q8 GEMM geometry")
        defaults = [row for row in events if row["event"] == "default"]
        solutions = [row for row in events if row["event"] == "solution"]
        finalists = [row for row in events if row["event"] == "finalist"]
        if (len(defaults) != 6 or [row["round"] for row in defaults] != list(range(6)) or
                len(solutions) != head["solutions"] or
                len({row["index"] for row in solutions}) != len(solutions) or
                any(row["ms"] <= 0 for row in defaults)):
            raise ValueError(f"{tag}: missing default or candidate timing")
        valid = [row for row in solutions if row["valid"]]
        if (len(finalists) != 3 * min(4, len(valid)) or
                end.get("valid_solutions") != len(valid) or
                end.get("solutions") != head["solutions"]):
            raise ValueError(f"{tag}: incomplete finalist timings")
        expected_finalists = [row["index"] for row in sorted(valid, key=lambda row: (row["ms"], row["index"]))[:4]]
        for round_index in range(3):
            selected = [row["index"] for row in finalists if row["round"] == round_index]
            if selected != expected_finalists:
                raise ValueError(f"{tag}: finalist set differs from first screen")
        fastest_default = min(row["ms"] for row in defaults)
        best = fastest_default
        winner = 0
        winner_is_default = True
        for index in expected_finalists:
            times = [row["ms"] for row in finalists if row["index"] == index and row["ms"] > 0]
            if times and min(times) < best:
                winner, best = index, min(times)
                winner_is_default = False
        if (end.get("shape") != shape or end.get("winner") != winner or
                end.get("winner_is_default") is not winner_is_default or
                not close(end.get("default_ms", -1), fastest_default) or
                not close(end.get("winner_ms", -1), best) or
                not close(end.get("gemm_gain_percent", -1), (1 - best / fastest_default) * 100) or
                end.get("quality_gate_used") is not False or
                end.get("output_comparison_performed") is winner_is_default or
                not 0 <= end.get("output_bits_different", -1) <= end.get("output_values", -1) == m * 2048):
            raise ValueError(f"{tag}: aggregate or numerical diagnostic inconsistent")
        rows.append({"shape": shape, "k": k, "rows": m,
                     "solution_count": head["solutions"], "valid_solution_count": len(valid),
                     "default_ms": fastest_default, "winner_index": winner,
                     "winner_ms": best, "gemm_gain_percent": end["gemm_gain_percent"],
                     "output_comparison_performed": end["output_comparison_performed"],
                     "output_bits_different": end["output_bits_different"],
                     "output_values": end["output_values"],
                     "raw_solution_count": len(solutions)})
    default_sum = sum(row["default_ms"] for row in rows)
    winner_sum = sum(row["winner_ms"] for row in rows)
    weighted_gain = (1 - winner_sum / default_sum) * 100
    gate = plan["operator_gate"]
    if not close(gate["measured_reconstruction_deficit_seconds"] / gate["measured_gemm_seconds"] * 100,
                 gate["required_gemm_gain_percent"]):
        raise ValueError("frozen operator gate contradicts saved profile")
    out = {"SPDX-License-Identifier": "MIT", "schema": "synapse-lie.glm53-q8-rocblas-scan-review.v1",
           "passed": True, "quality_gate_used": False, "original_model_inference": False,
           "shapes": rows, "weighted_gemm_gain_percent": weighted_gain,
           "required_gemm_gain_percent": gate["required_gemm_gain_percent"],
           "clears_full_operator_gate": weighted_gain >= gate["required_gemm_gain_percent"],
           "interpretation": "Synthetic operands with reached original-Q8 F16 GEMM geometry; the saved full-operator gate is diagnostic, not a whole-model result. No quality veto."}
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
