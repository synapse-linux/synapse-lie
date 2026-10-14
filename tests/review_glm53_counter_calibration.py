#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independently review original gfx1151 GLM counter controls, not inference."""

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path.cwd()
EVIDENCE = ROOT / "evidence"
COUNTERS = (("valu", "SQ_INSTS_VALU"),
            ("lds", "SQ_INSTS_LDS"),
            ("load", "SQ_INSTS_TEX_LOAD"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    plan = read(EVIDENCE / "plan.json")
    assert plan["schema"] == "synapse-lie.glm53-counter-calibration-plan.v1"
    assert plan["binaries"]["candidate"]["sha256"] == sha(
        ROOT / "candidate/glm53-counter-probe")
    receipt_path = ROOT / plan["inputs"]["codegen"]["staged_path"]
    assert plan["inputs"]["codegen"]["sha256"] == sha(receipt_path)
    receipt = read(receipt_path)
    assert receipt["binary_sha256"] == plan["binaries"]["candidate"]["sha256"]
    assert receipt["expected_waves_per_dispatch"] == 512
    assert set(receipt["isolated_static_opcodes_per_wave"].values()) == {32}
    assert read(EVIDENCE / "preflight.result.json")["exit_code"] == 0
    info = json.loads((EVIDENCE / "preflight.stdout").read_text().strip())
    assert info == {"schema": "synapse-lie.glm53-counter-probe.v1",
                    "architecture": "gfx1151", "expected_waves": 512,
                    "extra_steps": 32, "repetitions": 5}
    precollection = read(EVIDENCE / "run-collection.json")
    for name, digest in precollection["artifacts"].items():
        assert sha(ROOT / name) == digest, name

    output = {}
    for family, counter in COUNTERS:
        arms = {}
        for arm in ("base", family):
            tag = family + "-" + arm
            result = read(EVIDENCE / f"{tag}.result.json")
            assert result["exit_code"] == 0 and result["guard_error"] is None
            assert result["command"][-2:] == [
                str(ROOT / "candidate/glm53-counter-probe"), arm]
            records = [json.loads(line) for line in
                       (EVIDENCE / f"{tag}.stdout").read_text().splitlines()
                       if line.startswith("{\"event\":")]
            assert len(records) == 6
            geometry = records[0]
            assert geometry == {"event": "geometry", "mode": arm,
                                "threads": 16384, "block_threads": 256,
                                "expected_waves": 512,
                                "extra_steps": 0 if arm == "base" else 32,
                                "iterations": 5}
            assert [record["rep"] for record in records[1:]] == list(range(5))
            assert all(record["event"] == "check" and
                       record["mode"] == arm and record["exact"] is True and
                       record["output_words"] == 16384
                       for record in records[1:])

            profiler = EVIDENCE / ("rocprof-" + tag)
            csv_path = profiler / "probe_counter_collection.csv"
            json_path = profiler / "probe_results.json"
            csv_rows = list(csv.DictReader(csv_path.open()))
            assert len(csv_rows) == 5
            kernel = "glm53_counter_" + arm
            csv_values = {}
            for row in csv_rows:
                index = int(row["Dispatch_Id"])
                assert index not in csv_values and 1 <= index <= 5
                assert row["Kernel_Name"] == kernel
                assert row["Counter_Name"] == counter
                assert int(row["Grid_Size"]) == 16384
                assert int(row["Workgroup_Size"]) == 256
                value = float(row["Counter_Value"])
                assert math.isfinite(value) and value >= 0
                csv_values[index] = value
            assert set(csv_values) == set(range(1, 6))
            exported = read(json_path)["rocprofiler-sdk-tool"]
            assert len(exported) == 1
            data = exported[0]
            agents = [agent for agent in data["agents"]
                      if agent["name"] == "gfx1151"]
            assert len(agents) == 1 and agents[0]["wave_front_size"] == 32
            counters = {item["id"]["handle"]: item["name"]
                        for item in data["counters"]}
            kernels = {item["kernel_id"]: item["formatted_kernel_name"]
                       for item in data["kernel_symbols"]}
            json_values = {}
            for dispatch in data["callback_records"]["counter_collection"]:
                info = dispatch["dispatch_data"]["dispatch_info"]
                assert kernels[info["kernel_id"]] == kernel
                assert info["grid_size"] == {"x": 16384, "y": 1, "z": 1}
                assert info["workgroup_size"] == {"x": 256, "y": 1, "z": 1}
                for item in dispatch["records"]:
                    assert counters[item["counter_id"]["handle"]] == counter
                    index = info["dispatch_id"]
                    assert index not in json_values
                    json_values[index] = item["value"]
            assert csv_values == json_values
            arms[arm] = {"values": [csv_values[i] for i in range(1, 6)],
                         "csv_sha256": sha(csv_path),
                         "json_sha256": sha(json_path),
                         "checks": 5}
        difference = (statistics.median(arms[family]["values"]) -
                      statistics.median(arms["base"]["values"]))
        expected = 32 * 512
        output[family] = {"counter": counter, "arms": arms,
                          "median_delta": difference,
                          "expected_delta_if_per_wave": expected,
                          "qualified_per_wave": abs(difference - expected) <= expected * 0.05,
                          "relative_delta_error": (difference - expected) / expected}
    review = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-counter-calibration-review.v1",
              "passed": True,
              "synthetic_only": True,
              "model_inference": False,
              "all_six_profiler_commands_exit_zero": True,
              "all_thirty_outputs_exact": True,
              "csv_json_exact": True,
              "calibrations": output,
              "interpretation": "Each counter is eligible only if its five-dispatch median delta matches 32 added ISA instructions times 512 waves within 5%. A failed counter remains unqualified; no assumed factor correction, memory-bandwidth inference or model speed claim."}
    path = EVIDENCE / "independent-review.json"
    with path.open("x") as stream:
        json.dump(review, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
