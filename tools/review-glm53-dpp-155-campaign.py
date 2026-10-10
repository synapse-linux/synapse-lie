#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independently review saved .155 DPP component runs and their original leases."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
ORDER = ("OFF", "ON", "ON", "OFF", "ON", "OFF", "OFF", "ON")
CASES = (("FINITE.bin", 131055, 17, False, False, 2230400),
         ("FALLBACK.bin", 131071, 1, True, False, 131200),
         ("FLOOR.bin", 131055, 17, False, True, 2230400))


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def review(plan_path):
    plan = json.loads(plan_path.read_text())
    run_id = plan["run_id"]
    folder = ROOT / "evidence" / run_id
    saved = json.loads((folder / "review.json").read_text())
    assert tuple(plan["run_order"]) == ORDER and saved["plan_sha256"] == sha(plan_path)
    assert saved["raw_f32_equal_all_eight"] and len(saved["runs"]) == 8
    registry = [json.loads(line) for line in (Path(plan["epoch"]) / "runs.jsonl").read_text().splitlines()]
    runs = []
    baseline = {}
    for index, arm in enumerate(ORDER, 1):
        label = f"{run_id}-{index:02d}-{arm.lower()}"
        source = ROOT / "evidence" / label
        local_plan = ROOT / "config" / f"{label}-plan.json"
        admission = json.loads((source / "admission.json").read_text())
        command = json.loads((source / "command.json").read_text())
        release = json.loads((source / "release.json").read_text())
        collection = json.loads((source / "collection.json").read_text())
        closure = json.loads((source / "strong-closure.json").read_text())
        assert admission["plan_sha256"] == sha(local_plan)
        assert command["exit_code"] == release["actual_exit_code"] == 0
        assert release["collection_sha256"] == sha(source / "collection.json")
        assert closure["release_sha256"] == sha(source / "release.json")
        assert closure["artifacts_verified"] and closure["original_lease_free"]
        assert [json.loads(line)["exit_code"] for line in
                ((folder / f"{index:02d}-runner.exit.json").read_text(),
                 (folder / f"{index:02d}-closure.exit.json").read_text())] == [0, 0]
        assert any(entry == admission for entry in registry)
        assert any(entry == release for entry in registry)
        for name, digest in collection["artifacts"].items():
            assert sha(source / name) == digest
        raw = (source / "command.stdout").read_text().splitlines()
        assert len(raw) == 3
        rows = [json.loads(line) for line in raw]
        dump_hashes = {}
        for row, (name, position, tokens, fallback, floor, size) in zip(rows, CASES):
            assert (row["position"], row["tokens"], row["fallback"], row["floor"]) == (
                position, tokens, fallback, floor)
            assert row["score_stride"] == 32800 and row["equal_f32_bytes"]
            assert not row["original_weights"]
            if fallback:
                assert row["passing_rows"] == 32768
            if floor:
                assert row["passing_rows"] == 8704
            for cap in ("cap1024", "cap256"):
                samples = row[f"{cap}_ms_raw"]
                assert len(samples) == 3 and all(math.isfinite(x) and x > 0 for x in samples)
                assert math.isclose(median(samples), row[f"{cap}_ms_median"],
                                    rel_tol=1e-6, abs_tol=1e-7)
            dump = source / name
            assert dump.stat().st_size == size
            digest = sha(dump)
            assert name not in baseline or baseline[name] == digest
            baseline.setdefault(name, digest)
            dump_hashes[name] = digest
        assert saved["runs"][index - 1]["dump_sha256"] == dump_hashes
        runs.append({"index": index, "arm": arm, "rows": rows,
                     "dump_sha256": dump_hashes, "release_sha256": sha(source / "release.json")})
    overall = []
    for case_index, (name, *_) in enumerate(CASES):
        for cap in ("cap1024", "cap256"):
            off = [run["rows"][case_index][f"{cap}_ms_median"] for run in runs
                   if run["arm"] == "OFF"]
            on = [run["rows"][case_index][f"{cap}_ms_median"] for run in runs
                  if run["arm"] == "ON"]
            result = {"case": name, "cap": cap, "off_ms": median(off),
                      "on_ms": median(on), "on_over_off": median(on) / median(off)}
            expected = next(item for item in saved["overall_arm_medians"]
                            if item["case"] == name and item["cap"] == cap)
            assert result == expected
            overall.append(result)
    assert registry[-1] == json.loads((ROOT / "evidence" /
                                      f"{run_id}-08-on/release.json").read_text())
    return {"schema": "synapse-lie.glm53-dpp-155-independent-review.v1",
            "SPDX-License-Identifier": "MIT", "campaign_plan_sha256": sha(plan_path),
            "campaign_review_sha256": sha(folder / "review.json"),
            "eight_runs_and_closures_verified": True,
            "all_f32_dumps_equal": True, "case_sha256": baseline,
            "overall_arm_medians": overall,
            "raw_timing_samples_verified": 8 * 3 * 2 * 3,
            "gpu_model_performance": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.plan.resolve())
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"verified": result["eight_runs_and_closures_verified"],
                      "samples": result["raw_timing_samples_verified"]}))


if __name__ == "__main__":
    main()
