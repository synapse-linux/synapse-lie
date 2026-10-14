#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run one frozen, balanced DPP component campaign through .155's original lease."""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ORDER = ("OFF", "ON", "ON", "OFF", "ON", "OFF", "OFF", "ON")
CASES = (("FINITE.bin", 131055, 17, False, False, 2230400),
         ("FALLBACK.bin", 131071, 1, True, False, 131200),
         ("FLOOR.bin", 131055, 17, False, True, 2230400))
FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_atime_ns")


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def put(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def model_stat(path):
    stat = path.stat()
    return {name: getattr(stat, name) for name in FIELDS}


def check_state(plan):
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == plan["boot"]
    assert not os.listdir("/sys/class/kfd/kfd/proc"), "KFD occupied"
    assert model_stat(Path(plan["model_path"])) == plan["model_stat"]
    available = next(int(line.split()[1]) * 1024 for line in
                     Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    assert available >= plan["minimum_available_memory_bytes"]
    temperatures = [int(path.read_text()) / 1000 for directory in
                    Path("/sys/class/hwmon").glob("hwmon*")
                    if (directory / "name").read_text().strip() == "k10temp"
                    for path in directory.glob("temp*_input")]
    assert temperatures and max(temperatures) <= plan["cpu_limit_celsius"]
    return {"at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "kfd_clients": [], "available_memory_bytes": available,
            "cpu_celsius": temperatures}


def validate(plan, plan_path):
    assert plan["schema"] == "synapse-lie.glm53-index-refine-dpp-155-campaign.v1"
    assert plan["host"] == "192.168.5.155" and tuple(plan["run_order"]) == ORDER
    assert plan["owner_authorization"] == "config/glm53-155-owner-reservation.json"
    assert plan["context_capacity"] == 131200 and plan["score_stride"] == 32800
    assert plan["timeout_seconds_each"] == 300
    assert 0 < plan["cpu_limit_celsius"] <= 98
    assert plan["fixture_contract_sha256"] == sha(ROOT / plan["fixture_contract"])
    assert plan["source_sha256"] == {name: sha(ROOT / name)
                                      for name in plan["source_sha256"]}
    for arm in ORDER:
        binary = ROOT / plan["binaries"][arm]["path"]
        assert binary.resolve().is_relative_to(ROOT / ".deps")
        assert binary.name == "test_glm53_index_wmma_gpu"
        assert sha(binary) == plan["binaries"][arm]["sha256"]
    epoch = Path(plan["epoch"])
    assert epoch.joinpath("gpu.lock").stat().st_dev == plan["lease"]["device"]
    assert epoch.joinpath("gpu.lock").stat().st_ino == plan["lease"]["inode"]
    assert sha(epoch / "runs.jsonl") == plan["initial_registry_sha256"]
    assert model_stat(Path(plan["model_path"])) == plan["model_stat"]
    assert plan_path.is_file()


def run_command(args, stdout, stderr):
    with stdout.open("xb") as out, stderr.open("xb") as err:
        return subprocess.run(args, cwd=ROOT, stdout=out, stderr=err,
                              check=False).returncode


def review_arm(plan, run_id, arm):
    folder = ROOT / "evidence" / run_id
    command = json.loads((folder / "command.json").read_text())
    closure = json.loads((folder / "strong-closure.json").read_text())
    assert command["exit_code"] == closure["actual_gpu_exit_code"] == 0
    assert closure["artifacts_verified"] and closure["original_lease_free"]
    lines = (folder / "command.stdout").read_text().splitlines()
    assert len(lines) == 3
    rows = [json.loads(line) for line in lines]
    dumps = {}
    for row, (name, position, tokens, fallback, floor, size) in zip(rows, CASES):
        assert (row["position"], row["tokens"], row["fallback"], row["floor"]) == (
            position, tokens, fallback, floor)
        assert row["score_stride"] == plan["score_stride"]
        assert row["equal_f32_bytes"] and not row["original_weights"]
        if fallback:
            assert row["passing_rows"] == 32768
        if floor:
            assert row["passing_rows"] == 8704
        for cap in ("cap1024", "cap256"):
            samples = row[cap + "_ms_raw"]
            assert len(samples) == 3 and all(math.isfinite(v) and v > 0 for v in samples)
            assert math.isclose(median(samples), row[cap + "_ms_median"],
                                rel_tol=1e-6, abs_tol=1e-7)
        path = folder / name
        assert path.stat().st_size == size
        dumps[name] = sha(path)
    return {"run_id": run_id, "arm": arm, "rows": rows, "dump_sha256": dumps,
            "closure_sha256": sha(folder / "strong-closure.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    validate(plan, plan_path)
    campaign = ROOT / "evidence" / plan["run_id"]
    campaign.mkdir(exist_ok=False)
    put(campaign / "preflight.json", check_state(plan))
    seen = {}
    runs = []
    try:
        for index, arm in enumerate(ORDER, 1):
            check_state(plan)
            run_id = f"{plan['run_id']}-{index:02d}-{arm.lower()}"
            epoch = Path(plan["epoch"])
            previous = [json.loads(line) for line in (epoch / "runs.jsonl").read_text().splitlines()]
            assert previous[-1]["event"] == "release"
            local = {"schema": "synapse-lie.glm53-gpu155-window.v1",
                     "host": plan["host"], "boot": plan["boot"],
                     "owner_authorization": plan["owner_authorization"],
                     "epoch": plan["epoch"], "lease": plan["lease"],
                     "previous_registry_sha256": sha(epoch / "runs.jsonl"),
                     "run_id": run_id, "timeout_seconds": plan["timeout_seconds_each"],
                     "cpu_limit_celsius": plan["cpu_limit_celsius"],
                     "environment": {"LC_ALL": "C", "TZ": "UTC"},
                     "executable_sha256": plan["binaries"][arm]["sha256"],
                     "models": {plan["model_path"]: plan["model_stat"]},
                     "source": {name: sha(ROOT / name) for name in plan["source_sha256"]} | {
                         str(plan_path.relative_to(ROOT)): sha(plan_path)},
                     "command": [plan["binaries"][arm]["path"], "--refine-dpp-dump",
                                 *[f"evidence/{run_id}/{name}" for name, *_ in CASES]]}
            local_path = ROOT / "config" / f"{run_id}-plan.json"
            put(local_path, local)
            rc = run_command([sys.executable, "tools/run-glm53-gpu-155.py", "--plan",
                              str(local_path)], campaign / f"{index:02d}-runner.stdout",
                             campaign / f"{index:02d}-runner.stderr")
            put(campaign / f"{index:02d}-runner.exit.json", {"exit_code": rc})
            if rc:
                raise RuntimeError(f"GPU runner exit {rc} at arm {index}")
            close_rc = run_command([sys.executable, "tools/verify-glm53-gpu-closure.py",
                                    "--plan", str(local_path)],
                                   campaign / f"{index:02d}-closure.stdout",
                                   campaign / f"{index:02d}-closure.stderr")
            put(campaign / f"{index:02d}-closure.exit.json", {"exit_code": close_rc})
            if close_rc:
                raise RuntimeError(f"Independent closure exit {close_rc} at arm {index}")
            current = review_arm(plan, run_id, arm)
            for name, value in current["dump_sha256"].items():
                if name in seen and seen[name] != value:
                    raise ValueError(f"Raw F32 mismatch at {run_id}: {name}")
                seen.setdefault(name, value)
            runs.append(current)
        paired = []
        for cycle in (1, 2):
            block = runs[(cycle - 1) * 4:cycle * 4]
            for case_index, (name, *_) in enumerate(CASES):
                for cap in ("cap1024", "cap256"):
                    off = [r["rows"][case_index][cap + "_ms_median"]
                           for r in block if r["arm"] == "OFF"]
                    on = [r["rows"][case_index][cap + "_ms_median"]
                          for r in block if r["arm"] == "ON"]
                    assert len(off) == len(on) == 2
                    paired.append({"cycle": cycle, "case": name, "cap": cap,
                                   "off_ms": median(off), "on_ms": median(on),
                                   "on_over_off": median(on) / median(off)})
        overall = []
        for case_index, (name, *_) in enumerate(CASES):
            for cap in ("cap1024", "cap256"):
                off = [r["rows"][case_index][cap + "_ms_median"]
                       for r in runs if r["arm"] == "OFF"]
                on = [r["rows"][case_index][cap + "_ms_median"]
                      for r in runs if r["arm"] == "ON"]
                overall.append({"case": name, "cap": cap, "off_ms": median(off),
                                "on_ms": median(on), "on_over_off": median(on) / median(off)})
        put(campaign / "review.json", {"schema": "synapse-lie.glm53-dpp-155-review.v1",
                                       "plan_sha256": sha(plan_path), "raw_f32_equal_all_eight": True,
                                       "runs": runs, "paired_cycle_medians": paired,
                                       "overall_arm_medians": overall,
                                       "case_sha256": seen, "model_performance": False})
        print(json.dumps({"passed": True, "runs": len(runs), "overall": overall}))
        return 0
    except BaseException as error:
        put(campaign / "failure.json", {"error": repr(error),
                                        "completed_runs": [r["run_id"] for r in runs]})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
