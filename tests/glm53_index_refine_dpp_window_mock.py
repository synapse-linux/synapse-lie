#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only check of the frozen DPP window's independent output reviewer."""

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "tools/glm53-index-refine-dpp-window.py"
spec = importlib.util.spec_from_file_location("dpp_window", RUNNER)
window = importlib.util.module_from_spec(spec)
spec.loader.exec_module(window)


def prepare(stage):
    plan = json.loads((ROOT / window.PLAN).read_text())
    plan["expected_dump_bytes"] = {name: 4 for name in window.CASES}
    (stage / "evidence").mkdir()
    (stage / "evidence/plan.json").write_text(json.dumps(plan))
    for arm in ("OFF", "ON"):
        folder = stage / arm.lower()
        folder.mkdir()
        shutil.copyfile(ROOT / plan["binaries"][arm]["path"], folder / "fixture")
    for index, arm in enumerate(plan["run_order"], 1):
        tag = f"{index:02d}-{arm.lower()}"
        (stage / "evidence" / f"{tag}.result.json").write_text(
            json.dumps({"exit_code": 0, "guard_error": None}))
        shapes = ((131055, 17, False, False, 0),
                  (131071, 1, True, False, 32768),
                  (131055, 17, False, True, 8704))
        rows = []
        for position, tokens, fallback, floor, passing in shapes:
            rows.append({"position": position, "tokens": tokens,
                         "score_stride": plan["score_stride"],
                         "fallback": fallback, "floor": floor,
                         "passing_rows": passing, "equal_f32_bytes": True,
                         "original_weights": False,
                         "cap1024_ms_raw": [1.0, 1.2, 1.1],
                         "cap1024_ms_median": 1.1,
                         "cap256_ms_raw": [1.1, 1.3, 1.2],
                         "cap256_ms_median": 1.2})
        (stage / "evidence" / f"{tag}.stdout").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
        for name in window.CASES:
            (stage / arm.lower() / f"{Path(name).stem}-{index:02d}.bin").write_bytes(b"F32!")
    return plan


def review(stage):
    return subprocess.run([sys.executable, "-c", window.REVIEW_SOURCE],
                          cwd=stage, capture_output=True, text=True)


def main():
    with TemporaryDirectory(prefix="glm53-dpp-review-mock-") as folder:
        stage = Path(folder)
        plan = prepare(stage)
        assert review(stage).returncode == 0
        report = json.loads((stage / "evidence/independent-review.json").read_text())
        assert report["pass"] and len(report["runs"]) == 8
        assert len(report["paired_cycle_medians"]) == 12
        assert len(report["overall_arm_medians"]) == 6
        assert report["timing_samples_per_case_cap_per_run"] == 3
        (stage / "evidence/independent-review.json").unlink()
        bad = stage / "on/FINITE-02.bin"
        bad.write_bytes(b"BAD!")
        assert review(stage).returncode != 0, "raw F32 mismatch accepted"
        bad.write_bytes(b"F32!")
        row_path = stage / "evidence/02-on.stdout"
        rows = [json.loads(line) for line in row_path.read_text().splitlines()]
        rows[0]["cap1024_ms_raw"] = [1.0, 1.2, 9.0]
        row_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        assert review(stage).returncode != 0, "incorrect timing median accepted"
        assert plan["expected_json_rows"] == 24
        assert plan["expected_raw_timing_samples"] == 144
    with TemporaryDirectory(prefix="glm53-dpp-child-mock-") as folder:
        stage = Path(folder)
        (stage / "off").mkdir()
        (stage / "evidence").mkdir()
        child = stage / "off/fixture"
        child.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(0.3)\n")
        child.chmod(0o700)
        real_state = window.state
        window.state = lambda guard=True: {"kfd": []}
        try:
            window.run_arm_staged(stage, {"command_timeout_seconds_each": 5}, "OFF", 1)
        finally:
            window.state = real_state
        result = json.loads((stage / "evidence/01-off.result.json").read_text())
        assert result["exit_code"] == 0 and result["guard_error"] is None
        assert result["post_child_kfd"]
        (stage / "off/fixture").write_text(
            "#!/usr/bin/env python3\nimport time\ntime.sleep(10)\n")
        calls = 0
        def interrupted_state(guard=True):
            nonlocal calls
            if not guard:
                return {"kfd": []}
            calls += 1
            if calls > 1:
                raise RuntimeError("mock CPU guard stop")
            return {"kfd": []}
        window.state = interrupted_state
        try:
            try:
                window.run_arm_staged(stage, {"command_timeout_seconds_each": 5}, "OFF", 2)
            except AssertionError:
                pass
            else:
                raise AssertionError("guard stop accepted")
        finally:
            window.state = real_state
        result = json.loads((stage / "evidence/02-off.result.json").read_text())
        assert result["exit_code"] < 0 and "mock CPU guard stop" in result["guard_error"]
    def fake_ssh(command, **kwargs):
        assert command[0] == "ssh"
        bundle = json.loads(kwargs["input"])
        assert hashlib.sha256(base64.b64decode(bundle["plan"])).hexdigest() == window.PLAN_SHA
        for arm in ("OFF", "ON"):
            assert hashlib.sha256(base64.b64decode(bundle[arm])).hexdigest() == plan["binaries"][arm]["sha256"]
        assert bundle["review_source"] == window.REVIEW_SOURCE
        return subprocess.CompletedProcess(command, 0, b"mock-local-bundle", b"")
    actual_run = window.subprocess.run
    window.subprocess.run = fake_ssh
    try:
        assert window.local() == 0
    finally:
        window.subprocess.run = actual_run
    print("DPP reviewer mock: 8 balanced runs pass; raw-F32 and timing faults rejected")


if __name__ == "__main__":
    main()
