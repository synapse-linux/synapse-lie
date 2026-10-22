# SPDX-License-Identifier: MIT
"""Replay complete private calibration and its identity/empty controls on CPU."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    args = p.parse_args()
    d = args.directory
    plan = json.loads((d / "plan.json").read_text())
    result = json.loads((d / "fixture-result.json").read_text())
    assert result["complete"] and result["retired"] and result["fixture_checks_passed"]
    assert result["GPU_used"] is False and result["model_access"] is False
    assert hashlib.sha256((d / "plan.json").read_bytes()).hexdigest() == result["plan_sha256"]
    for name, expected in plan["staged_sha256"].items():
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location("decomp", d / "decompression-decode.py")
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    config = json.loads((d / "target-config.json").read_text())
    lifecycle = json.loads((d / "target-lifecycle.json").read_text())
    positive = decoder.decode((d / "target.capture").read_bytes(), config, lifecycle)
    target, negative = result["captures"]
    assert [c["label"] for c in (target, negative)] == ["target", "wrong-device"]
    assert target["actual_exit_code"] == 0 and negative["actual_exit_code"] == 1
    cold = [r for r in target["reads"] if r["label"] in ("target-cold", "target-cold-repeat")]
    ignored = [r for r in target["reads"] if r["label"] in ("decoy-cold", "target-warm")]
    assert len(cold) == len(ignored) == 2
    for event in positive["events"]:
        assert event["result"] == 0
        assert any(r["start_ns"] <= event["start_ns"] <= event["end_ns"] <= r["end_ns"] for r in cold)
        assert all(event["end_ns"] <= r["start_ns"] or event["start_ns"] >= r["end_ns"] for r in ignored)
    assert all(any(r["start_ns"] <= e["start_ns"] < r["end_ns"] for e in positive["events"]) for r in cold)
    assert all(e["flags"] & 8 for file in result["files"] for e in file["encoded_extents"])
    assert all(r["bytes"] == plan["bytes_per_file"] for c in result["captures"] for r in c["reads"])
    wrong = json.loads((d / "wrong-device-lifecycle.json").read_text())
    wrong_config = json.loads((d / "wrong-device-config.json").read_text())
    assert wrong_config == dict(config, device=config["device"] + 1)
    assert (d / "wrong-device.capture").read_bytes() == b"LIEZSTD1"
    assert wrong[0]["ready"] and wrong[-1]["exit_code"] == 1 and wrong[-1]["links_closed"]
    assert wrong[-1]["entries"] > 0
    assert all(wrong[-1][key] == 0 for key in ("samples", "selected", "completed", "lost",
        "map_errors", "read_errors", "clock_errors", "nested_errors", "switch_errors"))
    try:
        decoder.decode((d / "wrong-device.capture").read_bytes(), wrong_config, wrong)
    except ValueError:
        pass
    else:
        raise AssertionError("empty/failed capture was incorrectly accepted")
    print(json.dumps(dict(passed=True, independent_CPU_replay=True, result=positive,
        full_private_byte_comparisons=len(target["reads"]) + len(negative["reads"]),
        wrong_inode_decoy_excluded=True, resident_warm_read_excluded=True,
        wrong_device_empty_capture_rejected=True, model_performance_measured=False), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
