#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review the private-file capture without trusting collector success alone."""
import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

spec = importlib.util.spec_from_file_location("tracepoint_decode", Path(__file__).with_name("tracepoint-decode.py"))
decoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decoder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    manifest = json.loads((directory / "capture-manifest.json").read_text())
    plan = json.loads((directory / "plan.json").read_text())
    fixture = json.loads((directory / "fixture-result.json").read_text())
    lifecycle = [json.loads(line) for line in (directory / "capture.log").read_text().splitlines()]
    require = decoder.require
    records = []
    with (directory / "capture.bin").open("rb") as stream:
        capture = decoder.decode(stream, manifest, lifecycle, records.append)
    require(fixture["complete"] and fixture["retired"] and not fixture["GPU_used"]
            and not fixture["model_access"] and not fixture["global_cache_changed"], "fixture lifecycle failed")
    require(fixture["plan_sha256"] == hashlib.sha256((directory / "plan.json").read_bytes()).hexdigest(),
            "plan identity mismatch")
    require(len(fixture["retirement_scans"]) == 2
            and all(all(row is None for row in scan) for scan in fixture["retirement_scans"]),
            "owned child not fully retired")
    require(len(fixture["files"]) == 2 and len(fixture["reads"]) == 3, "fixture coverage missing")
    target, decoy = fixture["files"]
    reads = {row["label"]: row for row in fixture["reads"]}
    require(set(reads) == {"decoy", "target-cold", "target-warm"}, "missing read phase")
    phase_counts = {}
    for name, read in reads.items():
        owned = [r for r in records if read["start_ns"] <= r["time_ns"] <= read["end_ns"]]
        phase_counts[name] = dict(Counter(r["event"] for r in owned))
        require(all(r["pid"] == read["pid"] and r["tid"] == read["tid"] for r in owned),
                "non-fixture event in read interval")
        if name == "decoy":
            require(not owned, "decoy escaped the target filter")
        else:
            require(phase_counts[name].get("syscalls/sys_enter_pread64") == 1,
                    "missing or duplicate target syscall")
            require(phase_counts[name].get("filemap/mm_filemap_get_pages", 0) > 0,
                    "target filemap interval missing")
    require(sum(sum(counts.values()) for counts in phase_counts.values()) == len(records),
            "event outside the declared read intervals")
    page_events = [r for r in records if r["event"] == "filemap/mm_filemap_add_to_page_cache"]
    require(len(page_events) == 64 and {r["fields"]["index"] for r in page_events} == set(range(64))
            and all(r["fields"]["order"] == 0 for r in page_events), "page coverage mismatch")
    require(phase_counts["target-cold"].get("filemap/mm_filemap_add_to_page_cache") == 64
            and phase_counts["target-warm"].get("filemap/mm_filemap_add_to_page_cache", 0) == 0,
            "cold/warm population mismatch")
    devices = {r["fields"]["s_dev"] for r in records if "s_dev" in r["fields"]}
    require(devices == {plan["filemap_device"]}, "filemap device mismatch")
    require(all(r["fields"]["i_ino"] == target["inode"] != decoy["inode"]
                for r in records if "i_ino" in r["fields"]), "inode filter mismatch")
    # Reproduce the real false-zero mistake as a checker negative control.
    wrong = json.loads(json.dumps(manifest))
    for event in wrong["events"]:
        if "s_dev" in event["expect"]:
            event["expect"]["s_dev"] = target["stat_dev_encoded"]
    require(target["stat_dev_encoded"] != plan["filemap_device"], "negative control no longer discriminates")
    try:
        with (directory / "capture.bin").open("rb") as stream:
            decoder.decode(stream, wrong, lifecycle)
    except ValueError:
        wrong_device_rejected = True
    else:
        raise ValueError("stat device accepted as filemap device")
    result = dict(passed=True, scope="private CPU fixture only", capture=capture,
        phase_counts=phase_counts, stat_device=target["stat_dev_encoded"],
        measured_filemap_device=plan["filemap_device"], wrong_device_rejected=wrong_device_rejected,
        lifecycle=lifecycle, retired=True, GPU_used=False, model_access=False,
        physical_io_bytes_assessed=False, decompression_time_assessed=False,
        performance_claim=False, input_sha256={name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ["plan.json", "capture-manifest.json", "capture.bin", "capture.log", "fixture-result.json"]})
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
