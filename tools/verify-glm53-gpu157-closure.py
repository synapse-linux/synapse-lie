#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independently verify an owned .157 GLM window without changing GPU state."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(pid):
    try:
        parts = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return dict(pid=pid, group=int(parts[2]), start=int(parts[19]))


def same_process(saved):
    current = identity(saved["pid"])
    return current is not None and all(current[key] == saved[key] for key in ("group", "start"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    assert plan["schema"] == "synapse-lie.glm53-gpu157-window.v1"
    out = Path(plan["stage"]) / "evidence"
    release_path = out / "release.json"
    assert not (out / "strong-closure.json").exists()
    release = json.loads(release_path.read_text())
    admission = json.loads((out / "admission.json").read_text())
    children = [json.loads((out / f"{item['name']}.child.json").read_text())
                for item in plan["commands"] if (out / f"{item['name']}.child.json").exists()]
    collection = json.loads((out / "collection.json").read_text())
    assert release["event"] == "window_release" and release["label"] == plan["run_id"]
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == plan["boot"]
    assert children and not same_process(admission["supervisor"])
    assert all(not same_process(child) for child in children)
    owned_groups = {child["group"] for child in children}
    groups = [entry for entry in Path("/proc").iterdir() if entry.name.isdecimal()
              if (state := identity(int(entry.name))) and state["group"] in owned_groups]
    assert not groups, "Owned process group remains"
    assert not os.listdir("/sys/class/kfd/kfd/proc"), "GPU is occupied"
    for name, expected in collection["artifacts"].items():
        assert digest(out / name) == expected, name
    assert digest(out / "collection.json") == release["collection_sha256"]
    rows = [json.loads(line) for line in (Path(plan["epoch"]) / "runs.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "window_release" and rows[-1]["label"] == plan["run_id"]
    assert rows[-1]["receipt_sha256"] == digest(release_path)
    status = Path(plan["model_path"]).stat()
    assert {key: getattr(status, key) for key in plan["model_stat"]} == plan["model_stat"]
    descriptors = []
    try:
        for item in plan["leases"]:
            fd = os.open(item["path"], os.O_RDWR | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                status = os.fstat(fd)
                assert [status.st_dev, status.st_ino] == item["identity"]
                descriptors.append(fd)
            except BaseException:
                os.close(fd)
                raise
    finally:
        for fd in reversed(descriptors):
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    receipt = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   release_sha256=digest(release_path), supervisor_retired=True,
                   child_retired=True, group_retired=True, kfd_clients=[],
                   original_leases_free=True, artifacts_verified=True,
                   model_stats_unchanged=True,
                   command_exit_codes={item["name"]: json.loads((out / f"{item['name']}.result.json").read_text())["exit_code"]
                                       for item in plan["commands"] if (out / f"{item['name']}.result.json").exists()})
    with (out / "strong-closure.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
