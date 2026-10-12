#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Externally verify release and retirement of one GLM profiling window."""

import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path("/home/paperboy/workspace/projects/synapse-linux/synapse-lie")
BOOT = "be3e89fd-955b-47a4-a385-11c3ad98bb78"
LEASES = (
    (ROOT / "run/root-terminal-bench-r16/client.lock", 4486194),
    (Path("/home/paperboy/workspace/projects/cachyos/ai/ds4-gufo/qualification/.pipeline.lock"), 3232146),
    (Path("/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/download-gufo-native/download.lock"), 3206482),
    (Path("/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/.qualification.lock"), 3228451),
    (ROOT / "run/gpu-coordination/epochs" / BOOT / "gpu.lock", 5078770),
)
MODEL = Path("/home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf")
MODEL_WITNESS = (53, 786094, 96505816384, 1787989371366313995,
                 1787989421761133727, 1787939182094821252)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pid_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return {"pid": pid, "state": fields[0], "pgrp": int(fields[2]),
            "start": int(fields[19])}


def members(group):
    out = []
    for path in Path("/proc").iterdir():
        if path.name.isdecimal():
            try:
                row = pid_identity(int(path.name))
            except PermissionError:
                continue
            if row and row["pgrp"] == group:
                out.append(row)
    return out


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: verifier RUN_ID PLAN_SHA256")
    label, plan_sha = sys.argv[1:]
    assert label.startswith("glm53-") and len(plan_sha) == 64
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == BOOT
    cpu = [int(p.read_text()) / 1000 for d in Path("/sys/class/hwmon").glob("hwmon*")
           if (d / "name").read_text().strip() == "k10temp" for p in d.glob("temp*_input")]
    assert cpu and max(cpu) <= 98, ("CPU thermal limit", cpu)
    epoch = ROOT / "run/gpu-coordination/epochs" / BOOT
    registry = epoch / "runs.jsonl"
    lines = registry.read_bytes().splitlines()
    tail = json.loads(lines[-1])
    assert tail["event"] == "window_release" and tail["label"] == label
    receipt = Path(tail["receipt"])
    assert sha(receipt) == tail["receipt_sha256"]
    release = json.loads(receipt.read_text())
    assert release["plan_sha256"] == plan_sha and release["passed"] is True
    assert release["future_grant"] is False
    stage = ROOT / "run" / label
    strong_path = stage / "evidence/strong-closure.json"
    assert sha(strong_path) == release["strong_closure_sha256"]
    assert json.loads(strong_path.read_text())["passed"] is True
    collection = stage / "evidence/collection.json"
    assert sha(collection) == release["collection_sha256"]

    fds = []
    try:
        for path, inode in LEASES:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                stat = os.fstat(fd)
                assert (stat.st_dev, stat.st_ino) == (53, inode)
                fds.append(fd)
            except BaseException:
                os.close(fd)
                raise
    finally:
        for fd in reversed(fds):
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    assert len(fds) == 5

    owned = []
    for path in (stage / "evidence").glob("*.child.json"):
        owned.append(json.loads(path.read_text()))
    admission = json.loads((stage / "evidence/admission.json").read_text())
    owned.append(admission["supervisor"])
    scans = []
    for _ in range(2):
        found = []
        for item in owned:
            current = pid_identity(item["pid"])
            if current and current["start"] == item["start"]:
                found.append(current)
            found.extend(members(item["pgrp"]))
        scans.append(found)
        assert not found, found
        assert not os.listdir("/sys/class/kfd/kfd/proc")
        time.sleep(0.2)

    stat = MODEL.stat()
    model = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
             stat.st_ctime_ns, stat.st_atime_ns)
    assert model == MODEL_WITNESS
    listeners = subprocess.run(["ss", "-H", "-ltn"], check=True,
                               text=True, capture_output=True).stdout.splitlines()
    listeners = [row for row in listeners if ":8000 " in row or ":19880 " in row
                 or row.rstrip().endswith(":8000") or row.rstrip().endswith(":19880")]
    assert not listeners, listeners
    print(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(),
                      "passed": True, "label": label, "plan_sha256": plan_sha,
                      "release_sha256": tail["receipt_sha256"],
                      "registry_sha256": hashlib.sha256(registry.read_bytes()).hexdigest(),
                      "five_original_locks_reacquired_and_released": len(fds),
                      "owned_process_group_scans": [len(x) for x in scans],
                      "kfd": [], "listeners_8000_19880": [], "model_stat": model},
                     sort_keys=True))


if __name__ == "__main__":
    main()
