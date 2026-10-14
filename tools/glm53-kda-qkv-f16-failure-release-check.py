#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Externally verify closure/release after the first F16-QKV request failed."""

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
    return {"pid": pid, "state": fields[0], "pgrp": int(fields[2]), "start": int(fields[19])}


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
    assert len(sys.argv) == 3
    label, plan_sha = sys.argv[1:]
    assert label == "glm53-kda-qkv-f16-core16k-157-20261013-r1"
    assert plan_sha == "34882beeffed755071fd693cb45452c25a997fe2d4faec930b0ba11dfab476a5"
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == BOOT
    stage = ROOT / "run" / label
    evidence = stage / "evidence"
    registry = ROOT / "run/gpu-coordination/epochs" / BOOT / "runs.jsonl"
    tail = json.loads(registry.read_text().splitlines()[-1])
    assert tail["event"] == "window_release" and tail["label"] == label
    receipt = Path(tail["receipt"])
    assert sha(receipt) == tail["receipt_sha256"]
    release = json.loads(receipt.read_text())
    assert release["plan_sha256"] == plan_sha and release["future_grant"] is False
    assert release["passed"] is False
    assert release["error"] == "AssertionError(('candidate-a', 1, None))"
    strong_path = evidence / "strong-closure.json"
    assert sha(strong_path) == release["strong_closure_sha256"]
    strong = json.loads(strong_path.read_text())
    assert strong["passed"] is True and strong["errors"] == []
    collection_path = evidence / "collection.json"
    assert sha(collection_path) == release["collection_sha256"]
    inventory = json.loads(collection_path.read_text())["artifacts"]
    for relative, expected in inventory.items():
        path = stage / relative
        assert path.is_file() and sha(path) == expected, relative
    failure = json.loads((evidence / "failure.json").read_text())
    assert "AssertionError(('candidate-a', 1, None))" in failure["error"]
    candidate = json.loads((evidence / "candidate-a.result.json").read_text())
    assert candidate["exit_code"] == 1 and candidate["guard_error"] is None
    rows = [json.loads(line) for line in (evidence / "candidate-a.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "failed"
    assert rows[-1]["error"] == "core job failed: GLM batch layer 0: Unexpected Flash KDA QKV binding"
    for tag in ("preflight-control", "preflight-candidate", "control-a"):
        result = json.loads((evidence / f"{tag}.result.json").read_text())
        assert result["exit_code"] == 0 and result["guard_error"] is None

    fds = []
    try:
        for path, inode in LEASES:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            st = os.fstat(fd)
            assert (st.st_dev, st.st_ino) == (53, inode)
            fds.append(fd)
    finally:
        for fd in reversed(fds):
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    assert len(fds) == 5

    owned = [json.loads(p.read_text()) for p in evidence.glob("*.child.json")]
    owned.append(json.loads((evidence / "admission.json").read_text())["supervisor"])
    scans = []
    for _ in range(2):
        found = []
        for item in owned:
            current = pid_identity(item["pid"])
            if current and current["start"] == item["start"]:
                found.append(current)
            found.extend(members(item["pgrp"]))
        scans.append(len(found))
        assert not found, found
        assert not os.listdir("/sys/class/kfd/kfd/proc")
        time.sleep(0.2)
    stat = MODEL.stat()
    model = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
             stat.st_ctime_ns, stat.st_atime_ns)
    assert model == MODEL_WITNESS
    temp = [int(p.read_text()) / 1000 for d in Path("/sys/class/hwmon").glob("hwmon*")
            if (d / "name").read_text().strip() == "k10temp" for p in d.glob("temp*_input")]
    assert temp and max(temp) <= 98
    listeners = subprocess.run(["ss", "-H", "-ltn"], check=True, text=True,
                               capture_output=True).stdout.splitlines()
    listeners = [row for row in listeners if ":8000 " in row or ":19880 " in row
                 or row.rstrip().endswith(":8000") or row.rstrip().endswith(":19880")]
    assert not listeners, listeners
    print(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(),
                      "passed": True, "label": label, "plan_sha256": plan_sha,
                      "release_sha256": tail["receipt_sha256"],
                      "collection_sha256": release["collection_sha256"],
                      "strong_closure_sha256": release["strong_closure_sha256"],
                      "all_collected_artifacts_hash_verified": len(inventory),
                      "review_workload_status": "candidate-a exit1 from original KDA Q/K Q4_K binding; both preflights and control-a exit0",
                      "five_original_locks_reacquired_and_released": len(fds),
                      "owned_process_group_scans": scans, "kfd": [],
                      "listeners_8000_19880": [], "model_stat": model,
                      "max_cpu_c": max(temp)}, sort_keys=True))


if __name__ == "__main__":
    main()
