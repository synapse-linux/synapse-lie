#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bounded canonical GLM PP/TG window using existing synapse-lie-bench binaries."""

import base64
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time


ROOT = Path("/home/paperboy/workspace/projects/synapse-linux/synapse-lie")
PLAN = "config/glm53-q8-pipeline-157-20261010-r2-plan.json"
PLAN_SHA = None
RUN_ID = "glm53-q8-pipeline-157-20261010-r2"
REVIEWER = "evidence/glm53-q8-pipeline-157-preparation-r2/review.py"
PREDECESSOR_RELEASE_SHA = "ebc47fffa3a9d5a34b0ab3f21d73c5c8acb39005db64e3475c761b2d3f18d239"
PREDECESSOR_STRONG_SHA = "6ddd98a3e86af63170a618c2b1b49c229f302acdcf7da14a051f737dd2aef4f3"
BOOT = "be3e89fd-955b-47a4-a385-11c3ad98bb78"
PREDECESSOR_LABEL = "glm53-q2-packed-157-20261010-r1"
LEASES = (
    (ROOT / "run/root-terminal-bench-r16/client.lock", 53, 4486194),
    (Path("/home/paperboy/workspace/projects/cachyos/ai/ds4-gufo/qualification/.pipeline.lock"), 53, 3232146),
    (Path("/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/download-gufo-native/download.lock"), 53, 3206482),
    (Path("/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/.qualification.lock"), 53, 3228451),
    (ROOT / "run/gpu-coordination/epochs" / BOOT / "gpu.lock", 53, 5078770),
)
MODEL = Path("/home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf")
MODEL_WITNESS = (53, 786094, 96505816384, 1787989371366313995, 1787989421761133727, 1787939182094821252)
def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def append(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def model_witness():
    stat = MODEL.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_atime_ns)


def state(guard=True):
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == BOOT, "boot changed"
    kfd = sorted(int(x) for x in os.listdir("/sys/class/kfd/kfd/proc"))
    cpu = [int(p.read_text()) / 1000 for d in Path("/sys/class/hwmon").glob("hwmon*")
           if (d / "name").read_text().strip() == "k10temp" for p in d.glob("temp*_input")]
    assert cpu, "CPU temperature unavailable"
    if guard:
        assert max(cpu) <= 98, ("CPU thermal limit", cpu)
    available = next(int(x.split()[1]) * 1024 for x in Path("/proc/meminfo").read_text().splitlines()
                     if x.startswith("MemAvailable:"))
    if guard:
        assert available >= 16 * 1024**3, ("RAM", available)
    assert model_witness() == MODEL_WITNESS, "model metadata changed"
    return {"utc": utc(), "kfd": kfd, "cpu_c": cpu, "mem_available": available, "model_stat": model_witness()}


def pid_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return {"pid": pid, "state": fields[0], "pgrp": int(fields[2]), "start": int(fields[19])}


def own_group_members(pgrp):
    members = []
    for p in Path("/proc").iterdir():
        if p.name.isdecimal():
            try:
                row = pid_identity(int(p.name))
            except PermissionError:
                continue
            if row and row["pgrp"] == pgrp:
                members.append(row)
    return members


def drain_owned_kfd(pid, timeout_seconds=30):
    """Wait only for this finished child's GPU client to disappear."""
    deadline = time.monotonic() + timeout_seconds
    samples = []
    while True:
        sample = state(guard=False)
        samples.append(sample)
        clients = set(sample["kfd"])
        if not clients:
            return samples
        if clients != {pid}:
            raise RuntimeError(f"foreign KFD client after child exit: {sorted(clients)}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"owned KFD client {pid} did not retire")
        time.sleep(0.2)



run_id = RUN_ID
stage = ROOT / "run" / run_id
evidence = stage / "evidence"
registry = ROOT / "run/gpu-coordination/epochs" / BOOT / "runs.jsonl"
release_path = evidence / "release.json"
release = json.loads(release_path.read_text())
assert release["plan_sha256"] == "dacbc7a1a3f10d8c21c87296f42de53c7baf42655d4e633f69212299e4d19761"
assert len(release["original_fds_released"]) == 5
assert sorted((x["device"],x["inode"]) for x in release["original_fds_released"]) == sorted((d,i) for _,d,i in LEASES)
assert sha((evidence / "collection.json").read_bytes()) == release["collection_sha256"]
assert sha((evidence / "strong-closure.json").read_bytes()) == release["strong_closure_sha256"]
tail = json.loads(registry.read_text().splitlines()[-1])
assert tail["label"] == run_id and tail["event"] == "window_release"
assert tail["receipt_sha256"] == sha(release_path.read_bytes())
collection = json.loads((evidence / "collection.json").read_text())
for name, digest in collection["artifacts"].items():
    assert sha((stage / name).read_bytes()) == digest, (name,"remote collection hash")
admission = json.loads((evidence / "admission.json").read_text())
identities = [admission["supervisor"]] + [json.loads(f.read_text()) for f in evidence.glob("*.child.json")]
scans = []
for scan in range(2):
    active=[]
    for identity in identities:
        current = pid_identity(identity["pid"])
        if current and current["start"] == identity["start"]:
            active.append(current)
        active += own_group_members(identity["pgrp"])
    assert not active, active
    sample = state(guard=False)
    assert not sample["kfd"], "KFD nonempty at external closure"
    ports=[]
    for f in (Path('/proc/net/tcp'),Path('/proc/net/tcp6')):
        for line in f.read_text().splitlines()[1:]:
            fields=line.split()
            if fields[3]=='0A' and int(fields[1].rsplit(':',1)[1],16) in (8000,19880):
                ports.append(fields[1])
    assert not ports, ports
    probes=[]
    try:
        for p,d,i in LEASES:
            fd=os.open(p,os.O_RDWR|os.O_NOFOLLOW)
            probes.append(fd)
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            st=os.fstat(fd)
            assert (st.st_dev,st.st_ino)==(d,i)==(p.stat().st_dev,p.stat().st_ino)
        scans.append({'at':utc(),'state':sample,'all_owned_identities_and_groups_retired':True,
                      'all_five_original_leases_verified_free':True,'ports_free':True})
    finally:
        for fd in reversed(probes):
            fcntl.flock(fd,fcntl.LOCK_UN)
            os.close(fd)
    time.sleep(0.2)
closure={'at':utc(),'run_id':run_id,'passed':True,'two_scans':scans,'retired_identities':identities,
         'collection_sha256':release['collection_sha256'],'strong_closure_sha256':release['strong_closure_sha256'],
         'release_sha256':sha(release_path.read_bytes()),'verified_remote_artifacts':len(collection['artifacts']),
         'independent_review_exit_code':json.loads((evidence/'review.result.json').read_text())['exit_code'],
         'containers_created':False,'future_grant':False,'gpu_reserved':False}
files={str(p.relative_to(stage)):base64.b64encode(p.read_bytes()).decode()
       for p in evidence.rglob('*') if p.is_file()}
print(json.dumps({'closure':closure,'files':files}))
