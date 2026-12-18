# SPDX-License-Identifier: MIT
"""Reconcile private Spark receipts, including retired unsuccessful windows."""
from datetime import datetime, timezone
from hashlib import sha256
import json


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def release(root):
    raw = (root / "plan.json").read_bytes()
    plan = json.loads(raw)
    record = json.loads((root / "post-release.log").read_bytes())
    files = record["files"]
    hashes = {key: digest(value.encode()) for key, value in files.items()}
    rc = int((root / "submit.exit").read_text())
    require(root.name == plan["label"] and digest(raw) == record["plan_sha256"]
            == (root / "plan.sha256").read_text().strip() and files["plan.json"].encode() == raw
            and record["passed"] and record["file_sha256"] == hashes, "receipt mismatch")
    result = json.loads(files["result.json"])
    obs = [json.loads(row) for row in files["observations.jsonl"].splitlines()]
    require(rc == record["exit"] == result["exit_code"] == result["child_exit_code"]
            and result["child_absent"] and not result["remaining_owned_identities"]
            and [result["lease"][key] for key in ("device", "inode")] == plan["original_lock"]
            and record["scans"] == [dict(gpu_clients=[], active_owned=[])] * 2
            and obs and all(not row["violations"] and row["gpu_uuid"] == plan["gpu"] for row in obs)
            and json.loads(files["retirement.json"]) == dict(private_build_removed=True,
                                                              container_absent=True), "release")
    info = dict(scope=root.name, plan_sha256=digest(raw), commit=plan["commit"], exit=rc,
                registry_sha256=record["registry_sha256"], artifacts=len(files), release_scans=2,
                ended_utc=datetime.fromtimestamp(result["ended_ns"]/1e9, timezone.utc).isoformat(),
                peak_sampled_gpu_c=max(row["gpu_c"] for row in obs),
                elapsed_s=result["elapsed_s"], source_sha256=plan["source_sha256"])
    if "strong-collection.json" in files:
        strong = json.loads(files["strong-collection.json"])
        require(strong["runtime_gates_passed"] and not strong["future_grant"]
                and strong["plan_sha256"] == digest(raw)
                and all(hashes[key] == expected for key, expected in strong["artifact_hashes"].items())
                and strong["binary_sha256"] == dict(line.split()[::-1]
                                                     for line in files["binary-list.txt"].splitlines()),
                "collection")
        info.update(collection_sha256=hashes["strong-collection.json"],
                    binaries_sha256=strong["binary_sha256"])
    else:
        require(rc != 0, "missing collection on success")
    return plan, files, info
