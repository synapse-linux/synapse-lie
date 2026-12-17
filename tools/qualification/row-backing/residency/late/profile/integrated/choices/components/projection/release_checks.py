# SPDX-License-Identifier: MIT
"""Check common original-model Q4 retirement evidence and replay the per-run audit."""
from pathlib import Path

from matched_review import digest, read, require


def verified(stage, review):
    root = stage/"remote"
    plan = read(stage/"plan.json")
    key = digest(stage/"plan.json")
    strong, release = (read(root/n) for n in ("strong-closure.json", "release.json"))
    post = read(stage/"post-release.json")
    require(strong["plan_sha256"] == release["plan_sha256"] == key and
            release["strong_closure_sha256"] == digest(root/"strong-closure.json") == post["strong_sha256"]
            and post["release_sha256"] == digest(root/"release.json") and post["passed"]
            and post["scans"] == [dict(owned=[], kfd=[])]*2, "retirement")
    require(strong["failure"] is None and strong["retirement_passed"] and strong["registry_owned"]
            and strong["model_metadata_unchanged"] and all(
                p["actual_exit_code"] == 0 and not p["error"] and p["peak_cpu_mc"] <= plan["cpu_limit_mc"]
                for p in strong["phases"].values()), "phase failure")
    for name, value in strong["artifact_hashes"].items():
        require(Path(name).name == name and digest(root/name) == value, "inventory "+name)
    results = review(root, key)
    require(results == read(root/"review.stdout"), "review replay")
    return results
