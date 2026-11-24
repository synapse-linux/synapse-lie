# SPDX-License-Identifier: MIT
"""Read-only audit of the saved R699 failed workload and successful retirement."""
import collections
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
RUN = BASE / "lie-ssm-group8-model8k-20261101-r699"
PLAN = "35b6cc0697d49dbb20d258fce40a8a3bc11bd4e89957299cb74a295884c2b31b"
STRONG = "e7a74ffb774055d1162375278ed399e7a47700090e7e624e6bf333f8b34e9ed7"
RELEASE = "5e303560b6c1c7ecd7c5cdca4baf1b5a1d55183a1c77d7bab1c2b25eef0ad787"
ERROR = "core job failed: HC normalized-view ownership changed"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def main():
    plan = read(RUN / "plan.json")
    strong = read(RUN / "strong-closure.json")
    release = read(RUN / "release.json")
    external = read(BASE / "external-check.json")
    verification = read(BASE / "verification.json")
    driver = read(BASE / "actual-window-driver-result.json")
    case = read(RUN / "0-profile-control-8192-exit.json")
    assert digest(RUN / "plan.json") == digest(BASE / "window-plan.json") == PLAN
    assert digest(RUN / "strong-closure.json") == STRONG
    assert digest(RUN / "release.json") == RELEASE
    assert strong["plan_sha256"] == release["plan_sha256"] == PLAN
    assert release["strong_closure_sha256"] == STRONG
    assert strong["passed"] is False and release["passed"] is False
    assert not strong["future_grant"] and not release["future_grant"]
    assert strong["observer_error"] is None
    assert strong["commands"] == [{"actual_exit_code": 1,
                                    "case": "profile-control-8192", "index": 0}]
    assert case["actual_exit_code"] == case["model_exit_code"] == 1
    assert case["model_timed_out"] is False
    assert case["independent_case_review_exit"] is None
    assert driver["actual_child_exit_code"] == 1 and not driver["timeout"]
    assert plan["execute_case_indices"] == list(range(8))
    assert plan["leases"] == plan["ports"] == []
    assert plan["lease_policy"] == "owner-waived-five-fds"

    artifacts = strong["artifact_hashes"]
    assert len(artifacts) == verification["artifact_hashes_verified"] == 30
    for name, expected in artifacts.items():
        path = RUN / name
        if not path.exists():
            assert name == "qwen-bench", ("missing saved artifact", name)
            path = ROOT / plan["local_inputs"][name]
        assert digest(path) == expected, ("artifact mismatch", name)

    assert external["passed"] and external["boot_matches"]
    assert external["model_metadata_unchanged"] and external["receipts_match"]
    assert external["release_sha256"] == RELEASE
    assert external["registry_tail"]["receipt_sha256"] == RELEASE
    assert external["registry_tail"]["strong_closure_sha256"] == STRONG
    assert external["registry_tail"]["event"] == "window_release"
    for scans in (strong["scans"], external["scans"]):
        assert len(scans) == 2
        for scan in scans:
            assert scan["kfd"] == [] and all(not v for v in scan["groups"].values())
            assert not scan.get("owned_pids", [])

    events = [json.loads(line) for line in
              (RUN / "0-profile-control-8192.jsonl").read_text().splitlines()]
    failures = [event for event in events if event.get("event") == "failed"]
    assert failures == [{"event": "failed", "exit_code": 1, "error": ERROR}]
    assert not any(event.get("event") in ("job", "result") for event in events)
    trace = next(RUN.glob("*-profile/*/*kernel_trace.csv"))
    with trace.open(newline="") as source:
        rows = list(csv.DictReader(source))
    names = collections.Counter(row["Kernel_Name"] for row in rows)
    assert rows, "partial model GPU execution must remain visible"
    group8 = sum(v for k, v in names.items() if "DenseF16SsmGrid8Kernel" in k)
    group4 = sum(v for k, v in names.items() if "DenseF16SsmGrid4FixedKernel" in k)
    assert group8 == group4 == 0
    result = {
        "schema": "lie.ssm-group8-model-failure-audit.v1",
        "audit_passed": True,
        "workload_passed": False,
        "plan_sha256": PLAN, "strong_sha256": STRONG, "release_sha256": RELEASE,
        "released_at": release["released_at"],
        "artifact_hashes_verified": len(artifacts),
        "planned_commands": 8, "attempted_commands": 1,
        "failed_case": "profile-control-8192", "actual_exit_code": 1,
        "model_error": ERROR, "root_cause_proven": False,
        "partial_model_GPU_dispatches": len(rows),
        "target_group4_dispatches": group4, "target_group8_dispatches": group8,
        "ABBA_started": False, "model_PP_TG_measured": False,
        "quality_assessed": False, "independent_model_review_ran": False,
        "retirement_verified": True, "future_grant": False,
        "lease_policy": plan["lease_policy"],
        "scope": "saved artifacts and external scans; no new GPU or live observation",
    }
    (BASE / "failure-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
