#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Freeze one unchanged-control repeat after the retained first-request stall."""
import datetime as dt
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
prep = Path(__file__).resolve().parent
oldprep = prep.with_name("glm53-q2-packed-157-preparation-r1")
old = "glm53-q2-packed-157-20261010-r1"
new = "glm53-q2-packed-157-20261010-r2"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
result_path = root / "config" / (old + "-results.json")
result = json.loads(result_path.read_text())
plan = json.loads((root / "config" / (old + "-plan.json")).read_text())
runner = (oldprep / "window.py").read_text()
runner = runner.replace(old, new).replace("preparation-r1", "preparation-r2")
runner = runner.replace(plan["predecessor"]["release_sha256"], result["release_sha256"])
runner = runner.replace(plan["predecessor"]["strong_closure_sha256"], result["strong_closure_sha256"])
runner = runner.replace(plan["predecessor"]["label"], old)
runner = runner.replace('PREDECESSOR_LABEL / "strong-closure.json"', 'PREDECESSOR_LABEL / "evidence/strong-closure.json"')
runner = runner.replace('len(plan["commands"]) == 2 and len(plan["input_preflights"]) == 2',
                        'len(plan["commands"]) == 1 and len(plan["input_preflights"]) == 1')
review = (oldprep / "review.py").read_text()
review = review.replace("the two frozen 2K core-bench measurements", "one unchanged 2K control repeat")
review = review.replace('(\"parent\", \"2k\"), (\"candidate\", \"2k\")', '(\"parent\", \"2k\")')
for name, source in (("window.py", runner), ("review.py", review)):
    compile(source, str(prep / name), "exec")
    with (prep / name).open("x") as f:
        f.write(source)
plan.update({
    "run_id": new, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    "scope": "One unchanged saved-composite original GLM Q2 2K AR core request on .157. The first control in r1 has 244 seconds outside executor PP/TG and anomalously low PP; repeat only that exact control, retaining the r1 candidate and all original samples. No binary rebuild, changed tokens, profiler or integration test.",
    "runner": str((prep / "window.py").relative_to(root)), "runner_sha256": sha(prep / "window.py"),
    "reviewer": str((prep / "review.py").relative_to(root)), "reviewer_sha256": sha(prep / "review.py"),
    "controller_provenance": "Successful r1 five-FD controller and CPU timing/hash reviewer, reduced to one identical control request and anchored to r1 closure.",
    "binaries": {"parent": plan["binaries"]["parent"]},
    "commands": plan["commands"][:1], "input_preflights": plan["input_preflights"][:1],
    "maximum_window_seconds": 600,
    "window_timeout_policy": "One command bounded to300 seconds, one masked CPU-only input check, collection/review and strong closure. No automatic additional repeat or future reservation.",
    "coordination_file": "config/" + new + "-coordination.json",
    "predecessor": {"label": old, "release_sha256": result["release_sha256"],
                    "strong_closure_sha256": result["strong_closure_sha256"],
                    "external_closure_sha256": result["external_closure_sha256"]},
    "performance_contract": "Repeat only the exact saved control with the same physical IDs/C1/chunk2048/TG128/cache0 and timers after the first-request outlier. Compare with the retained r1 candidate; preserve the initial control and every timer. No quality/sequence-equality gate, averaging or stall subtraction. No cross-host attribution.",
})
plan["source_pins"].update({str(result_path.relative_to(root)): sha(result_path),
                           str(Path(__file__).relative_to(root)): sha(Path(__file__))})
plan_path = root / "config" / (new + "-plan.json")
with plan_path.open("x") as f:
    json.dump(plan, f, indent=2)
    f.write("\n")
footer = (oldprep / "external-closure-source.py").read_text().split("run_id = RUN_ID\n", 1)[1]
footer = footer.replace(result["plan_sha256"], sha(plan_path))
external = runner.split("def collect(", 1)[0] + "run_id = RUN_ID\n" + footer
with (prep / "external-closure-source.py").open("x") as f:
    f.write(external)
with (prep / "collect.py").open("x") as f:
    f.write((oldprep / "collect.py").read_text().replace(old, new))
print(json.dumps({"plan": str(plan_path.relative_to(root)), "sha256": sha(plan_path)}))
