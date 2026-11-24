# SPDX-License-Identifier: MIT
"""Count native pytest warnings separately from parser diagnostics and task scores."""
import json
from pathlib import Path
import re

from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, read, require, sha


FOOTER = re.compile(
    r"^(?:=+\s*)?((?:\d+ (?:passed|failed|skipped|errors?|xfailed|warnings?)(?:,\s*)?)+)"
    r"\s+in\s+[\d.]+s\b.*$", re.MULTILINE
)
WARNING = re.compile(r"^  (/[^\n]*?):(\d+): (\w*Warning): ", re.MULTILINE)


def audit(name, strong_sha):
    root = EVIDENCE / name / name
    require(sha(root / "strong-closure.json") == strong_sha, "scope inventory")
    inventory = read(root / "strong-closure.json")["artifact_hashes"]
    plan = read(root / "plan.json")
    require(sha(root / "plan.json") == read(root / "strong-closure.json")["plan_sha256"], "task list")
    checked_footers = {}
    findings = []
    for job in plan["evaluation"]["jobs"]:
        result, = (root / "q2/benchmark/jobs" / job["job_name"]).glob("*__*/result.json")
        output = result.parent / "verifier/test-stdout.txt"
        for path in (result, output):
            require(sha(path) == inventory[str(path.relative_to(root))], path.name)
        text = output.read_text()
        footer, = FOOTER.findall(text)
        count = re.search(r"(\d+) warnings?\b", footer)
        checked_footers[job["task"]] = sha(output)
        if count is None:
            require("warnings summary" not in text, "warning details without final count")
            continue
        section = text.split("warnings summary", 1)[1].split("-- Docs:", 1)[0]
        sites = set()
        for path, _, category in WARNING.findall(section):
            if "/site-packages/" in path:
                source = "installed package"
                path = path.split("/site-packages/", 1)[1].split("/", 1)[0]
            elif path.startswith("/tests/"):
                source = "original verifier"
            elif path == "/app/headless_terminal.py":
                source = "generated task file"
            else:
                source = "other"
            sites.add((category, source, path))
        require(bool(sites), "no warning source lines")
        native = read(result)
        findings.append(dict(task=job["task"], count=int(count[1]), pytest=footer,
                             sites=sorted(sites), receipt_sha256=sha(result),
                             reward=(native.get("verifier_result") or {}).get("rewards"),
                             exception=(native.get("exception_info") or {}).get("exception_type")))
    return dict(scope=name, strong_sha256=strong_sha, verified_footers=checked_footers,
                reported_warnings=sum(r["count"] for r in findings), affected=findings)


if __name__ == "__main__":
    full = read(REPORTS / "mini-object-grammar-stock-suites-2026-11-21.json")["suites"]
    repeats = read(REPORTS / "mini-three-medium-reruns-r1359-2026-11-22.json")["trials"]
    rows = [audit(s["scope"], s["strong_sha256"]) for s in full]
    rows.extend(audit(r["source"], r["strong_sha256"]) for r in repeats)
    print(json.dumps(dict(count_source="pytest final summary in the original verifier stdout",
                          parser_warnings_included=False, native_scores_changed=False, scopes=rows),
                     indent=2))
