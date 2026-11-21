# SPDX-License-Identifier: MIT
"""Locate the core's first forced-close opportunity in archived physical replies."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidence"
REPORTS = ROOT / "docs/development/validation"
SUFFIX = (198, 248069, 271)  # Qwen's newline, </think>, and answer separator.


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def intercept(output, budget, output_limit):
    """Compare token IDs only, before the first natural close or the recorded EOS."""
    limit = min(budget, output_limit - 1)
    if limit < len(SUFFIX):
        return "not_reached"
    start = limit - len(SUFFIX)
    try:
        close = output.index(SUFFIX[1])
    except ValueError:
        close = len(output)
    if start > close:
        return "not_reached"
    if start == len(output):
        return "at_stop"
    if tuple(output[start:start + len(SUFFIX)]) == SUFFIX:
        return "same_suffix"
    return "different_ids"


def controls():
    for output, budget, capacity, expected in [
        ([], 3, 100, "at_stop"), ([47], 3, 100, "different_ids"),
        ([47], 4, 100, "at_stop"), ([47], 5, 100, "not_reached"),
        ([47, *SUFFIX, 92], 4, 100, "same_suffix"),
        ([47, *SUFFIX, 92], 5, 100, "different_ids"),
        ([47, *SUFFIX, 92], 6, 100, "not_reached"),
        ([*SUFFIX, 92], 8192, 4, "same_suffix"),
        ([], 8192, 3, "not_reached"),
    ]:
        require(intercept(output, budget, capacity) == expected, "budget boundary control")


def archived_tools():
    scope = EVIDENCE / "halo-q2-mini-regex-budget8192-20261120-r1280"
    reader = scope / "audit-budget.py"
    require(sha(reader) == "ad45f9ccb37d8a1a0c822fcaf84a4216ea4084148e0e016581e4ed0dca01bba3", "turn reader")
    require(read(scope / "close-ids.json") == list(SUFFIX), "Qwen close IDs")
    loader = EVIDENCE / "halo-q2-mini-dry-onset11-transfer-20261119-r1263/summarize-selected-profile.py"
    require(sha(loader) == "32de09e3b9d39d9bcade957ee65f74532687de883192928b6d0012a9a896d9be", "Harbor audit loader")
    tools = runpy.run_path(str(loader))
    parser, parser_pin = tools["original_parser"]()
    require(parser_pin == "ba7eeaeb28e2f72ecdc5850617c77cc571692c68698306637cc2cfed41130688", "original parser")
    return runpy.run_path(str(reader))["turns"], tools["response_evidence"], parser


def load_cohort(turns, response_evidence, parser):
    source = REPORTS / "mini-selected-medium-core19-2026-11-19.json"
    require(sha(source) == "1eb6c6c10a4f520dea9050e01776eda43ce5cfb3d92807b1c7acbab456a32b1b", "first-attempt cohort")
    rows = []
    for task in read(source)["rows"]:
        folder = EVIDENCE / task["source"]
        native = task["native"]
        records = turns(folder, task["task"], task["receipt_sha256"], native["replies"] if native else None)
        if not records:
            continue
        trajectory, = (folder / folder.name / "q2/benchmark/jobs").glob(
            "*-" + task["task"] + "/*__*/agent/trajectory.json")
        require(sha(trajectory) == native["trajectory_sha256"], "original trajectory")
        steps = [s for s in read(trajectory)["steps"] if s["source"] == "agent"]
        for number, ((path, witness, checked), step) in enumerate(zip(records, steps, strict=True), 1):
            require(witness["reasoning_token_limit"] == witness["forced_reasoning_tokens"] == 0, "baseline cap")
            output = checked(path.with_name(path.name.replace(".witness.json", ".output.json")))
            event = response_evidence(step, parser)
            if event["native_parser_rejection_recorded"]:
                require(event["replay_matches_native_rejection"] and event["parser_error_category"], "original rejection")
            category = event["parser_error_category"] or "accepted"
            require(witness["finish"] == 1 and len(output) == witness["output_tokens"], "natural termination")
            n = witness["reasoning_tokens"]
            close = output.index(SUFFIX[1]) if SUFFIX[1] in output else None
            if category == "EMPTY_FINAL":
                require(close is None and n == len(output), "empty during reasoning")
            else:
                require(close is not None and close + 1 == n, "physical reasoning boundary")
            rows.append((task["task"], number, category, output, witness["output_token_limit"]))
    require(len(rows) == 230, "cohort size")
    return rows


def measure(rows, budget):
    counts = {}
    empty_strict = []
    empty_equal = []
    for task, number, category, ids, capacity in rows:
        outcome = intercept(ids, budget, capacity)
        counts.setdefault(category, Counter())[outcome] += 1
        if category == "EMPTY_FINAL" and outcome == "different_ids":
            empty_strict.append([task, number])
        if category == "EMPTY_FINAL" and outcome == "at_stop":
            empty_equal.append([task, number])
    return dict(cap_tokens=budget, by_original_parser_result=counts,
                empty_intercepted_strictly_before_stop=empty_strict, empty_at_recorded_stop=empty_equal)


def validate_budgeted(turns):
    source = REPORTS / "mini-budget-four-original-tasks-2026-11-21.json"
    result = []
    for task in read(source)["tasks"]:
        case = task["candidate"]
        folder = EVIDENCE / case["scope"]
        forced = []
        for number, (path, witness, checked) in enumerate(turns(
                folder, task["task"], case["receipt_sha256"], case["calls"]), 1):
            output = checked(path.with_name(path.name.replace(".witness.json", ".output.json")))
            limit = witness["reasoning_token_limit"]
            require(limit == 8192 and witness["finish"] == 1, "budgeted request")
            if witness["forced_reasoning_tokens"]:
                require(witness["forced_reasoning_tokens"] == len(SUFFIX)
                        and tuple(output[limit-len(SUFFIX):limit]) == SUFFIX, "actual forced suffix")
                forced.append(number)
            else:
                cut = intercept(output, limit, witness["output_token_limit"])
                require(cut in ("not_reached", "at_stop"), "unforced request reached trigger")
        result.append(dict(task=task["task"], actual_forced_turns=forced, turns=case["calls"],
                           receipt_sha256=case["receipt_sha256"]))
    require(sum(row["turns"] for row in result) == 84, "bounded cohort size")
    return result


def main():
    if not __debug__:
        raise RuntimeError("collection readers require enabled assertions")
    controls()
    turns, response_evidence, parser = archived_tools()
    rows = load_cohort(turns, response_evidence, parser)
    trial_budgets = {3, 32, 128, 256, 512, 2048, 8192}
    for _, _, category, output, _ in rows:
        if category == "EMPTY_FINAL":
            last = len(output) + len(SUFFIX)
            trial_budgets.update((last - 1, last, last + 1))
    return dict(cohort_sha256=sha(REPORTS/"mini-selected-medium-core19-2026-11-19.json"),
                close_ids=list(SUFFIX), replies=len(rows),
                original_parser_categories=Counter(row[2] for row in rows),
                actual_8192_runs=validate_budgeted(turns),
                archived_prefix_comparisons=[measure(rows,b) for b in sorted(trial_budgets)],
                scope="First forced-close opportunity on fixed original IDs. At-stop ties are separate. Changed burst widths, subsequent tokens, parser outcomes and rewards under lower budgets require a live run.")


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
