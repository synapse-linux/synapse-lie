# SPDX-License-Identifier: MIT
"""Compare scored stock SQLite tasks, including physical answer and command fidelity."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from audit_mini_close_replays import CATALOG, DECODER, decode
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, archived_tools, read, require, sha
from mini_physical_boundary import physical_turn_evidence
from mini_verifier_evidence import ctrf_summary

TASK = "sqlite-with-gcov"
PARSER = "agents/terminus_2/terminus_json_plain_parser.py"
PARSER_SHA = "ba7eeaeb28e2f72ecdc5850617c77cc571692c68698306637cc2cfed41130688"


def duration(record):
    start = datetime.fromisoformat(record["started_at"])
    end = datetime.fromisoformat(record["finished_at"])
    return (end - start).total_seconds()


def port_observations(folder):
    """Describe observed TCP transitions separately from the keeper's original checks."""
    trace = folder / "port-states.jsonl"
    rows = [json.loads(line) for line in trace.read_bytes().splitlines()]
    released_at = datetime.fromisoformat(read(folder / folder.name / "release.json")["released_at"])
    post = [row for row in rows if row["released"]]
    require(post and all(datetime.fromisoformat(row["at"]) >= released_at for row in post), "release sample times")
    require(all(set(row["states"]) == {"8000", "19880"} for row in post), "sampled service ports")
    result = {}
    for port in ("8000", "19880"):
        previous = None
        events = []
        for row in post:
            states = row["states"][port]
            if states != previous:
                elapsed = (datetime.fromisoformat(row["at"]) - released_at).total_seconds()
                events.append(dict(seconds_after_release=round(elapsed, 3),
                                   linux_tcp_state_counts=states))
                previous = states
        result[port] = events
    return dict(observation_sha256=sha(trace), after_release=result,
                linux_states={"01":"ESTABLISHED","06":"TIME_WAIT","0A":"LISTEN"})


def inspect(folder, reader, parser, receipt_pin=None):
    stage = folder / folder.name
    proof = read(folder / "collection-verification.json")
    for filename, key in (("plan", "plan"), ("strong-closure", "strong"), ("release", "release")):
        require(sha(stage / (filename + ".json")) == proof[key + "_sha256"], filename)
    require(proof["inventory_verified"] and proof["external_passed"], "verified collection")
    inventory = read(stage / "strong-closure.json")["artifact_hashes"]

    def checked(path):
        require(sha(path) == inventory[str(path.relative_to(stage))], str(path.name))
        return read(path)

    plan = checked(stage / "plan.json")
    require(plan["harbor_original_sources"][PARSER] == PARSER_SHA, "original plain-text parser")
    q = stage / "q2"
    job, = (j for j in plan["evaluation"]["jobs"] if j["task"] == TASK)
    trial, = (q / "benchmark/jobs" / job["job_name"]).glob("*__*/result.json")
    if receipt_pin:
        require(sha(trial) == receipt_pin, "historical receipt")
    receipt = checked(trial)
    require(receipt["task_name"] == f"terminal-bench/{TASK}", "native task identity")
    trajectory = trial.parent / "agent/trajectory.json"
    steps = [s for s in checked(trajectory)["steps"] if s["source"] == "agent"]
    before, after = [checked(q / f"{TASK}-{side}.json") for side in ("before","after")]
    records = reader(folder, TASK, sha(trial), len(steps))
    count = Counter()
    turns = []
    for turn, (step, (wf, item, bound)) in enumerate(zip(steps, records, strict=True), 1):
        ids = bound(wf.with_name(wf.name.replace("witness.json","output.json")))
        require(len(ids) == item["output_tokens"] and
                item["prompt_tokens"] == step["metrics"]["prompt_tokens"], "physical request usage")
        answer, thought, meta = decode(ids, plan["model_assets"]["qwen"]["stat"]["bytes"])
        native = physical_turn_evidence(step, answer, thought, parser)
        count["commands"] += native["native_commands"]
        count["warnings"] += native["original_parser_warning"]
        count["forced_tokens"] += item["forced_reasoning_tokens"]
        empty = not answer.strip()
        if empty or native["native_parser_rejection"] or native["original_parser_warning"]:
            turns.append(dict(turn=turn, physical_job=item["job_id"], visible_bytes=len(answer),
                blank=empty, reasoning_open=meta["reasoning_open"], output_tokens=len(ids),
                category=native["parser_error_category"], warning=native["original_parser_warning"],
                commands=native["native_commands"], finish=item["finish"]))
    metrics = checked(q / f"task-metrics/{TASK}-audit.json")
    require(metrics["task_receipt_sha256"] == sha(trial), "original task metrics")
    checks = checked(trial.parent / "verifier/ctrf.json")
    def delta(section, key):
        return after[section][key] - before[section][key]

    require(delta("scheduler","forced_reasoning_tokens") == count["forced_tokens"], "forced token count")
    require(sum(delta("completions",key) for key in ("empty_open","empty_closed","empty_no_reasoning"))
            == sum(x["blank"] for x in turns), "physical and server empty-answer count")
    command_args = plan["server_arguments"]
    initial_check = stage / "external-check.json"
    reconciliation = proof.get("postrelease_reconciliation")
    initial_exit = read(stage / "external-check-exit.json")["actual_exit_code"]
    external = read(initial_check)
    recheck_exit = None
    if reconciliation:
        require(sha(initial_check) == reconciliation["original_external_sha256"] and
                reconciliation["actual_fresh_exit_code"] == 0, "reconciled external check")
        external = reconciliation["fresh_external"]
        recheck_exit = 0
    else:
        require(initial_exit == 0, "failed external check requires independent reconciliation")
    require(external["passed"] and external["registry_tail"]["receipt_sha256"] == proof["release_sha256"],
            "external checker release identity")
    return dict(scope=folder.name, attempts=plan["evaluation"]["attempts"], plan_sha256=proof["plan_sha256"],
                task_checksum=receipt["task_checksum"], server_sha256=plan["server_sha256"], receipt_sha256=sha(trial),
                trajectory_sha256=sha(trajectory), reward=(receipt.get("verifier_result") or {}).get("rewards"),
                exception=(receipt.get("exception_info") or {}).get("exception_type"),
                verifier=ctrf_summary(checks), checks={t["name"]:t["status"] for t in checks["results"]["tests"]},
                wall_seconds=duration(receipt),
                phase_seconds={phase:duration(receipt[phase]) for phase in
                               ("environment_setup", "agent_setup", "agent_execution", "verifier")},
                model_requests=len(records), physically_matched_turns=len(steps), terminal_commands=count["commands"],
                parser_warnings=count["warnings"], turns_with_empty_or_parser_feedback=turns,
                generated_tokens=delta("scheduler","generated_tokens"), reasoning_tokens=delta("scheduler","reasoning_tokens"),
                forced_reasoning_tokens=count["forced_tokens"], exact_loops=delta("token_loops","episodes"),
                core_rates={k:v["tokens_per_second"] for k,v in metrics["canonical_phase_deltas"].items()},
                object_guard="--require-reasoning-object" in command_args, loop_policy=after["token_loops"]["policy"]["mode"],
                requested_effort=plan["evaluation"]["server_default_reasoning_effort"],
                mtp="--mtp" in command_args, dry_history_tokens=plan["expected_dry_defaults"]["penalty_last_n"],
                parser_sha256=plan["harbor_original_sources"][PARSER],
                source_archive_sha256=plan["benchmark_source_manifest"]["archive_sha256"],
                lease_policy=plan["lease_policy"], verified_hashes=proof["artifact_hashes_verified"],
                initial_external_exit=initial_exit, recheck_exit=recheck_exit,
                initial_ports_free=read(initial_check)["ports_free"], recheck_ports_free=external["ports_free"],
                strong_sha256=proof["strong_sha256"], release_sha256=proof["release_sha256"])


def compare(candidate):
    require(sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f" and
            sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d",
            "Qwen physical decoder")
    reader, _, parser = archived_tools()
    cohort = read(REPORTS / "mini-selected-medium-core19-2026-11-19.json")
    row, = (x for x in cohort["rows"] if x["task"] == TASK)
    original = inspect(EVIDENCE / row["source"], reader, parser, row["receipt_sha256"])
    require([t["turn"] for t in original["turns_with_empty_or_parser_feedback"] if t["blank"]] == [8],
            "original empty SQLite turn")
    result = dict(task=TASK, historical_medium=original, published_gufo_q4_seconds=row["gufo_s"],
                  trajectories_independently_sampled=True)
    if candidate:
        current = inspect(candidate.resolve(), reader, parser)
        require(current["attempts"] == 1 and current["object_guard"] and current["loop_policy"] == "close-reasoning",
                "candidate scope")
        require(current["requested_effort"] == "medium" and current["mtp"], "medium with MTP")
        for key in ("source_archive_sha256", "task_checksum", "parser_sha256", "requested_effort",
                    "mtp", "dry_history_tokens"):
            require(original[key] == current[key], key)
        result["current_medium"] = current
        if (candidate / "port-states.jsonl").is_file():
            result["postrelease_tcp_observations"] = port_observations(candidate.resolve())
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", nargs="?", type=Path)
    print(json.dumps(compare(cli.parse_args().trial), indent=2, allow_nan=False))
