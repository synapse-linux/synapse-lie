# SPDX-License-Identifier: MIT
"""Review fresh Cython replies and compare explicit edits to the passing trajectory."""
import ast
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from audit_mini_close_replays import EVIDENCE, REPORTS, archived_tools, audited_stage, decode, read, require, sha
from audit_mini_history_failures import compare_cython_trials


PLAN = "f0f2dbacef8deb6c0b1aaec1b6ae8cbc33771d9be262df55526f820622208c08"
FIELD = re.compile(r"data\['(\w+)'\]")
SED = re.compile(r"""sed -i "(\d+)s/data\\\['(\w+)'\\\]/data\['(\w+)'\]/" pyknotid/representations/representation\.py\n""")


def observed_fields(step):
    lines = {}
    for item in step["observation"]["results"]:
        for n, text in re.findall(r"^(\d+):(.+)$", item["content"], re.M):
            field = FIELD.search(text)
            if field:
                lines[int(n)] = field[1]
    return lines


def explicit_edits(commands, before):
    """Recognize literal substitutions and explicit line sets. Never evaluate commands."""
    edits = {}
    for cmd in commands:
        match = SED.fullmatch(cmd)
        if match:
            edits[int(match[1])] = (match[2], match[3])
    if edits or not commands or not commands[0].startswith("python3 << 'EOF'\n"):
        return edits
    program = ast.parse(commands[0].split("\n", 1)[1].split("\nEOF\n", 1)[0])
    sets = {}
    for stmt in program.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in ("node_lines", "edge_lines"):
                values = stmt.value
                if isinstance(values, ast.Call) and isinstance(values.func, ast.Name) and values.func.id == "set":
                    values, = values.args
                sets[name] = ast.literal_eval(values)
    for stmt in ast.walk(program):
        if not isinstance(stmt, ast.If) or not isinstance(stmt.test, ast.Compare):
            continue
        cond = stmt.test
        if len(cond.ops) != 1 or not isinstance(cond.ops[0], ast.In):
            continue
        group = cond.comparators[0]
        if not isinstance(group, ast.Name) or group.id not in sets:
            continue
        fields = {}
        for body in stmt.body:  # Exclude the sibling branch of the if/elif.
            for call in ast.walk(body):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "replace":
                    old, new = (FIELD.fullmatch(a.value) for a in call.args)
                    if old and new:
                        fields[old[1]] = new[1]
        for n in sets[group.id]:
            if n in before and before[n] in fields:
                edits[n] = (before[n], fields[before[n]])
    return edits


def audit():
    folder = EVIDENCE / "mini-cython-fresh-turn-20261121-r1315"
    stage, receipts = audited_stage(folder, PLAN)
    with tempfile.TemporaryDirectory() as tmp:
        replay = Path(tmp) / "review.json"
        subprocess.run([sys.executable, "-B", stage / "review_capture.py", stage, PLAN, replay],
                       check=True, capture_output=True)
        reviewed = read(replay)
    require(reviewed == read(stage / "independent-review.json"), "replayed independent review")
    reader, _, parser = archived_tools()
    cohort = read(REPORTS / "mini-selected-medium-core19-2026-11-19.json")
    (original, historical_reasoning), _ = compare_cython_trials(cohort, reader)
    source, = (r for r in cohort["rows"] if r["task"] == "build-cython-ext")
    jobs = EVIDENCE / source["source"] / source["source"] / "q2/benchmark/jobs"
    trajectory, = jobs.glob("*-build-cython-ext/*__*/agent/trajectory.json")
    require(sha(trajectory) == source["native"]["trajectory_sha256"], "historical steps")
    steps = [r for r in read(trajectory)["steps"] if r["source"] == "agent"]
    before, after = observed_fields(steps[33]), observed_fields(steps[36])
    require(before.keys() == after.keys() and len(before) == 11, "observed field changes")
    target = {n: (old, after[n]) for n, old in before.items()}
    plan = read(stage / "plan.json")
    sessions = read(stage / "capture-session.json")["servers"]
    rows, scores = [], {}
    for case, record, proc in zip(plan["cases"], reviewed["cases"], sessions, strict=True):
        arm = case["arm"]
        inputs = read(stage / case["file"])
        parent = read(stage / ("original-" + arm + ".json"))
        require(parent["prefix_ids"] == historical_reasoning and
                inputs == {**parent, "prefix_ids": [], "seed": case["seed"]} and
                (inputs["prompt_ids"] == original) == (arm == "preserve"), "unforced matched input")
        checksum = record["vocabulary_sha256"]
        require(scores.setdefault(arm, checksum) == checksum, "first vocabulary row across seeds")
        data = stage / "capture" / record["name"] / "continuation-output.i32"
        ids = [v for v, in struct.iter_unpack("<i", data.read_bytes())]
        require(sha(data) == record["output_sha256"] and len(ids) == record["generated"], "reviewed IDs")
        answer, _, meta = decode(ids, plan["model_assets"]["qwen"]["stat"]["bytes"], check_loop=True)
        parsed = parser.parse_response(answer.decode())
        accepted = bool(answer.strip()) and not parsed.error
        calls = [c.keystrokes for c in parsed.commands] if accepted else []
        edits = explicit_edits(calls, before)
        shared = next((i for i, (a, b) in enumerate(zip(ids, historical_reasoning)) if a != b),
                      min(len(ids), len(historical_reasoning)))
        rows.append(dict(history=arm, seed=case["seed"], prompt_tokens=len(inputs["prompt_ids"]),
                         forced_response_tokens=0, common_prefix_with_historical_response=shared,
                         generated_tokens=len(ids), visible_bytes=len(answer), output_sha256=sha(data),
                         first_scores_sha256=checksum, stopped_naturally=record["natural_stop"],
                         loop_episodes=meta["token_loop_episodes"], parser_accepted=accepted,
                         commands=len(calls), marked_complete=parsed.is_task_complete if accepted else None,
                         refers_to_representation_file=any("representation.py" in c for c in calls),
                         proposes_vertex_and_edge_position=all(any(key in c for c in calls)
                              for key in ("vertex_position", "edge_position")),
                         explicit_line_edits=len(edits) if edits else None,
                         exact_target_line_map=(edits == target) if edits else None,
                         client_wall_seconds=proc["wall_seconds"]))
    return dict(plan_sha256=PLAN, task="build-cython-ext", turn=36, historical_response_prefix_tokens=62,
                original_rng_recovered=False, method="Four fresh C1 MTP generations from the physical prompt. "
                "Compare explicit line and key pairs to the 11 edits observed in the original passing trial. "
                "Null indicates that the proposal determines line numbers dynamically.",
                cases=rows, new_scored_tasks=0, generated_commands_executed=0, receipts=receipts)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
