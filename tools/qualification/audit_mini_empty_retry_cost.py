# SPDX-License-Identifier: MIT
"""Count observed work around empty replies on each original scored suite."""
from collections import Counter
import json

from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, archived_tools, read, require, sha
from audit_mini_history_shapes import joined_scope
from mini_parser_evidence import response_evidence


def costs(rows):
    return dict(replies=len(rows), output_tokens=sum(r["output_tokens"] for r in rows),
                prefill_ns=sum(r["prefill_ns"] for r in rows),
                decode_ns=sum(r["decode_ns"] for r in rows))


def audit(scope, parser):
    name = scope["scope"]
    stage = EVIDENCE / name / name
    _, checked, turns, unjoined = joined_scope(name, scope["strong_sha256"])
    eligible = {r["job"]: r for r in scope["hits"]}
    tasks = {}
    for task, turn, step, job, witness, path in turns:
        require(witness["retired"] and witness["physical_ids_complete"] and
                witness["output_tokens"] == step["metrics"]["completion_tokens"], "native usage")
        category = response_evidence(step, parser)["parser_error_category"]
        if job in eligible:
            hit = eligible[job]
            require((task, turn, category) == (hit["task"], hit["turn"], "EMPTY_FINAL") and
                    sha(path.with_name(path.name.replace(".witness.", ".output."))) ==
                    hit["output_ids_sha256"], "eligible source turn")
        tasks.setdefault(task, []).append(dict(turn=turn, job=job, error=category,
            native_actions=len(step.get("tool_calls") or []),
            **{key: witness[key] for key in ("prefill_ns", "decode_ns", "output_tokens")}))

    episodes = []
    rejected_by_task = {}
    for task, rows in tasks.items():
        by_category = {}
        for row in rows:
            if row["error"]:
                by_category.setdefault(row["error"], []).append(row)
        if by_category:
            rejected_by_task[task] = {error: costs(group) for error, group in by_category.items()}
        entry, = (stage / "q2/benchmark/jobs").glob("*-" + task + "/*__*/result.json")
        native = checked(entry)
        reward = (native.get("verifier_result") or {}).get("rewards")
        start = 0
        while start < len(rows):
            if rows[start]["job"] not in eligible:
                start += 1
                continue
            end = start + 1
            while end < len(rows) and rows[end]["error"]:
                end += 1
            rejected = rows[start:end]
            following = rows[end] if end < len(rows) else None
            episodes.append(dict(task=task, reward=reward, receipt_sha256=sha(entry),
                first_turn=rejected[0]["turn"], last_rejected_turn=rejected[-1]["turn"],
                matching_jobs=[r["job"] for r in rejected if r["job"] in eligible],
                rejected_replies=costs(rejected), categories=dict(Counter(r["error"] for r in rejected)),
                next_accepted=following))
            start = end + 1
    all_rows = [r for rows in tasks.values() for r in rows]
    reached = [j for e in episodes for j in e["matching_jobs"]]
    require(len(reached) == len(set(reached)) and set(reached) == set(eligible), "retry coverage")
    rejected = [r for r in all_rows if r["error"]]
    categories = {error: costs([r for r in rejected if r["error"] == error])
                  for error in sorted({r["error"] for r in rejected})}
    return dict(scope=name, strong_sha256=scope["strong_sha256"], unjoined_jobs=unjoined,
                all_scored_turns=costs(all_rows), all_parser_rejections=costs(rejected), categories=categories,
                rejected_by_task=rejected_by_task,
                eligible_empty_replies=costs([r for r in all_rows if r["job"] in eligible]),
                retry_episodes=episodes, next_accepted_total=costs([e["next_accepted"] for e in episodes
                                                                  if e["next_accepted"] is not None]))


if __name__ == "__main__":
    source = REPORTS / "mini-open-reasoning-eos-r1355-2026-11-22.json"
    parser = archived_tools()[2]
    print(json.dumps(dict(eligibility_sha256=sha(source), scopes=[
        audit(scope, parser) for scope in read(source)["scopes"]],
        timing="Core prefill and decode from retired requests. Each retry episode is counted once. "
               "The next accepted reply performed new work. No elapsed-time saving is inferred.",
        new_task_attempts=0), indent=2))
