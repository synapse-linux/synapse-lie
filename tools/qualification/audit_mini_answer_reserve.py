# SPDX-License-Identifier: MIT
"""Locate the first decode step affected by an answer reserve on original Mini requests."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_mini_close_replays import LOOP
from audit_mini_early_reasoning_budget import SUFFIX, intercept, read, require, sha
from audit_mini_loop_intervention import detector


def compare_loop_boundary(ids, reasoning_tokens, boundary):
    """Replay the production detector at the reserve boundary on the recorded path."""
    with TemporaryDirectory() as root:
        sample = Path(root) / "tokens.json"
        before = detector(ids[:boundary], min(reasoning_tokens, boundary), sample)
        end = detector(ids, reasoning_tokens, sample)
    return dict(episodes_by_reserve=before["episodes"],
                active_at_reserve=before["last_suffix_active"],
                period_at_reserve=before["last_period_tokens"] if before["last_suffix_active"] else None,
                episodes_at_end=end["episodes"], final_period=end["last_period_tokens"] if end["last_suffix_active"] else None,
                final_period_start=end["last_start"] if end["last_suffix_active"] else None)


def audit(folder, reserve):
    stage = folder / folder.name
    proof = read(folder / "collection-verification.json")
    closure = stage / "strong-closure.json"
    require(proof["inventory_verified"] and sha(closure) == proof["strong_sha256"], "strong closure")
    inventory = read(closure)["artifact_hashes"]

    def checked(path):
        require(sha(path) == inventory[str(path.relative_to(stage))], str(path))
        return read(path)

    plan = checked(stage / "plan.json")
    require(sha(stage / "plan.json") == proof["plan_sha256"], "frozen plan")
    args = plan["server_arguments"]
    require(args[args.index("--thinking") + 1] == "on" and "--mtp" in args, "thinking with MTP")
    require("--reasoning-budget" not in args and "--reasoning-answer-reserve" not in args,
            "existing server budget requires a different comparison")
    q = stage / "q2"
    tasks = {}
    for job in plan["evaluation"]["jobs"]:
        task = job["task"]
        bounds = [checked(q / f"{task}-{side}.json")["completions"]["last"]["job_id"]
                  for side in ("before", "after")]
        for number in range(bounds[0] + 1, bounds[1] + 1):
            require(number not in tasks, "overlapping task ranges")
            tasks[number] = task

    seen = set()
    affected = []
    outcomes = Counter()
    post_reasoning = []
    for path in sorted((q / "request-witness").glob("*.0.witness.json")):
        witness = checked(path)
        job = witness["job_id"]
        if job not in tasks:
            continue
        require(job not in seen and witness["retired"] and witness["physical_ids_complete"],
                "incomplete or duplicate request")
        seen.add(job)
        request = checked(path.with_name(path.name.replace(".0.witness.json", ".request.json")))
        require(set(request) <= {"model", "messages"} and request.get("messages"), "stock chat request")
        require(witness["reasoning_token_limit"] == 0, "effective pre-existing cap")
        capacity = witness["output_token_limit"]
        if witness["finish"] == 1 and 0 < witness["reasoning_tokens"] < witness["output_tokens"]:
            post_reasoning.append(witness["output_tokens"] - witness["reasoning_tokens"])
        require(capacity > reserve + len(SUFFIX), "reserve does not fit historical reply")
        budget = capacity - reserve
        start = budget - len(SUFFIX)
        # A natural reasoning close ends eligibility; a decode job can also stop
        # with reasoning still open at exactly the proposed intervention step.
        if witness["reasoning_tokens"] < start:
            outcomes["not_reached"] += 1
            continue
        ids = checked(path.with_name(path.name.replace("witness.json", "output.json")))
        require(len(ids) == witness["output_tokens"], "physical output")
        outcome = intercept(ids, budget, capacity)
        outcomes[outcome] += 1
        if outcome != "not_reached":
            affected.append(dict(task=tasks[job], job=job, prompt=witness["prompt_tokens"],
                                 reasoning=witness["reasoning_tokens"], generated=len(ids),
                                 output_limit=capacity, first_forced_offset=start,
                                 historical_finish=witness["finish"], outcome=outcome,
                                 exact_loop=compare_loop_boundary(ids, witness["reasoning_tokens"], start)))
    require(seen == set(tasks), "missing original physical requests")
    post_reasoning.sort()
    tail = dict(requests=len(post_reasoning), over_reserve=sum(n > reserve for n in post_reasoning))
    if post_reasoning:
        tail["p50"] = post_reasoning[(len(post_reasoning) - 1) // 2]
        tail["p95"] = post_reasoning[(95 * len(post_reasoning) - 1) // 100]
        tail["maximum"] = post_reasoning[-1]
    return dict(scope=folder.name, plan_sha256=proof["plan_sha256"], strong_sha256=proof["strong_sha256"],
                requests=len(seen), outcomes=dict(sorted(outcomes.items())), affected=affected,
                post_reasoning_tokens_on_stop_with_both_channels=tail)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reserve", required=True, type=int)
    cli.add_argument("trials", nargs="+", type=Path)
    args = cli.parse_args()
    require(args.reserve > 0, "positive reserve required")
    detector_sha = sha(LOOP)
    require(detector_sha == "88b4f0bc090152b7e84c8cbe24a3cb4f486889244d83baa34ed8ae7bad66abb2",
            "original physical token-loop detector")
    print(json.dumps(dict(answer_reserve=args.reserve, model_close_ids=SUFFIX,
                          loop_detector_sha256=detector_sha, original_scores_added=0,
                          scopes=[audit(p, args.reserve) for p in args.trials]), indent=2))
