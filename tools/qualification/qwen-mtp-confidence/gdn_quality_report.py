#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the two aborted AR cohorts and the post-repair quality comparison."""
import argparse
import json
from pathlib import Path

from gdn_pair.quality_cases import cases
from gdn_quality import compare, evaluate
from q4_serving import inventory, released_assets
from report import check, read


FAILED = (
    "beddaf80b4eaffe7775f5dd923f41f6734dbcb28d83558fc3445ca589342164e",
    "8e978e925919d374167ea458475dae690aea7b5253f6fa44037e75f6f2285327",
)
REPAIR = "b1e89dc4669a98f43e46469d9e6fac7687edff9efbe529153850453425c3cc30"
PHASES = ["quality-"+model+"-"+arm for model in ("q2", "q4") for arm in ("ar", "mtp", "pair")]
MISMATCH = ("FIRST_MATRIX_MISMATCH name=output phase=1 storage=8/8 k=2560/2560 m=248320/248320 "
            "rows=1 prefill=0 variant=12 route=2 allowed=11c half=10240/10240")
SINGLE = "LIE_QWEN_AR_BATCH_WITNESS sessions=1 target_rows=1"
WIDE = "LIE_QWEN_AR_BATCH_WITNESS sessions=8 target_rows=8"


def direct(root, phase="quality-q2-ar"):
    """Request IDs change across launches. Match the fixed question first."""
    data = {}
    forms = {json.dumps(messages, sort_keys=True): name for name, messages in cases(0)}
    for path in (root / (phase+"-witness")).glob("*.request.json"):
        req = read(path)
        messages = req["messages"]
        if len(messages) != 1:
            continue
        name = forms[json.dumps(messages, sort_keys=True)]
        check(name not in data, "duplicate task")
        base = path.name.removesuffix(".request.json") + ".0."
        meta = read(path.parent / (base+"witness.json"))
        prompt = read(path.parent / (base+"prompt.json"))
        ids = read(path.parent / (base+"output.json"))
        check(meta["retired"] and meta["physical_ids_complete"] and meta["cached_tokens"] == 0
              and len(prompt) == meta["prompt_tokens"] and len(ids) == meta["output_tokens"], name)
        data[name] = (prompt, ids, meta["finish"], meta["terminal_token"])
    check(len(data) == 8, "missing task")
    return data


def negative(scope, probe):
    root = scope / "remote"
    plan, closure, post = released_assets(scope, FAILED[probe], PHASES[:1] if probe else PHASES)
    work = plan["work"][1]
    check(set(closure["phases"]) == {"preflight-trace", work["name"]}
          and closure["failure"] == "Phase failed: quality-q2-ar"
          and read(root / "preflight-trace-exit.json")["actual_exit_code"] == 0
          and read(root / "quality-q2-ar-command.json")["argv"] == work["argv"]
          and read(root / "quality-q2-ar-exit.json")["actual_exit_code"] == 1
          and read(root / "quality-q2-ar.server-exit.json")["returncode"] == 1, "wrong abort")
    lines = (root / "quality-q2-ar.server.log").read_text().splitlines()
    check(lines.index(WIDE) < lines.index(SINGLE)
          and lines[-1] == "Worker failed: Qwen reached matrix launcher disagrees with admitted catalog"
          and [s for s in lines if s.startswith("FIRST_MATRIX_")] == ([MISMATCH] if probe else []),
          "AR failure signature")
    data = direct(root)
    finishes = [row[2] for row in data.values()]
    check(sorted(finishes) == [1]*6+[5]*2, "unexpected failed witnesses")
    return dict(plan_sha256=FAILED[probe], files=len(closure["artifact_hashes"]),
                server_sha256=plan["assets"]["trace"]["sha256"], strong_sha256=post["strong_sha256"],
                release_sha256=post["release_sha256"], worker_exit=1, review_exit=None,
                failed=sorted(k for k, row in data.items() if row[2] == 5),
                first_mismatch=MISMATCH if probe else None)


def prefix_agreement(before, after):
    changed = []
    for name, (prompt, ids, finish, terminal) in before.items():
        current, output, stop, end = after[name]
        check(prompt == current and stop == 1, name)
        if ids != output[:len(ids)] or (finish == 1 and (ids != output or terminal != end)):
            changed.append(name)
    return sorted(changed)


def cohort(root, phase):
    """Audit the SSE terminal events separately from scoring the reply text."""
    groups = read(root / (phase+".result.json"))["groups"]
    sizes = []
    for group in groups:
        sizes.append(sum(r["usage"]["prompt_tokens"] for r in group["replies"]))
        for reply in group["replies"]:
            reasons = [choice["finish_reason"] for _, frame in reply["frames"]
                       for choice in frame["choices"] if choice.get("finish_reason")]
            meta = read(root / (phase+"-witness") / (reply["id"]+".0.witness.json"))
            check(reasons == ["stop"] and meta["finish"] == 1, "unexpected terminal status")
    return sizes


def replay(scopes):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for receipt verification")
    negatives = [negative(scope, i) for i, scope in enumerate(scopes[:2])]
    scope = scopes[2]
    root = scope / "remote"
    receipt = inventory(scope, REPAIR, PHASES)
    check(not receipt["failure"] and receipt["review_exit"] == 0, "missing review")
    plans = [read(s / "plan.json") for s in scopes]
    for i, prior in enumerate(negatives):
        check(plans[i]["model_assets"] == plans[2]["model_assets"]
              and plans[i]["work"][1]["env"] == plans[2]["work"][1]["env"]
              and plans[i]["assets"]["driver"]["sha256"] == plans[2]["assets"]["driver"]["sha256"]
              and plans[i+1]["predecessor_release_sha256"] == prior["release_sha256"]
              and plans[i+1]["predecessor_strong_sha256"] == prior["strong_sha256"], "control drift")
    rows = {phase: evaluate(root, phase) for phase in PHASES}
    check(len({row["input_digest"] for row in rows.values()}) == 1, "different physical prompts")
    delta = compare(rows)
    check(read(root / "serving-review.json") == dict(plan_sha256=REPAIR, phases=rows, differences=delta),
          "review mismatch")
    for work in plans[2]["work"][1:]:
        phase = work["name"]
        _, model, arm = phase.split("-")
        rows[phase]["cohort_inputs"] = cohort(root, phase)
        rows[phase]["peak_cpu_mc"] = read(root / (phase+"-exit.json"))["peak_cpu_mc"]
        check(work["argv"][3] == plans[2]["model_assets"]["qwen_"+model]["path"]
              and work["env"]["LIE_DIAG_QWEN_GDN_PAIR"] == str(int(arm == "pair")), "selection drift")
        if arm == "ar":
            lines = (root / (phase+".server.log")).read_text().splitlines()
            check(WIDE in lines and SINGLE in lines[lines.index(WIDE)+1:]
                  and WIDE in lines[lines.index(SINGLE)+1:], "AR shrink or refill missing")
            rows[phase]["singletons"] = lines.count(SINGLE)
    after = direct(root)
    for control, old in zip(negatives, scopes[:2], strict=True):
        control["changed_prefixes"] = prefix_agreement(direct(old / "remote"), after)
    return dict(aborts=negatives, repaired=receipt, build=plans[2]["assets"]["trace"]["identity"]["build_id"],
                released_at=read(root / "release.json")["at"],
                phases=rows, differences=delta)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("scopes", type=Path, nargs=3)
    options = args.parse_args()
    print(json.dumps(replay(options.scopes), indent=2, sort_keys=True))
