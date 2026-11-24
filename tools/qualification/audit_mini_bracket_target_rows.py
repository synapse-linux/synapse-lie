# SPDX-License-Identifier: MIT
"""Compare the two Mini bracket configurations on earlier measured Q2 target rows."""
import json
import math
import struct

from audit_mini_bracket_phases import breaker_tables
from audit_mini_decision_histories import sampler
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, read, require, sha


def score(ns, raw, history, table, options, tokens):
    values, args = ns["adjust"](raw, None, ns["u32"](history), options, table, len(raw))
    ranked, count = ns["distributions"](values, args, len(raw))
    probabilities = {row.token: row.value for row in ranked[:count]}
    require(0 < count == len(probabilities) <= 20 and
            math.isclose(math.fsum(probabilities.values()), 1., rel_tol=0., abs_tol=1e-12),
            "filtered Q2 distribution")
    comparison, desired = tokens
    return dict(retained=count, desired_minus_comparison=values[desired] - values[comparison],
                comparison_probability=probabilities.get(comparison, 0.),
                desired_probability=probabilities.get(desired, 0.),
                stop_probability=probabilities.get(248046, 0.))


def capture(folder, report, tables, api, *, calendar):
    stage, = (EVIDENCE / folder).glob("collected-*")
    pins = report["closure"] if calendar else report
    require(sha(stage / "plan.json") == report["plan_sha256"] and
            sha(stage / "release.json") == pins["release_sha256"] and
            sha(stage / "strong-closure.json") == pins["strong_sha256"], "closed original capture")
    strong = read(stage / "strong-closure.json")
    require(strong["passed"] and read(stage / "external-check-exit.json")["actual_exit_code"] == 0,
            "retirement receipts")
    inventory = strong["artifact_hashes"]

    def checked(path):
        require(sha(path) == inventory[str(path.relative_to(stage))], path.name)
        return path

    plan = read(checked(stage / "plan.json"))
    roles = report["profile_replay"] if calendar else report["cases"]
    require(set(roles) == set(plan["case_sha256"]), "captured cases")
    results = []
    ns = api["ns"]
    for role, source in roles.items():
        cap = stage / "capture" / role
        file = checked(cap / "forced-frontier.f32")
        expected_hash = source["row_sha256"] if calendar else source["forced_row_sha256"]
        require(sha(file) == expected_hash == sha(checked(cap / "independent-forced-frontier.f32")),
                "independent full-vocabulary row")
        case_file = checked(stage / (role + ".case.json"))
        meta = read(checked(cap / "capture.json"))
        require(meta["capture_valid"] and meta["case_sha256"] == sha(case_file) == plan["case_sha256"][role],
                "captured physical input")
        case = read(case_file)
        history = (case["prompt_ids"] + case["prefix_ids"])[-64:]
        event = meta["arms"][0]["events"][0]
        require(sha(checked(cap / event["logits"])) == expected_hash and
                checked(cap / event["history"]).read_bytes() == struct.pack("<64I", *history),
                "draw and its history")
        raw = ns["f32"](file.read_bytes())
        require(len(raw) == 248320 and all(map(math.isfinite, raw)), "finite original model scores")
        # At both date positions compare the required zero with a one, even
        # where the historical model already chose the required zero.
        tokens = (16, 15) if calendar else (source["original_token"], source["alternative_token"])
        def pair(length, multiplier):
            opts = ns["opts"](allowed=length, mult=multiplier, window=64)
            return [score(ns, raw, history, table, opts, tokens) for table in tables]

        before, after = pair(8, 1.)
        if calendar:
            ref = source["profiles"]["earlier"]
            require((before["desired_probability"], before["comparison_probability"], before["retained"]) ==
                    (ref["zero_probability"], ref["one_probability"], ref["retained_tokens"]),
                    "published length-eight date control")
        else:
            for value, ref in zip(pair(11, 5.359375), ("selected", "bracket"), strict=True):
                archived = source["measurements"][ref]
                require((value["desired_probability"], value["comparison_probability"], value["retained"]) ==
                        (archived["p_legal"], archived["p_observed"], archived["ranked_support"]),
                        "published syntax control")
        results.append(dict(scope=plan["label"], role=role, source_plan_sha256=report["plan_sha256"],
                            row_sha256=expected_hash, original_next_id=source["observed_next_id"] if calendar else tokens[0],
                            comparison_id=tokens[0], desired_id=tokens[1], control=before, added_bracket=after))
    return results


if __name__ == "__main__":
    api = sampler()
    tables = breaker_tables(api)
    dates = read(REPORTS / "mini-regex-day-targets-r1268-2026-11-20.json")
    syntax = read(REPORTS / "mini-json-bracket-transfer-r1273-2026-11-20.json")
    rows = capture("mini-regex-day-targets-20261119-r1268", dates, tables, api, calendar=True)
    rows += capture("mini-json-bracket-targets-20261120-r1273", syntax, tables, api, calendar=False)
    print(json.dumps(dict(dry_multiplier=1, dry_allowed_length=8, dry_base=1.75, history=64,
                          temperature=1, top_k=20, top_p=.95, rows=rows,
                          scope="Four earlier Q2 target rows. Each comparison holds the full neural row and physical history fixed. No new model draw or task reward."), indent=2, allow_nan=False))
