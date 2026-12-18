# SPDX-License-Identifier: MIT
"""Freeze a standalone, standard-library review for the fixed 2048 Q2 C8 cohort."""
import hashlib
import inspect

import c8_fixed_2k as fixed
import c8_serial_compare as serial
from report import check
from c8_fixed_2k import compare_calls

PRIOR = "1059cae3c4b326a850b416f2fbdfa24ed37c63b5134897def87cc5e596c9228a"


def require_fixed_profile(plan):
    """Allow a two-position comparison only on this fixed, greedy vector path."""
    identity = plan["expected"]["q2-mtp"]["identity"]
    check(identity["mode"] == "mtp" and identity["generation"]["temperature"] == 0
          and identity["mtp_draft_tokens_requested"] == 0 and identity["users"] == 8
          and identity["cohort_prompt_tokens"] == identity["prefill_capacity"] == 2048
          and identity["scheduler_policy"] == "cold-exclusive", "not the fixed MTP profile")
    for step in plan["work"]:
        name = step["name"]
        if not name.startswith("q2-mtp"):
            continue
        env = step["env"]
        check("--mtp" in step["argv"] and env.get("LIE_QWEN_MTP_DS4_DEPTH") == "2"
              and env.get("LIE_DIAG_QWEN_BATCH_ADAPTIVE_SECOND_DRAFT") == "0"
              and env.get("LIE_DIAG_QWEN_BATCH_TWO_DRAFTS") == "0"
              and env.get("LIE_DIAG_QWEN_BATCH_COST_AWARE", "0") == "0"
              and env.get("LIE_DIAG_QWEN_BATCH_WITNESS", "0") == str(int(name.endswith("-probe")))
              and env.get("LIE_DIAG_QWEN_GDN_NARROW") == str(int("mtpnarrow" in name)),
              "unsupported verifier profile "+name)


def compare_dispatch(left, right):
    """Reconcile positions and grants all the way from prompt completion to TG128."""
    changes = compare_calls(left, right)
    cursor = {user: 2048 for user in range(1, 9)}
    for index, row in enumerate(left):
        users = row["users"]
        check(users == [u for u in range(1, min(index+1, 8)+1) if cursor[u] < 2176]
              and len(users) == row["width"] > 0, "missing or reordered user")
        for u, pos, used in zip(users, row["cursor"], row["emitted"], strict=True):
            check(pos == cursor[u], "user cursor discontinuity")
            cursor[u] += used
    check(set(cursor.values()) == {2176}, "incomplete user retirement")
    return changes


def finish_review(root, pin, trials, probes):
    """Validate prompt ownership, speculative decisions, resources and emitted tokens."""
    require_fixed_profile(read(root/"plan.json"))
    names = ["q2-"+arm+"-0-probe" for arm in ARMS]
    check(list(probes) == names and list(trials) == names+order(), "unexpected workload")
    reference, control, candidate = [probes[key] for key in names]
    check(control["frontiers"] == candidate["frontiers"], "changed MTP prompt state")
    layouts, grants, dispatch = [], {}, []
    for name in names:
        events = probes[name]
        lines = (root/(name+".stderr")).read_text().splitlines()
        grants[name] = intervals(lines, prompt_tokens=2048)
        layouts.append(typed_sections(lines, 128 if name == names[0] else 135))
        check(events["gaps"] == [1]*7 and len(events["routes"]) == 8
              and events["routes"] == reference["routes"], "changed prompt dispatch")
        check([f["logits"] for f in events["frontiers"]] ==
              [f["logits"] for f in reference["frontiers"]], "changed prompt logits")
        if name != names[0]:
            calls = verify_transition(lines, "narrow" in name)
            check([x["width"] for x in calls] == events["widths"], "wrong widths")
            dispatch.append(calls)
    check(layouts[1] == layouts[2] and
          [state_delta(a, b, prompt_tokens=2048) for a, b in zip(layouts[0], layouts[1], strict=True)]
          == [127]*8, "wrong target or predictor state")
    changes = compare_dispatch(*dispatch)
    pairs = [sum(x["pair"] for x in calls) for calls in dispatch]
    check(pairs[1] > pairs[0] > 0, "specialization not exercised")
    for name, trial in trials.items():
        ref = trials[names[0 if "-ar-" in name else 1]]
        check(trial["counts"] == ref["counts"] and trial["outputs"] == ref["outputs"]
              and trial["exact_rows"] == 8, "output or proposal drift "+name)
    check(trials[names[0]]["outputs"] == trials[names[1]]["outputs"], "AR/MTP drift")
    return dict(plan_sha256=pin, trials=trials, probes=probes, pairs=pairs, grants=grants,
                credit_differences=changes, matched_ar_mtp_rows=8, same_mtp_state=True,
                same_logits=True)


def reviewer(old):
    """Use the frozen trial parser. Only replace the terminal cross-trial review."""
    check(hashlib.sha256(old.encode()).hexdigest() == PRIOR, "unexpected base review")
    prefix, _, _ = old.partition("def finish_review(")
    prefix = prefix[:prefix.index("\nimport re\nORDER = ")] + prefix[prefix.index("\ndef verify_transition("):]
    main = old[old.index('if __name__ == "__main__":'):]
    funcs = (fixed.order, fixed.compare_calls, serial.intervals, serial.typed_sections, serial.state_delta,
             require_fixed_profile, compare_dispatch, finish_review)
    constants = f"ARMS = {fixed.ARMS!r}\nORDER = {fixed.ORDER!r}\n"
    return prefix + constants + "\n".join(inspect.getsource(f) for f in funcs) + "\n" + main
