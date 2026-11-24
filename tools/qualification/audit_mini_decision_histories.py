# SPDX-License-Identifier: MIT
"""Compare both archived Mini DRY configurations at every physical output boundary."""
from collections import Counter
from contextlib import ExitStack
import ctypes
import hashlib
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidence"
COHORTS = {
    "earlier": ("halo-q2-mini-length8-full-20261114-r1094",
                "b9e8edd730baa7b4777dfeecefff7beba53a254224a0ae113e1e38de6333ffc7", 8, 1),
    "selected": ("halo-q2-mini-dry-onset11-transfer-20261119-r1263",
                 "542c62ce653b9dfb6bf607594fd5241436823f0a0221f0fc0dd3cdaa381e3227", 11, 5.359375),
}
TASKS = {"configure-git-webserver": (10, 14), "mteb-retrieve": (20, 25)}
CAPACITY = 64


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verified(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, str(path))
    return data


def sampler():
    reader = EVIDENCE / "mini-regex-repeated-passages-20261119-r1256/history.py"
    verified(reader, "fdac803268a678df00fba299d03ec882e509009972777dc86a28dc88a92e63b9")
    verified(EVIDENCE / "mini-headless-paired-stop-20261119-r1245/interpret.py",
             "d0be535bb5a6e55816c976b93fd358469eda1afd5b3246ae1f3968e4db32857e")
    return runpy.run_path(str(reader))


def compare_draws(api, prompt, draws, *, policies=None):
    """Yield penalties before accepting each draw. Every possible continuation with
    a positive deduction must already occur within the current history window.
    """
    ns, breakers = api["ns"], api["breakers"]
    if policies is None:
        policies = [(length, multiplier, CAPACITY) for _, _, length, multiplier in COHORTS.values()]
    require(len(policies) == 2 and all(window > 0 for _, _, window in policies), "two DRY policies")
    capacity = max(window for _, _, window in policies)
    history = list(prompt[-capacity:])
    with ExitStack() as cleanup:
        states = []
        for length, multiplier, window in policies:
            options = ns["opts"](allowed=length, mult=multiplier, window=window)
            state = api["P"]()
            require(api["create"](ctypes.byref(options), 248320, breakers, len(breakers),
                                  16 * 1024 * 1024, ctypes.byref(state)) == 0, "create history")
            cleanup.callback(api["destroy"], state)
            initial = history[-window:]
            require(api["accept"](state, ns["u32"](initial), len(initial)) == 0, "accept prompt")
            states.append((options, state, window))
        for i, token in enumerate(draws):
            support = sorted(set(history) | {token})
            scores = []
            for options, state, window in states:
                api["prepare"](state)
                row = [api["adjust"](state, t, 0.0) for t in support]
                scores.append(row)
                # Replay all nonzero rows, both boundary rows, and a sample of zero rows
                # against the independently compiled upstream algorithm.
                if any(row) or i % 1024 == 0 or i == len(draws) - 1:
                    zero = (api["F"] * len(support))()
                    reference = (api["F"] * len(support))()
                    current = history[-window:]
                    require(ns["ref_dry"](zero, len(support), ns["u32"](support), ns["u32"](current),
                                          len(current), ctypes.byref(options), breakers, len(breakers),
                                          reference) == 0 and list(reference) == row, "upstream replay")
            j = support.index(token)
            yield scores[0] != scores[1], any(scores[0]), any(scores[1]), scores[0][j], scores[1][j]
            unit = api["U"](token)
            for _, state, _ in states:
                require(api["accept"](state, ctypes.byref(unit), 1) == 0, "accept draw")
            history = (history + [token])[-capacity:]


def audit_task(api, stage, inventory, task, expected_turns, spans):
    def checked(path):
        return json.loads(verified(path, inventory[str(path.relative_to(stage))]))

    q = stage / "q2"
    def last_job(side):
        return checked(q / f"{task}-{side}.json")["completions"]["last"]["job_id"]

    first, last = last_job("before"), last_job("after")
    require(last - first == expected_turns, "job range")
    totals = Counter()
    sections = {}
    affected_turns = []
    decisions = []
    unclosed_reasoning = []
    for turn, job in enumerate(range(first + 1, last + 1), 1):
        wf, = (q / "request-witness").glob(f"*-{job}.0.witness.json")
        witness = checked(wf)
        prompt, output = [checked(wf.with_name(wf.name.replace("witness.json", kind + ".json")))
                          for kind in ("prompt", "output")]
        thought = witness["reasoning_tokens"]
        require(witness["job_id"] == job and witness["finish"] == 1 and witness["retired"] and
                witness["physical_ids_complete"] and witness["forced_reasoning_tokens"] == 0 and
                witness["terminal_token"] == 248046 and 248046 not in output and
                len(prompt) == witness["prompt_tokens"] and len(output) == witness["output_tokens"],
                "physical boundary")
        has_close = 248069 in output
        if has_close:
            require(output.count(248069) == 1 and output.index(248069) + 1 == thought, "reasoning close")
        else:
            require(thought == len(output), "all emitted tokens belong to unfinished reasoning")
            unclosed_reasoning.append(turn)
        changes = []
        chosen_changes = []
        any_active = []
        for position, (different, old_active, new_active, old, new) in enumerate(
                compare_draws(api, prompt, output + [witness["terminal_token"]]), 1):
            if position > len(output):
                section = "terminal"
            elif has_close and position == thought:
                section = "reasoning_close"
            elif position <= thought:
                section = "reasoning"
            else:
                section = "answer"
            values = dict(draws=1, different_row=int(different), earlier_active=int(old_active),
                          selected_active=int(new_active), different_emitted=int(old != new))
            totals.update(values)
            sections.setdefault(section, Counter()).update(values)
            if different:
                changes.append(position)
            if old != new:
                chosen_changes.append(position)
            if old_active or new_active:
                any_active.append(position)
        if changes:
            affected_turns.append(dict(turn=turn, row_changes=len(changes), first_row_change=changes[0],
                                       emitted_changes=len(chosen_changes)))
        for span in (s for s in spans if s["turn"] == turn):
            require(span["witness_sha256"] == inventory[str(wf.relative_to(stage))], "byte-span witness")
            start, end = (span["draws"][i]["output_position"] for i in (0, -1))
            require(not any(start <= p <= end for p in changes), "changed row inside prior neutral span")
            decisions.append(dict(span=span["span"], turn=turn, first=start, last=end,
                                  draws_in_turn=len(output) + 1, active_rows_in_turn=len(any_active),
                                  active_rows_through_span=sum(p <= end for p in any_active),
                                  changed_rows_before_span=sum(p < start for p in changes),
                                  changed_emitted_before_span=sum(p < start for p in chosen_changes),
                                  changed_rows_after_span=sum(p > end for p in changes)))
    require(len(decisions) == len(spans), "all decision spans")
    return dict(task=task, turns=expected_turns, totals=totals, channels=sections,
                affected_turns=affected_turns, unclosed_reasoning_turns=unclosed_reasoning, decisions=decisions)


def main():
    api = sampler()
    # Repeated eight-token prefix with a known continuation triggers only the earlier policy.
    breakers = {b.head for b in api["breakers"]}
    tokens = [t for t in range(1000, 1200) if t not in breakers][:12]
    require(len(tokens) == 12, "control tokens")
    case = list(compare_draws(api, tokens + tokens[:8], [tokens[8], 248046]))
    require(case[0] == (True, True, False, -1.0, 0.0), "policy-sensitive positive control")
    require(list(compare_draws(api, tokens, [248046])) == [(False, False, False, 0.0, 0.0)],
            "unique history negative control")
    spans = json.loads(verified(EVIDENCE / "mini-task-decision-inputs-20261119/decisions.json",
                               "439c9f9ba4be403a2887014b304eb3727159cf2d34b6b50c8a69b675a3326289"))
    report = {}
    for idx, (policy, (scope, strong, length, multiplier)) in enumerate(COHORTS.items()):
        stage = EVIDENCE / scope / scope
        inventory = json.loads(verified(stage / "strong-closure.json", strong))["artifact_hashes"]
        plan = json.loads(verified(stage / "plan.json", inventory["plan.json"]))
        require(plan["expected_dry_defaults"] == dict(allowed_length=length, base=1.75,
                multiplier=multiplier, penalty_last_n=CAPACITY, sequence_breakers=[":", "*", '"']), "plan policy")
        profile = "passing" if policy == "earlier" else "failing"
        rows = [audit_task(api, stage, inventory, task, counts[idx],
                           [s for s in spans if s["profile"] == profile and s["task"] == task])
                for task, counts in TASKS.items()]
        report[policy] = dict(scope=scope, strong_sha256=strong, tasks=rows)
    print(json.dumps(dict(schema="lie.mini.task-decision-histories.v1", fixed_histories=report,
                          includes_terminal_draw=True, new_inference=False,
                          records_counterfactual_probabilities=False), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
