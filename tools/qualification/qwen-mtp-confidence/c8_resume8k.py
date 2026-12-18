# SPDX-License-Identifier: MIT
"""Fixed-depth control and paired auto-depth C8 handoff diagnostic."""
from copy import deepcopy
import json

DEPTH = "LIE_QWEN_MTP_DS4_DEPTH"
SEED = "LIE_DIAG_QWEN_Q2_C8_RESUME"
ARMS = ("fixed", "auto", "seed")


def commands(control, old, new):
    """Retain the original eight prompts and change one variable at a time."""
    if control["env"].get(DEPTH) != "2" or SEED in control["env"]:
        raise ValueError("unexpected starting policy")
    steps = []
    for arm in ARMS:
        step = deepcopy(control)
        name = f"q2-mtp-{arm}-probe"
        step["argv"] = [s.replace(old, new).replace(step["name"], name) for s in step["argv"]]
        step["name"] = name
        if arm != "fixed":
            del step["env"][DEPTH]
        step["env"][SEED] = str(int(arm == "seed"))
        steps.append(step)
    return steps


def transition(lines, calls, seed):
    """Check the return from a pair before attributing any solo proposal."""
    markers = []
    ends = 0
    active = False
    for line in lines:
        if line.startswith("G01_HTTP trace "):
            kind = int(line.split()[3])
            if kind == 3:
                active = True
            if kind == 4:
                active = False
                ends += 1
        if line.startswith("G01_RESUME"):
            if not active or not line.startswith("G01_RESUME "):
                raise ValueError("unscoped transition")
            markers.append([ends+1, json.loads(line.split(" ", 1)[1])])
    if markers != ([[94, [8310, 8312, 8310, 1, 1, 0]]] if seed else []):
        raise ValueError("missing, shifted or invalid predictor transition")
    if len(calls) <= 93 or ends != len(calls):
        raise ValueError("incomplete handoff")
    last = calls[92]
    if (last["users"], last["cursor"], last["emitted"]) != ([5, 6], [8310, 8319], [2, 1]):
        raise ValueError("different last pair")
    cursor = 8312
    tail = []
    for call in calls[93:]:
        n, = call["emitted"]
        c, = call["credit"]
        if (call["users"] != [5] or call["cursor"] != [cursor]
                or c != 8320-cursor or not 1 <= n <= min(c, 2)):
            raise ValueError("invalid single-row progression")
        cursor += n
        tail.append(n)
    if cursor != 8320:
        raise ValueError("incomplete single-row output")
    return dict(markers=markers, solo_tokens=tail)


def review_handoff(root, pin, trials, probes, parse, ownership):
    reference = None
    results = {}
    for arm in ARMS:
        name = f"q2-mtp-{arm}-probe"
        row, events = trials[name], probes[name]
        lines = (root/(name+".stderr")).read_text().splitlines()
        calls = parse(lines, narrow=True)
        proof = transition(lines, calls, arm == "seed")
        if (row["exact_rows"] != 8 or events["gaps"] != [1]*7
                or events["routes"] != [[36, 0, 46, 46]]*32):
            raise ValueError("output, prompt route or timing of grants changed")
        # Credit above two cannot affect the one-draft vector route.
        vector = [dict(call, credit=[min(c, 2) for c in call["credit"]])
                  if call["width"] > 1 else call for call in calls[:93]]
        shared = (events["frontiers"], ownership(lines), vector, row["outputs"])
        if arm == "fixed":
            reference = shared
        if shared != reference:
            raise ValueError("changed prompt state, output or vector schedule")
        if arm != "seed" and (not row["drafts_match"] or proof["solo_tokens"] != [1, 1, 2, 2, 1, 1]):
            raise ValueError("changed fixed or automatic control")
        results[arm] = dict(counts=row["counts"], **proof)
    return dict(plan_sha256=pin, diagnostic_only=True, frontiers=reference[0],
                grants=reference[1], outputs=reference[3], controls=results)
