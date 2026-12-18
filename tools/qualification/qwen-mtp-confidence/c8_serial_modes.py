# SPDX-License-Identifier: MIT
"""Counterbalance AR, stock MTP and prefill-only MTP on the same cold prompts."""
from copy import deepcopy
from inspect import getsource
from pathlib import Path

import c8_factorial
import c8_serial_result
from report import check

# All orders, including reverse pairs. Each arm occurs twice per position.
ORDERS = ("AMB", "MBA", "BAM", "BMA", "MAB", "ABM")
ARMS = {"A": "ar", "M": "mtp", "B": "both"}


def commands(original, label):
    """Retain the sealed executables. Only corpus and result paths move."""
    steps = deepcopy(original["work"][:2])

    def append(key, index, kind):
        trial = deepcopy(original["work"][4])
        name = f"q2-{ARMS[key]}-{index}-{kind}"
        trial["name"] = name
        argv = trial["argv"]
        argv[0] = original["assets"][kind]["path"]
        for flag, fname in (("--tokens-file", "tokens.json"), ("--output", name+".jsonl")):
            path = Path(argv[argv.index(flag)+1])
            check(path.parent.name == original["label"], "unexpected input location")
            argv[argv.index(flag)+1] = str(path.parents[1]/label/fname)
        if key == "A":
            argv.remove("--mtp")
        for flag in c8_factorial.FLAGS:
            trial["env"][flag] = str(int(key == "B"))
        steps.append(trial)

    for key in ARMS:
        append(key, 0, "probe")
    for number, order in enumerate(ORDERS, 1):
        for key in order:
            append(key, number, "bench")
    return steps


def reviewer(source):
    """Reuse the pinned cold scheduler auditor, accounting for AR's 128 sections."""
    code = source[:source.index("def review_serial(")]
    for old, new in (("def trace(lines):", "def trace(lines, sections):"),
                     ("read_frontier(parts, 135)", "read_frontier(parts, sections)")):
        check(code.count(old) == 1, "unexpected scheduler auditor version")
        code = code.replace(old, new)
    return code + getsource(c8_serial_result.check_decode) + r'''

def review_modes(root, pin):
    require(sha256((root/"plan.json").read_bytes()).hexdigest() == pin, "plan hash")
    plan = read(root/"plan.json")
    require(sha256((root/"tokens.json").read_bytes()).hexdigest() == plan["tokens_sha256"], "corpus")
    corpus = read(root/"tokens.json")
    trials, probes = {}, {}
    for step in plan["work"]:
        name = step["name"]
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
        env.update(step["env"])
        require(read(root/(name+"-command.json")) == dict(argv=step["argv"], env=env)
                and read(root/(name+"-exit.json"))["actual_exit_code"] == 0, "changed command")
        kind = name.split("-")[-1]
        binary = plan["retained_assets"][kind]
        require(step["argv"][0] == binary["path"], "unmatched executable")
        if name.startswith("preflight-"):
            require(read(root/(name+".stdout")) == binary["identity"], "build identity")
            continue
        model, arm, _, _ = name.split("-")
        mode = "ar" if arm == "ar" else "mtp"
        expected = plan["expected"]["q2-"+mode]
        row = extract(root, name, model, mode, binary["identity"]["build_id"], expected, corpus)
        lines = (root/(name+".stderr")).read_text().splitlines()
        if kind == "probe":
            events = trace(lines, 128 if mode == "ar" else 135)
            check_decode(lines, row["counts"])
            require(sum(events["widths"]) == sum(x[0] for x in row["counts"])
                    and len(events["widths"]) == row["singles"] + row["batches"], "decode accounting")
            probes[arm] = events
        else:
            require(not any(l.startswith("G01_") for l in lines), "instrumented timing")
        trials[name] = row
    require(len(probes) == 3 and len(trials) == 21, "incomplete comparison")
    logits = [[s["logits"] for s in t["frontiers"]] for t in probes.values()]
    return dict(plan_sha256=pin, trials=trials, probes=probes,
                same_logits=logits[0] == logits[1] == logits[2],
                same_mtp_state=probes["mtp"]["frontiers"] == probes["both"]["frontiers"],
                same_outputs=all(r["exact_rows"] == 8 for r in trials.values()),
                same_counts=all(r["drafts_match"] for r in trials.values()))


if __name__ == "__main__":
    print(json.dumps(review_modes(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
'''
