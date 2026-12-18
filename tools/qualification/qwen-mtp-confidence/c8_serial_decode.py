# SPDX-License-Identifier: MIT
"""Hold the serial Q2 prompt path fixed, vary only the two target verifier options."""
from copy import deepcopy
from inspect import getsource
from pathlib import Path

from report import check

# A four-treatment Williams design. Each ordered neighbour pair appears once.
ORDERS = ("AGBH", "GHAB", "HBGA", "BAHG")
ARMS = {"A": "base", "G": "gdn", "H": "hc", "B": "both"}
PAIR = "LIE_DIAG_QWEN_GDN_PAIR"
PACKED = "LIE_DIAG_QWEN_BATCH_HC_UP"
WITNESS = "LIE_DIAG_QWEN_BATCH_WITNESS"


def commands(source, label):
    steps = deepcopy(source["work"][:2])

    def append(arm, iteration, kind):
        trial = deepcopy(source["work"][4])
        check(trial["name"] == "q2-both-0-probe", "wrong cold source")
        name = trial["name"] = f"q2-{arm}-{iteration}-{kind}"
        argv = trial["argv"]
        argv[0] = source["retained_assets"][kind]["path"]
        if arm == "ar":
            argv.remove("--mtp")
        for flag, fname in (("--tokens-file", "tokens.json"), ("--output", name+".jsonl")):
            path = Path(argv[argv.index(flag)+1])
            check(path.parent.name == source["label"], "prior directory")
            argv[argv.index(flag)+1] = str(path.parents[1]/label/fname)
        env = trial["env"]
        check(env["LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16"] == env["LIE_DIAG_QWEN_Q2_MTP_C8_HC"] == "1"
              and env[WITNESS] == "0", "prompt path")
        env[PAIR] = str(int(arm in ("gdn", "both")))
        env[PACKED] = str(int(arm in ("hc", "both")))
        env[WITNESS] = str(int(kind == "probe"))
        steps.append(trial)

    for arm in ("ar", *ARMS.values()):
        append(arm, 0, "probe")
    append("ar", 1, "bench")
    for number, order in enumerate(ORDERS, 1):
        for key in order:
            append(ARMS[key], number, "bench")
    append("ar", 2, "bench")
    return steps


def finish_review(root, pin, trials, probes):
    require(set(probes) == {"ar", "base", "gdn", "hc", "both"} and len(trials) == 23, "scope")
    counts = {}
    anchor = probes["base"]["frontiers"]
    for arm, events in probes.items():
        name = f"q2-{arm}-0-probe"
        lines = (root/(name+".stderr")).read_text().splitlines()
        counts[arm] = lines.count("LIE_QWEN_GDN_PAIR sessions=8 positions=16")
        require(events["gaps"] == [1]*7 and events["routes"] == [[36, 0, 46, 46]]*32,
                "changed cold path")
        require((counts[arm] > 0) == (arm in ("gdn", "both")), "wrong pair dispatch")
    return dict(plan_sha256=pin, trials=trials, probes=probes, pairs=counts,
                same_logits=all([s["logits"] for s in t["frontiers"]] ==
                                [s["logits"] for s in anchor] for t in probes.values()),
                same_mtp_state=all(t["frontiers"] == anchor for k, t in probes.items() if k != "ar"),
                same_outputs=all(r["exact_rows"] == 8 for r in trials.values()),
                same_counts=all(r["drafts_match"] for r in trials.values()))


def reviewer(prior):
    """Keep the original event, identity, KFD-independent command and credit checks."""
    before = prior[:prior.index("    require(len(probes) == 3 and len(trials) == 21")]
    return before + "    return finish_review(root, pin, trials, probes)\n\n" + getsource(finish_review) + \
        "\n\n" + prior[prior.index('if __name__ == "__main__":'):]
