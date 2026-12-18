# SPDX-License-Identifier: MIT
"""Same-image control for the automatic Halo C8 prompt and verifier routes."""
from copy import deepcopy
from inspect import getsource
from pathlib import Path

from c8_serial_decode import PAIR, PACKED, WITNESS
from report import check

PROMPT = ("LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16", "LIE_DIAG_QWEN_Q2_MTP_C8_HC")
KEYS = dict(A="ar", B="arexplicit", C="mtp", D="mtpexplicit")
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")


def commands(previous, assets):
    work = []
    for kind in ("bench", "probe"):
        prefix = deepcopy(next(s for s in previous["work"] if s["name"] == "preflight-"+kind))
        prefix["argv"][0] = assets[kind]["path"]
        work.append(prefix)

    def append(key, index, kind):
        target = KEYS[key]
        old = "ar" if target.startswith("ar") else "both"
        ref = f"q2-{old}-{'0' if kind == 'probe' else '1'}-{kind}"
        step = deepcopy(next(s for s in previous["work"] if s["name"] == ref))
        name = step["name"] = f"q2-{target}-{index}-{kind}"
        argv, env = step["argv"], step["env"]
        check(("--mtp" in argv) == (old == "both") and env[WITNESS] == str(int(kind == "probe")),
              "changed source mode")
        check(env[PAIR] == env[PACKED] == str(int(old == "both"))
              and all(env[item] == "1" for item in PROMPT), "changed source options")
        if not target.endswith("explicit"):
            for option in (*PROMPT, PAIR, PACKED):
                del env[option]
        argv[0] = assets[kind]["path"]
        for flag, fname in (("--tokens-file", "tokens.json"), ("--output", name + ".jsonl")):
            i = argv.index(flag) + 1
            check(Path(argv[i]).parent.name == previous["label"], "unexpected previous stage")
            argv[i] = str(Path(argv[0]).with_name(fname))
        work.append(step)

    for key in KEYS:
        append(key, 0, "probe")
    for number, order in enumerate(ORDERS, 1):
        for key in order:
            append(key, number, "bench")
    return work


def finish_review(root, pin, trials, probes):
    require(set(probes) == {"ar", "arexplicit", "mtp", "mtpexplicit"}
            and len(trials) == 20, "scope")
    counts = {}
    for arm, events in probes.items():
        name = f"q2-{arm}-0-probe"
        lines = (root/(name+".stderr")).read_text().splitlines()
        counts[arm] = lines.count("LIE_QWEN_GDN_PAIR sessions=8 positions=16")
        require(events["gaps"] == [1]*7 and events["routes"] == [[36, 0, 46, 46]]*32,
                "changed cold path")
        require(counts[arm] == (76 if arm.startswith("mtp") else 0), "changed paired dispatch")
    same_state = all(probes[arm]["frontiers"] == probes[arm+"explicit"]["frontiers"]
                     for arm in ("ar", "mtp"))
    same_logits = all([s["logits"] for s in t["frontiers"]] ==
                      [s["logits"] for s in probes["ar"]["frontiers"]] for t in probes.values())
    require(same_state and same_logits, "different prompt state or logits")
    require(all(r["exact_rows"] == 8 and r["drafts_match"] for r in trials.values()),
            "output or draft drift")
    return dict(plan_sha256=pin, trials=trials, probes=probes, pairs=counts,
                same_logits=same_logits, same_state=same_state)


def reviewer(previous):
    before = previous[:previous.index("def finish_review(")]
    for old, new in (('plan["retained_assets"]', 'plan["assets"]'),
                     ('if arm == "ar" else "mtp"', 'if arm.startswith("ar") else "mtp"')):
        check(before.count(old) == 1, "wrong reviewer")
        before = before.replace(old, new)
    return before + getsource(finish_review) + "\n\n" + previous[previous.index('if __name__ == "__main__":'):]
