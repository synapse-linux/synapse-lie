# SPDX-License-Identifier: MIT
"""Use the four-chunk parser and the per-user two-position credit rule at 8K."""
import hashlib
from pathlib import Path

import c8_credit_result as short
import c8_fixed_2k as fixed
from report import check, read, sha

FOUR = "c48e199728e862c9fc04734f9c73f7d4e4e5720a4d99d6f7d77c87604c3ba9de"
ONE = "c752440e79e22a60c9349a33808cf61e22304c4552fddc05826ac897255e945c"


def reviewer(four, one):
    """Freeze a standalone reviewer using the exact prior trace parsers."""
    check(hashlib.sha256(four.encode()).hexdigest() == FOUR and
          hashlib.sha256(one.encode()).hexdigest() == ONE, "unexpected base reviewers")
    parser = four[:four.index("\nimport re\nORDER = ")]
    rules = one[one.index("def verify_transition("):]
    # Preserve the chunk capacity and all position-by-position comparisons.
    for original, updated, count in (
        ("2048 <= pos < 2176", "8192 <= pos < 8320", 1),
        ("2176-pos", "8320-pos", 1),
        ('identity["cohort_prompt_tokens"] == identity["prefill_capacity"] == 2048',
         'identity["cohort_prompt_tokens"] == 8192 and identity["prefill_capacity"] == 2048', 1),
        ("user: 2048", "user: 8192", 1),
        ("cursor[u] < 2176", "cursor[u] < 8320", 1),
        ("== {2176}", "== {8320}", 1),
        ("prompt_tokens=2048", "prompt_tokens=8192", 2),
        ('len(events["routes"]) == 8', 'events["routes"] == [[36, 0, 46, 46]]*32', 1),
        ('trial["exact_rows"] == 8', 'trial["drafts_match"] and trial["exact_rows"] == 8', 1),
    ):
        check(rules.count(original) == count, "unexpected structure "+original)
        rules = rules.replace(original, updated)
    return parser + "\n" + rules


def prior_review(evidence):
    paths = []
    for name, pin in ((fixed.previous.RUN, fixed.previous.PLAN), (short.RUN, short.PLAN)):
        root = evidence/name
        check(sha(root/"plan.json") == pin, "unverified plan")
        path = root/"remote"/"review.py"
        check(sha(path) == read(root/"plan.json")["review_sha256"], "changed parent review")
        paths.append(path.read_text())
    return reviewer(*paths)


def replay_pairs(evidence):
    """Validate all four previously released 8K MTP traces without reusing their rates."""
    script = prior_review(evidence)
    ns = {"__name__": "offline"}
    exec(compile(script, "review.py", "exec"), ns)
    root = evidence/fixed.previous.RUN/"remote"
    record = read(root/"strong-closure.json")
    results = []
    for index in ("1", "2"):
        pair = []
        for mode in ("mtp", "mtpnarrow"):
            filename = f"q2-{mode}-{index}-probe.stderr"
            check(record["artifact_hashes"][filename] == sha(root/filename), "changed probe")
            lines = (root/filename).read_text().splitlines()
            turns = ns["intervals"](lines, prompt_tokens=8192)
            check(len(turns) == 8 and all(len(g["chunk_ends"]) == 4 for g in turns), "missing chunks")
            pair.append(ns["verify_transition"](lines, mode == "mtpnarrow"))
        changes = ns["compare_dispatch"](*pair)
        results.append((len(pair[0]), len(changes)))
    return results


if __name__ == "__main__":
    print(replay_pairs(Path("evidence")))
