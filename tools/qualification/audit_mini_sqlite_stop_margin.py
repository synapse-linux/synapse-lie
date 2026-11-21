# SPDX-License-Identifier: MIT
"""Measure when the end-of-turn token enters the recorded SQLite sampler."""
import ctypes
import json
import math
import runpy
import struct

from audit_mini_sqlite_frontiers import ROOT, EV, SOURCES, read, require, sha

END = 248046
VOCAB = 248320
WORD_MASK = 0xffffffff
SIGN = 1 << 31


def float_key(value):
    """Map finite binary32 scores to integers in increasing numeric order."""
    word, = struct.unpack("<I", struct.pack("<f", value))
    return word ^ (WORD_MASK if word & SIGN else SIGN)


def score(key):
    word = key ^ (SIGN if key & SIGN else WORD_MASK)
    return struct.unpack("<f", struct.pack("<I", word))[0]


def measure(data, history, sampler, breakers, baseline):
    raw = sampler["f32"](data)
    require(len(raw) == VOCAB, "dense physical vocabulary")
    adjusted, args = sampler["adjust"](raw, None, sampler["u32"](history),
        sampler["opts"](allowed=11, mult=5.359375), breakers, VOCAB)
    ranked, count = sampler["distributions"](adjusted, args, VOCAB)
    probabilities = {item.token: item.value for item in ranked[:count]}
    require(count == baseline["eligible"] and
            probabilities.get(END, 0) == baseline["end_turn_probability"], "baseline distribution")
    original = adjusted[END]
    require(original == raw[END] and all(math.isfinite(x) for x in adjusted), "finite row, unpenalized end token")
    observed_rank = 1 + sum(x > original for x in adjusted)

    def end_probability(value):
        adjusted[END] = value
        entries = (sampler["Probability"] * 20)()
        used = sampler["Z"]()
        require(sampler["ref_rank"](adjusted, VOCAB, None, entries, 20, ctypes.byref(used)) == 0,
                "rank adjusted scores")
        return next((e.value for e in entries[:used.value] if e.token == END), 0)

    # Raising just this score can only improve its rank and lower the cumulative
    # mass ahead of it within the top 20. Search in binary32 ULPs to include ties.
    lower, upper = float_key(min(adjusted) - 32), float_key(max(adjusted) + 32)
    require(end_probability(score(lower)) == 0 and end_probability(score(upper)) > 0, "bracket")
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if end_probability(score(middle)) > 0:
            upper = middle
        else:
            lower = middle

    # Replay both neighboring inputs through the independent and LIE C17 paths,
    # including the original history and penalties. Leave every rival untouched.
    for key, inside in ((lower, False), (upper, True)):
        adjusted[END] = raw[END] = score(key)
        ranked, count = sampler["distributions"](adjusted, args, VOCAB)
        included = any(item.token == END and item.value > 0 for item in ranked[:count])
        require(included == inside, "adjacent scores disagree across sampler implementations")
    require((original >= score(upper)) == (probabilities.get(END, 0) > 0), "membership from margin")
    return dict(end_turn_probability=probabilities.get(END, 0), best_rank_including_ties=observed_rank,
                end_score=original, lowest_eligible_end_score=score(upper),
                margin_above_cutoff=original - score(upper))


def main():
    baseline_file = ROOT/"docs/development/validation/mini-sqlite-recurrent-frontiers-2026-11-21.json"
    require(sha(baseline_file) == "ed0fa8be2d0b363d6e394cc38afcdbd5d3c27cd1e9a6674bde93f656c2dc1299", "frontier receipts")
    archived = {r["generated_tokens"]: r["engines"] for r in read(baseline_file)["checkpoints"]}
    original, = (EV/SOURCES[-1][0]).glob("collected-*/terminal.case.json")
    require(sha(original) == "ace2d2c5e9df52cafc6ba0b9739ee4a12f0b5b187c0975a47df300115d3aac5a", "history")
    case = read(original)
    require(len(case["prompt_ids"]) == 5176 and len(case["prefix_ids"]) == 192 and
            case["prefix_ids"][-1] == 13, "original period at position 192")
    binding = EV/"mini-headless-paired-stop-20261119-r1245/interpret.py"
    require(sha(binding) == "d0be535bb5a6e55816c976b93fd358469eda1afd5b3246ae1f3968e4db32857e", "sampler binding")
    sampler, breakers = runpy.run_path(str(binding))["sampler"]()
    rows = []
    for folder, _, _, positions in SOURCES:
        capture, = (EV/folder).glob("collected-*/capture")
        for name, n in positions:
            history = (case["prompt_ids"] + case["prefix_ids"][:n])[-64:]
            pair = {}
            for engine, filename in (("lie", "forced-frontier.f32"), ("reference", "target-logits.f32")):
                path = capture/(engine + "-" + name)/filename
                record = archived[n][engine]
                require(sha(path) == record["logits_sha256"], "bound model output")
                pair[engine] = measure(path.read_bytes(), history, sampler, breakers, record)
            rows.append(dict(generated_tokens=n, engines=pair))
    return dict(task="sqlite-with-gcov", turn=8, source_frontiers_sha256=sha(baseline_file),
                score_unit="natural logit; change only end of turn with all competing scores held fixed",
                threshold_check="adjacent finite binary32 scores, both implementations",
                new_model_calls=0, rows=rows)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
