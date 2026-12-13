# SPDX-License-Identifier: MIT
"""Score held-out answers and audit the clean HTTP build using its own request records."""
import hashlib
import json
from pathlib import Path
import re
import sys

from gdn_pair.quality_cases import cases
from seed_peers.serving import stream


def oracle():
    from itertools import accumulate
    numbers = [17, -4, 6, 12, 0, 17, -9, 3, 5, -4, 10, 8]
    words = "red blue red gold white blue plum jade gold gray tan jade navy pink tan".split()
    ids = [5, 1, 4, 2, 5, 3, 2, 1, 4, 3]
    increments = [2, 4, -1, 7, -5, 3, 1, -2, 3, 4]
    paths = "a.py lib.h log.csv foo.c TEST.md file.txt p.sh".split()
    times = dict(Ana=42, Bev=39, Cal=49, Dan=37, Eve=41, Fin=39, Gus=40, Hal=44)
    answers = {}
    for turn, suffix in enumerate(("-direct", "-corrected")):
        colors = ["", "red", "blue", "plum", "gray", "teal"]
        if turn:
            numbers[0] = -2
            colors[2], colors[5] = "pink", "gold"
            paths[2], paths[5] = "net.ini", "run.rs"
            times.update(Dan=46, Hal=39)
        answers["sort"+suffix] = sorted(numbers, reverse=bool(turn))
        answers["filter"+suffix] = ("AB CD EF KL MN ST UV WX YZ" if turn
                                    else "AB EF GH KL MN QR ST WX YZ").split()
        answers["deduplicate"+suffix] = (list(dict.fromkeys(words[::-1]))[::-1] if turn
                                         else list(dict.fromkeys(words)))
        answers["join"+suffix] = [colors[i] for i in ids]
        answers["prefix"+suffix] = list(accumulate(increments, initial=turn*10))[1:]
        answers["trace"+suffix] = [i**2 + (1 if turn else -1) for i in range(1, 12)]
        answers["paths"+suffix] = list(paths)
        answers["order"+suffix] = sorted(times, key=lambda x: (times[x], x))
    return answers


def score(text, expected):
    try:
        actual = json.loads(text)
    except (ValueError, RecursionError):
        return "format"
    if not isinstance(actual, list):
        return "format"
    if len(actual) != len(expected) or any(type(a) is not type(b) or a != b
                                           for a, b in zip(actual, expected)):
        return "value"
    return "pass"


def digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def dispatch(lines, enabled):
    """The pair marker must precede its own completed 16-position verify."""
    pairs = wide = 0
    active = False
    for line in lines:
        if "LIE_QWEN_GDN_PAIR " in line:
            assert enabled and not active and line == "LIE_QWEN_GDN_PAIR sessions=8 positions=16"
            active = True
        elif "_BATCH_WITNESS " in line:
            match = re.fullmatch(r"LIE_QWEN_(AR|MTP)_BATCH_WITNESS sessions=(\d+) target_rows=(\d+)", line)
            assert match
            wide += int(match[2]) == 8
            if active:
                assert match.groups() == ("MTP", "8", "16")
                pairs += 1
                active = False
    assert not active and bool(pairs) == enabled
    return wide, pairs


def check_policy(argv, reported, expected, states):
    """Keep legacy default (no flag or telemetry) separate from explicit modes."""
    assert reported == expected
    if expected == "dec5-default":
        assert "--scheduler" not in argv
        assert all("policy" not in state for state in states)
    else:
        assert expected in ("fair", "cold-exclusive")
        assert argv.count("--scheduler") == 1 and argv[argv.index("--scheduler")+1] == expected
        assert all(state.get("policy") == expected for state in states)


def evaluate(root, phase, *, policy="cold-exclusive", active=8):
    assert __debug__
    assert active in (1, 8)
    def load(suffix):
        return json.loads((root / (phase+suffix)).read_bytes())
    sample = load(".result.json")
    mode = "ar" if phase.endswith("-ar") else "mtp"
    assert sample["mode"] == mode and sample["witness"]
    assert load(".server-exit.json") == {"returncode": 0}
    assert len(sample["groups"]) == 2
    argv = load(".argv.json")
    check_policy(argv, sample["policy"], policy, [g["state"] for g in sample["groups"]])
    for option, value in (("--max-active", str(active)), ("--kv-cache-ram-mb", "0"),
                          ("--kv-live-session-cache", "off"), ("--thinking", "off"),
                          ("--prefill-chunk", "512"), ("--context", "4096"),
                          ("--max-output-tokens", "128")):
        assert argv.count(option) == 1 and argv[argv.index(option)+1] == value
    assert ("--mtp" in argv) == (mode == "mtp")
    lines = (root / (phase+".server.log")).read_text().splitlines()
    wide, pairs = dispatch(lines, phase == "quality-q2-pair")
    directory = root / (phase+"-witness")
    jobs = set()
    prompts, outputs, answers, grades = {}, {}, {}, {}
    expected = oracle()
    for turn, group in enumerate(sample["groups"]):
        state = group["state"]
        assert state["max_active"] == active
        assert state["completed"] == (turn+1)*8
        assert all(state[field] == 0 for field in ("active", "queued", "failed", "cancelled",
                                                   "output_blocked", "output_validation_errors"))
        assert len(group["replies"]) == 8
        for reply, (key, messages) in zip(group["replies"], cases(turn), strict=True):
            rid = reply["id"]
            assert re.fullmatch(r"chatcmpl-[0-9-]+", rid) and reply["case"] == key
            req, meta, prompt, output = (json.loads((directory / (rid+suffix)).read_bytes()) for suffix in
                                         (".request.json", ".0.witness.json", ".0.prompt.json", ".0.output.json"))
            assert req["messages"] == messages and req["temperature"] == 0 and req["stream"]
            assert req["chat_template_kwargs"] == {"preserve_thinking": True}
            assert req["max_tokens"] == 128 and req["model"] == "g01-original-qwen"
            assert meta["request_id"] == rid and meta["retired"] and meta["physical_ids_complete"]
            assert meta["job_id"] not in jobs and meta["cached_tokens"] == meta["live_cached_tokens"] == 0
            jobs.add(meta["job_id"])
            assert 0 < len(prompt) == meta["prompt_tokens"] == meta["prefill_tokens"] == reply["usage"]["prompt_tokens"]
            assert 0 < len(output) == meta["output_tokens"] == reply["usage"]["completion_tokens"] <= 128
            assert meta["reasoning_tokens"] == 0 and all(type(i) is int and i >= 0 for i in prompt+output)
            assert reply["timings"]["decode_mode"] == mode
            prompts[key] = prompt
            outputs[key] = [output, meta["terminal_token"], meta["finish"]]
            answers[key] = stream(reply)
            grades[key] = score(answers[key], expected[key])
            if meta["finish"] == 2:
                grades[key] = "truncated"
    executor = sample["groups"][-1]["state"]["executor"]
    assert executor["decode_started"] == executor["decode_returned"] > 0
    assert executor["prefill_started"] == executor["prefill_returned"] == 16
    drafted, accepted = executor["mtp_drafted_tokens"], executor["mtp_accepted_tokens"]
    assert (drafted == accepted == 0 if mode == "ar" else drafted > 0 and 0 <= accepted <= drafted)
    assert grades.keys() == expected.keys() and len(jobs) == 16
    return dict(passed=sum(v == "pass" for v in grades.values()), grades=grades,
                drafted=drafted, accepted=accepted, wide=wide, pairs=pairs,
                input_digest=digest(prompts), output_digest=digest(outputs), text_digest=digest(answers),
                per_case={key: digest(outputs[key]) for key in outputs},
                output_tokens=sum(len(ids[0]) for ids in outputs.values()))


def compare_answers(reference, candidate):
    """Keep regressions and recoveries separate, even at the same task score."""
    assert reference["input_digest"] == candidate["input_digest"]
    keys = reference["grades"].keys()
    assert keys == candidate["grades"].keys() == reference["per_case"].keys() == candidate["per_case"].keys()
    def losses(a, b):
        return sorted(k for k in keys if a["grades"][k] == "pass" and b["grades"][k] != "pass")
    return dict(changed_ids=sorted(k for k in keys if reference["per_case"][k] != candidate["per_case"][k]),
                text_equal=reference["text_digest"] == candidate["text_digest"],
                lost=losses(reference, candidate), recovered=losses(candidate, reference),
                shared_errors=sorted(k for k in keys if reference["grades"][k] != "pass"
                                     and candidate["grades"][k] != "pass"))


def compare(rows):
    by_model = {}
    for model in ("q2", "q4"):
        ar, ordinary, candidate = [rows["quality-"+model+"-"+option] for option in ("ar", "mtp", "pair")]
        assert ar["input_digest"] == ordinary["input_digest"] == candidate["input_digest"]
        assert ordinary["wide"] and candidate["wide"]
        def difference(first, second):
            return sorted(k for k in first["per_case"] if first["per_case"][k] != second["per_case"][k])
        by_model[model] = dict(ar_to_mtp=difference(ar, ordinary),
                               mtp_to_pair=difference(ordinary, candidate),
                               text_equal=ordinary["text_digest"] == candidate["text_digest"],
                               new_failures=sorted(k for k, v in ordinary["grades"].items()
                                                   if v == "pass" and candidate["grades"][k] != "pass"))
    return by_model
