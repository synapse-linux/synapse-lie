# SPDX-License-Identifier: MIT
"""Measure adjacent JSON objects with equal top-level field types in archived reasoning."""
import json
import re

from audit_mini_close_replays import CATALOG, DECODER, REPORTS, archived_tools, read, require, sha
from audit_mini_reasoning_drafts import measure


OPEN = re.compile(r'(?m)^[ \t]*(\{)(?=[ \t\r\n]*")')


def reject_constant(token):
    raise ValueError(f"Invalid JSON number {token}")


DECODER_JSON = json.JSONDecoder(parse_constant=reject_constant)


def first_pair(text, _parser=None):
    """Return the two end positions of the first matching pair, with no parser or field-name dependency."""
    previous = None
    for opening in OPEN.finditer(text):
        start = opening.start(1)
        if previous and start < previous[0]:
            continue
        try:
            obj, end = DECODER_JSON.raw_decode(text, start)
        except (ValueError, RecursionError):
            continue
        signature = {key: "number" if type(value) in (int, float) else type(value) for key, value in obj.items()}
        if previous and not text[previous[0]:start].strip(" \t\r\n") and previous[1] == signature:
            return previous[0], end
        previous = end, signature
    return None, None


def check():
    for text, matches in [
        ('{"a":1}\n{"a":1.5}', True),
        ('{"a":NaN}\n{"a":1.5}', False),
        ('{"text":"}","detail":[1]}\n{"detail":[],"text":"{"}', True),
        ('{"draft":false}\n{"draft":0}', False),
        ('{"a":1}\n{"b":1}', False),
        ('{"a":1}\nmore\n{"a":2}', False),
        ('{"a":{"x":1}}\n{"a":', False),
        ('{"a":"ok"}\n\n{"a":"ok"}', True),
    ]:
        first, second = first_pair(text)
        require(matches == (first is not None and second is not None), "JSON pair fixture")


def run():
    check()
    ref = read(REPORTS / "mini-reasoning-answer-cohort-2026-11-21.json")
    require(sha(CATALOG) == ref["tokenizer_catalog_sha256"] and
            sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f", "physical decoder")
    archive = read(REPORTS / "mini-answer-reserve-exposure-2026-11-21.json")
    latest = read(REPORTS / "mini-regex-loop1024-r1341-2026-11-21.json")
    scopes = [*archive["scopes"], dict(scope=latest["scope"], strong_sha256=latest["closure"]["strong_sha256"],
                                       requests=latest["physical_and_trajectory_matches"])]
    parser = archived_tools()[2]
    rows = []
    for scope in scopes:
        row = measure(scope, parser, first_pair)
        for counts in row["outcomes"].values():
            require(counts.pop("one_or_more") == counts["adjacent_pair"], "only complete pairs counted")
        rows.append(row)
    return dict(scopes=rows, new_model_requests=0, new_scored_tasks=0)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
