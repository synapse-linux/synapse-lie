# SPDX-License-Identifier: MIT
"""Measure consecutive structured drafts in saved reasoning. Never execute their commands."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import re

from audit_mini_close_replays import CATALOG, DECODER, EVIDENCE, REPORTS, archived_tools, decode, read, require, sha
from audit_mini_cython_error_recovery import draft_boundary


START = re.compile(r'(?m)^[ \t]*(\{)(?=\s*"(?:analysis|plan|commands|task_complete)"\s*:)')
DEC = json.JSONDecoder()


def first_drafts(text, parser):
    """End indices of the first standalone draft and the first whitespace-adjacent pair."""
    first = previous = None
    for match in START.finditer(text):
        start = match.start(1)
        if previous is not None and start < previous:
            continue
        try:
            obj, end = DEC.raw_decode(text, start)
        except (ValueError, RecursionError):
            continue
        if not (isinstance(obj, dict) and isinstance(obj.get("analysis"), str)
                and isinstance(obj.get("plan"), str) and isinstance(obj.get("commands"), list)):
            continue
        if parser.parse_response(text[start:end]).error:
            continue
        if first is None:
            first = end
        if previous is not None and not text[previous:start].strip():
            return first, end
        previous = end
    return first, None


def check_recognizer(parser):
    draft = json.dumps(dict(analysis='the literal } is inside a string', plan='inspect', commands=[]))
    invalid = json.dumps(dict(analysis="check", plan="read", commands={}))
    for text, expected in [(draft, (True, False)), (draft+"\n "+draft, (True, True)),
                           (draft+"\nreconsider\n"+draft, (True, False)),
                           (invalid+"\n"+draft, (True, False)), (draft[:-1], (False, False))]:
        require(tuple(v is not None for v in first_drafts(text, parser)) == expected, "draft fixture")


def measure(scope, parser, recognize=first_drafts):
    stage = EVIDENCE / scope["scope"] / scope["scope"]
    closure = stage / "strong-closure.json"
    require(sha(closure) == scope["strong_sha256"], "original closure")
    hashes = read(closure)["artifact_hashes"]

    def checked(path):
        require(sha(path) == hashes[str(path.relative_to(stage))], path.name)
        return read(path)

    plan = checked(stage / "plan.json")
    size = plan["model_assets"]["qwen"]["stat"]["bytes"]
    jobs = set()
    for entry in plan["evaluation"]["jobs"]:
        lo, hi = [checked(stage / "q2" / (entry["task"] + "-" + side + ".json"))["completions"]["last"]["job_id"]
                  for side in ("before", "after")]
        interval = range(lo + 1, hi + 1)
        require(jobs.isdisjoint(interval), "task request intervals")
        jobs.update(interval)
    files = []
    for path in sorted((stage / "q2/request-witness").glob("*.0.witness.json")):
        witness = checked(path)
        if witness["job_id"] in jobs:
            files.append((witness, path.with_name(path.name.replace("witness.json", "output.json"))))
    require(len(files) == len(jobs) == scope["requests"] and {w["job_id"] for w, _ in files} == jobs, "request coverage")

    def channels(item):
        record, path = item
        ids = checked(path)
        require(record["physical_ids_complete"] and record["retired"] and len(ids) == record["output_tokens"], "request IDs")
        answer, thought, _ = decode(ids, size)
        return record, ids, answer.decode(), thought.decode()

    outcomes = {}
    hits = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for record, ids, answer, thought in pool.map(channels, files):
            if answer.strip():
                outcome = "visible_rejected" if parser.parse_response(answer).error else "visible_accepted"
            else:
                outcome = "empty_length" if record["finish"] == 2 and len(ids) == record["output_token_limit"] else "other_empty"
            counts = outcomes.setdefault(outcome, Counter())
            counts["requests"] += 1
            first, second = recognize(thought, parser)
            counts["one_or_more"] += first is not None
            counts["adjacent_pair"] += second is not None
            if first is not None:
                offsets = []
                for end in (first, second):
                    if end is None:
                        continue
                    prefix = thought[:end].encode()
                    at = draft_boundary(ids, size, prefix)
                    require(decode(ids[:at], size)[1].startswith(prefix)
                            and not decode(ids[:at-1], size)[1].startswith(prefix), "physical draft boundary")
                    offsets.append(at)
                hits.append(dict(job=record["job_id"], draft_end_offsets=offsets,
                                 output_tokens=len(ids), reasoning_tokens=record["reasoning_tokens"],
                                 tokens_after_first=len(ids)-offsets[0], finish=record["finish"],
                                 terminal_token=record["terminal_token"], outcome=outcome))
    return dict(scope=scope["scope"], strong_sha256=scope["strong_sha256"], requests=len(files), outcomes=outcomes, hits=hits)


if __name__ == "__main__":
    ref = read(REPORTS / "mini-reasoning-answer-cohort-2026-11-21.json")
    require(sha(CATALOG) == ref["tokenizer_catalog_sha256"] and
            sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f", "physical decoder")
    parser = archived_tools()[2]
    check_recognizer(parser)
    archive = read(REPORTS / "mini-answer-reserve-exposure-2026-11-21.json")
    print(json.dumps(dict(scopes=[measure(s, parser) for s in archive["scopes"]],
                          new_model_requests=0, generated_commands_executed=0), indent=2))
