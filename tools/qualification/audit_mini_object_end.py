# SPDX-License-Identifier: MIT
"""Check the first full visible JSON object against actual Mini actions and physical token boundaries."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_mini_close_replays import CATALOG, DECODER, decode
from audit_mini_early_reasoning_budget import REPORTS, archived_tools, read, require, sha
from audit_mini_history_shapes import joined_scope, reject_constant
from mini_physical_boundary import physical_turn_evidence


def object_end(text):
    start = text.find("{")
    if start < 0:
        return None
    try:
        _, end = json.JSONDecoder(parse_constant=reject_constant).raw_decode(text, start)
    except (ValueError, RecursionError):
        return None
    return end


def action(response):
    return (response.error, response.analysis, response.plan, response.is_task_complete,
            [(cmd.keystrokes, cmd.duration) for cmd in response.commands])


def token_at_end(ids, model_bytes, answer, end):
    # Decode actual prefixes. Re-tokenizing the text can assign different IDs.
    lo, hi = 0, len(ids)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        visible, _, _ = decode(ids[:mid], model_bytes)
        if len(visible) < end:
            lo = mid
        else:
            hi = mid
    before, _, _ = decode(ids[:lo], model_bytes)
    at_end, _, _ = decode(ids[:hi], model_bytes)
    require(len(before) < end <= len(at_end) and answer.startswith(at_end),
            "physical object boundary")
    return hi, at_end


def audit(scope, pin, parser, pool):
    model_bytes, checked, work, extra = joined_scope(scope, pin)

    def measure(row):
        task, turn, step, job, witness, path = row
        ids = checked(path.with_name(path.name.replace(".witness.json", ".output.json")))
        require(witness["retired"] and witness["physical_ids_complete"] and len(ids) == witness["output_tokens"],
                "incomplete physical output")
        visible, thought, _ = decode(ids, model_bytes)
        native = physical_turn_evidence(step, visible, thought, parser)
        text = visible.decode("utf-8")
        end = object_end(text)
        category = native["parser_error_category"] or "accepted"
        if end is None:
            return category, "no_complete_first_object", None
        if not text[end:].strip():
            return category, "only_whitespace_or_end", None
        original = parser.parse_response(text)
        trimmed = parser.parse_response(text[:end])
        end_byte = len(text[:end].encode("utf-8"))
        retained, at_end = token_at_end(ids, model_bytes, visible, end_byte)
        boundary = parser.parse_response(at_end.decode("utf-8"))
        facts = dict(task=task, turn=turn, job=job, category=category, tokens_after_first_complete=len(ids)-retained,
                     prefix_text_present=bool(text[:text.find("{")].strip()),
                     trimmed_preserves_action=action(original) == action(trimmed),
                     whole_token_preserves_action=action(original) == action(boundary),
                     trailing_content_in_closing_token=bool(at_end[end_byte:].strip()),
                     trailing_warning_before="Extra text detected after JSON object" in original.warning,
                     trailing_warning_after="Extra text detected after JSON object" in boundary.warning,
                     any_warning_after=bool(boundary.warning))
        return category, "content_after_object", facts

    by_result, cases = {}, []
    for category, result, entry in pool.map(measure, work):
        by_result.setdefault(category, Counter())[result] += 1
        if entry:
            cases.append(entry)
    return dict(scope=scope, strong_sha256=pin, native_replies=len(work), unjoined_physical_requests=extra,
                by_parser_result=by_result, trailing_cases=cases)


def main():
    require(sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d"
            and sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f",
            "original Qwen tokenizer and decoder")
    require(object_end('a {"x":"}","a":[{}]} ]') == len('a {"x":"}","a":[{}]}')
            and object_end('{"partial": {') is None and object_end('no object') is None
            and object_end('{"x":NaN}') is None, "JSON boundaries")
    trials = read(REPORTS / "mini-object-grammar-stock-suites-2026-11-21.json")["suites"]
    recent = read(REPORTS / "mini-headless-object-r1353-2026-11-21.json")
    scopes = [(x["scope"], x["strong_sha256"]) for x in trials]
    scopes.append((recent["scope"], recent["native"]["strong_sha256"]))
    _, _, parser = archived_tools()
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = [audit(scope, pin, parser, pool) for scope, pin in scopes]
    return dict(scopes=rows, parser_projection="Exact commands, durations, task completion, analysis, plan and error.",
                stopping_point="First physical token whose visible decoded bytes include the complete first object.",
                new_requests=0, commands_executed=0, scored_tasks=0)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
