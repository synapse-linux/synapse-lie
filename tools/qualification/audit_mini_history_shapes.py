# SPDX-License-Identifier: MIT
"""Check answer-shape hypotheses against stock Mini replies without running any commands."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
import re

from audit_mini_close_replays import CATALOG, DECODER, decode
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, archived_tools, read, require, sha
from mini_physical_boundary import physical_turn_evidence


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def reject_constant(value):
    raise ValueError(value)


def shape(text):
    """Use only a complete, standalone object. Merge integer and real JSON numbers."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant, parse_float=Decimal)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict):
        return None
    kinds = {type(None): "null", str: "string", int: "number", Decimal: "number", bool: "boolean",
             list: "array", dict: "object"}
    return {key: kinds[type(item)] for key, item in value.items()}


def recurring_fields(messages):
    """Predict from the last two assistant messages in the actual incoming HTTP request."""
    recent = [m.get("content") for m in messages if m["role"] == "assistant"][-2:]
    if len(recent) != 2:
        return {}
    a, b = map(shape, recent)
    if a is None or b is None:
        return {}
    return {k: t for k, t in a.items() if b.get(k) == t}


def check_cython_action(answer, parser, turn):
    if turn == 18:
        require(parser.parse_response(answer).error, "original malformed command accepted")
        marker, = re.finditer(r'"commands"\s*:\s*(\{)', answer)
        start = marker.start(1)
        value, end = json.JSONDecoder().raw_decode(answer, start)
        require(isinstance(value, dict), "commands member")
        answer = answer[:start] + "[" + answer[start:end] + "]" + answer[end:]
    result = parser.parse_response(answer)
    require(not result.error and len(result.commands) == 1, "parsed action")
    require(result.warning == ("- Extra text detected after JSON object" if turn == 18 else ""),
            "stock parser warnings")
    command, = result.commands
    action = command.keystrokes.split()[:3]
    require(action == (["pip", "uninstall", "pyknotid"] if turn == 18 else ["pip", "install", "-e"]),
            "unexpected Cython action")
    return dict(inserted_brackets=2 if turn == 18 else 0, original_parser_accepts=True,
                warning=result.warning, action_prefix=action, requested_seconds=command.duration)


def joined_scope(scope, pin):
    """Bind native turns to hash-verified, retired physical requests in order."""
    stage = EVIDENCE / scope / scope
    proof = read(stage.parent / "collection-verification.json")
    require(proof["inventory_verified"] and proof["external_passed"] and
            sha(stage / "strong-closure.json") == pin == proof["strong_sha256"], "closure")
    hashes = read(stage / "strong-closure.json")["artifact_hashes"]

    def checked(path):
        require(sha(path) == hashes[str(path.relative_to(stage))], path.name)
        return read(path)

    plan = checked(stage / "plan.json")
    require("ba7eeaeb28e2f72ecdc5850617c77cc571692c68698306637cc2cfed41130688"
            in plan["harbor_original_sources"].values(), "stock parser")
    model_bytes = plan["model_assets"]["qwen"]["stat"]["bytes"]
    q = stage / "q2"
    witnesses = {}
    for f in (q / "request-witness").glob("*.0.witness.json"):
        w = checked(f)
        require(w["job_id"] not in witnesses, "duplicate witness")
        witnesses[w["job_id"]] = (w, f)

    work, extra = [], []
    for entry in plan["evaluation"]["jobs"]:
        task = entry["task"]
        traj, = (q / "benchmark/jobs" / entry["job_name"]).glob("*__*/agent/trajectory.json")
        steps = [s for s in checked(traj)["steps"] if s["source"] == "agent"]
        lo, hi = [checked(q / f"{task}-{side}.json")["completions"]["last"]["job_id"] for side in ("before", "after")]
        cursor = lo
        joined = set()
        for turn, step in enumerate(steps, 1):
            usage = step["metrics"]
            candidates = [j for j in range(cursor + 1, hi + 1) if
                          (witnesses[j][0]["prompt_tokens"], witnesses[j][0]["output_tokens"]) ==
                          (usage["prompt_tokens"], usage["completion_tokens"])]
            if len(candidates) > 1 and hi - lo == len(steps):
                candidates = [j for j in candidates if j == lo + turn]
            require(len(candidates) == 1, "ambiguous recorded turn")
            cursor, = candidates
            joined.add(cursor)
            work.append((task, turn, step, cursor, *witnesses[cursor]))
        extra.extend(sorted(set(range(lo + 1, hi + 1)) - joined))
    return model_bytes, checked, work, extra


def audit(scope, pin, parser, pool):
    model_bytes, checked, work, extra = joined_scope(scope, pin)

    def score(work):
        task, turn, step, job, w, path = work
        request = checked(path.with_name(path.name.replace(".0.witness.json", ".request.json")))
        require(set(request) == {"messages", "model"}, "unexpected stock request fields")
        output = checked(path.with_name(path.name.replace(".witness.json", ".output.json")))
        require(w["physical_ids_complete"] and w["retired"] and len(output) == w["output_tokens"], "physical IDs")
        prior = recurring_fields(request["messages"])
        answer, thought, _ = decode(output, model_bytes)
        evidence = physical_turn_evidence(step, answer, thought, parser)
        category = evidence["parser_error_category"] or "accepted"
        text, _ = parser._extract_json_content(answer.decode("utf-8"))
        current = shape(text)
        missing = sorted(prior.keys() - current.keys()) if current is not None else []
        changed = sorted(k for k in prior.keys() & current.keys() if prior[k] != current[k]) if current is not None else []
        row = dict(task=task, turn=turn, job=job, category=category, predicted=len(prior),
                   complete_object=current is not None, absent=len(missing), different_type=len(changed))
        if category == "accepted" and missing:
            row["absent_fields_in_accepted_object"] = missing
        if pin == "1fb2087a5926c8e4e4e3a0fc8b0847747e558a6c485245c57c96ca2ae0a673ad" and turn in (18, 19):
            require(task == "build-cython-ext" and job == turn + 4, "Cython repair witness")
            row["command_check"] = check_cython_action(answer.decode(), parser, turn)
        return row

    groups, evidence_rows = {}, []
    for row in pool.map(score, work):
        c = groups.setdefault(row["category"], Counter())
        c["turns"] += 1
        if not row["complete_object"]:
            c["without_complete_object"] += 1
        elif not row["predicted"]:
            c["no_reusable_fields"] += 1
        else:
            c["compared"] += 1
            c["would_block_presence_or_type"] += bool(row["absent"] or row["different_type"])
            c["would_block_type_only"] += bool(row["different_type"])
        if (row["absent"] or row["different_type"] or "command_check" in row or
                row["category"] in ("COMMAND_SCHEMA", "MISSING_FIELDS")):
            evidence_rows.append(row)
    return dict(scope=scope, strong_sha256=pin, stock_turns=len(work), unjoined_model_calls=extra,
                by_stock_result=groups, cases=evidence_rows)


def main():
    _, _, parser = archived_tools()
    require(sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d" and
            sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f", "tokenizer")
    require(shape('{"x":true,"n":1.2}') == {"x": "boolean", "n": "number"} and
            shape('{"x":1,"x":2}') is None and shape('{"x":NaN}') is None, "JSON controls")
    trials = read(REPORTS / "mini-object-grammar-stock-suites-2026-11-21.json")["suites"]
    inputs = [(r["scope"], r["strong_sha256"]) for r in trials]
    for name in ("mini-cython-object-r1332", "mini-cython-dry256-r1334", "mini-cython-draft-scored-r1345"):
        r = read(REPORTS / (name + "-2026-11-21.json"))
        scope = r.get("scope", "halo-q2-mini-cython-object-20261121-r1332")
        inputs.append((scope, r.get("native", r)["strong_sha256"]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        scopes = [audit(name, pin, parser, pool) for name, pin in inputs]
    totals = {}
    for cohort in scopes:
        for category, counts in cohort["by_stock_result"].items():
            totals.setdefault(category, Counter()).update(counts)
    return dict(scopes=scopes, by_stock_result=totals, verified_request_fields=["messages", "model"],
                tasks_rerun=0, commands_executed=0,
                scope_of_comparison="Top-level fields of complete objects only. "
                "R1345 is a separate observation. Outcomes after hypothetical constraints are unknown.")


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
