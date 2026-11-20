# SPDX-License-Identifier: MIT
"""Replay physical Mini prompts and count the observed ends of repeated passages."""
import argparse
from array import array
from collections import Counter
import ctypes
import hashlib
import math
import json
from itertools import product
from pathlib import Path
import runpy


def classify(prompt, reasoning, width, window, cutoff):
    """An occurrence must end before this token. Matches may overlap."""
    if not (0 < width <= window and cutoff >= width):
        raise ValueError("invalid width, history or boundary")
    joined = array("I", prompt + reasoning)
    size = joined.itemsize
    raw = joined.tobytes()
    boundary = len(prompt)
    previous = {}
    prompt_spans = set()
    counts = Counter()
    for end in range(width, len(joined) + 1):
        span = raw[(end - width) * size:end * size]
        # Only the last token of the span is scored; the origin history is causal.
        if end > boundary + cutoff:
            counts["tokens"] += 1
            if span in previous:
                old_end = previous[span]
                counts["matched"] += 1
                if old_end - width >= end - 1 - window:
                    counts["in_recent_window"] += 1
                if span in prompt_spans:
                    counts["in_prompt"] += 1
                if old_end - width >= boundary:
                    counts["in_prior_reasoning"] += 1
        if end <= boundary:
            prompt_spans.add(span)
        previous[span] = end
    return {key: counts[key] for key in (
        "tokens", "matched", "in_prompt", "in_prior_reasoning", "in_recent_window")}


def validate():
    for size in range(1, 9):
        for stream in product((0, 1), repeat=size):
            for boundary in range(size + 1):
                for width in (1, 2, 3):
                    cutoff, window = width, 4
                    actual = classify(list(stream[:boundary]), list(stream[boundary:]),
                                      width, window, cutoff)
                    expected = dict.fromkeys(actual, 0)
                    for index in range(boundary + cutoff, size):
                        span = stream[index + 1 - width:index + 1]
                        starts = [i for i in range(index + 1 - width)
                                  if stream[i:i + width] == span]
                        expected["tokens"] += 1
                        expected["matched"] += bool(starts)
                        expected["in_recent_window"] += any(i >= index-window for i in starts)
                        expected["in_prompt"] += any(i+width <= boundary for i in starts)
                        expected["in_prior_reasoning"] += any(i >= boundary for i in starts)
                    if actual != expected:
                        raise ValueError((stream, boundary, width, actual, expected))


def replay_dry(api, prompt, output, close, cutoff):
    bindings = api["ns"]
    breakers = api["breakers"]
    combined = prompt + output
    results = {}
    # Restore the exact prefix once per window. Then score each token before accepting it.
    for window in (64, 256, 1024):
        options = bindings["opts"](mult=5.359375, base=1.75, allowed=11, window=window)
        ptr = api["P"]()
        if api["create"](ctypes.byref(options), 248320, breakers, len(breakers),
                         16 * 1024 * 1024, ctypes.byref(ptr)) or not ptr.value:
            raise RuntimeError("unable to start DRY replay")
        counts = Counter()
        controls = 0
        try:
            history = combined[:len(prompt) + cutoff]
            if api["accept"](ptr, bindings["u32"](history), len(history)):
                raise RuntimeError("unable to restore the recorded history")
            for position in range(cutoff, close + 1):
                token = output[position]
                api["prepare"](ptr)
                score = api["adjust"](ptr, token, 0.0)
                if not math.isfinite(score) or score > 0:
                    raise ValueError("invalid DRY deduction")
                if (position in (cutoff, close) or position % 127 == 0
                        or (score < 0 and counts["penalized"] < 4)):
                    end = len(prompt) + position
                    history = combined[max(0, end-window):end]
                    zero, actual = (api["F"] * 1)(0.0), (api["F"] * 1)()
                    code = bindings["ref_dry"](zero, 1, bindings["u32"]([token]),
                        bindings["u32"](history), len(history), ctypes.byref(options),
                        breakers, len(breakers), actual)
                    if code or actual[0] != score:
                        raise ValueError("deduction differs from reference")
                    controls += 1
                if position == close:
                    close_deduction = abs(score)
                    break
                counts["penalized"] += score < 0
                value = api["U"](token)
                if api["accept"](ptr, ctypes.byref(value), 1):
                    raise RuntimeError("unable to accept recorded token")
        finally:
            api["destroy"](ptr)
        results[str(window)] = dict(penalized_tail_tokens=counts["penalized"],
                                    natural_close_deduction=close_deduction,
                                    independent_checks=controls)
    return results


def pinned_module(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"archived replay module differs: {path.name}")
    return runpy.run_path(str(path))


def analyze(root):
    if not __debug__:
        raise RuntimeError("archived collection checks require Python assertions")
    validation = root / "docs/development/validation"
    evidence = root / "evidence"
    loader = evidence / "halo-q2-mini-regex-budget8192-20261120-r1280/audit-budget.py"
    ns = pinned_module(loader, "ad45f9ccb37d8a1a0c822fcaf84a4216ea4084148e0e016581e4ed0dca01bba3")
    cohort = validation / "mini-selected-medium-core19-2026-11-19.json"
    cohort_hash = ns["sha"](cohort)
    if cohort_hash != "1eb6c6c10a4f520dea9050e01776eda43ce5cfb3d92807b1c7acbab456a32b1b":
        raise ValueError("unexpected first-attempt cohort")
    sampler = evidence / "mini-regex-repeated-passages-20261119-r1256/history.py"
    api = pinned_module(sampler, "fdac803268a678df00fba299d03ec882e509009972777dc86a28dc88a92e63b9")
    parser_loader = evidence / "halo-q2-mini-dry-onset11-transfer-20261119-r1263/summarize-selected-profile.py"
    native_reader = pinned_module(parser_loader, "32de09e3b9d39d9bcade957ee65f74532687de883192928b6d0012a9a896d9be")
    parser, parser_pin = native_reader["original_parser"]()
    dry_defaults = dict(multiplier=5.359375, base=1.75, allowed_length=11,
                        penalty_last_n=64, sequence_breakers=[":", "*", '"'])
    rows = []
    widths = (16, 32, 64)
    window, cutoff = 64, 8192
    total_calls = 0
    for task in ns["read"](cohort)["rows"]:
        native = task["native"]
        folder = evidence / task["source"]
        total = native["replies"] if native else None
        turns = ns["turns"](folder, task["task"], task["receipt_sha256"], total)
        total_calls += len(turns)
        if not any(w["reasoning_tokens"] > cutoff for _, w, _ in turns):
            continue
        results = folder / folder.name / "q2/benchmark/jobs"
        trajectory, = results.glob("*-" + task["task"] + "/*__*/agent/trajectory.json")
        if ns["sha"](trajectory) != native["trajectory_sha256"]:
            raise ValueError("native trajectory differs")
        steps = [s for s in ns["read"](trajectory)["steps"] if s["source"] == "agent"]
        for turn, (step, (path, witness, checked)) in enumerate(zip(steps, turns, strict=True), 1):
            if witness["reasoning_tokens"] <= cutoff:
                continue
            prompt_path, output_path = [path.with_name(path.name.replace(
                ".witness.json", "." + role + ".json")) for role in ("prompt", "output")]
            prompt, output = checked(prompt_path), checked(output_path)
            if (len(prompt) != witness["prompt_tokens"] or len(output) != witness["output_tokens"]
                    or output.count(248069) != 1 or witness["reasoning_token_limit"] != 0
                    or witness["forced_reasoning_tokens"] != 0):
                raise ValueError("invalid physical request or unexpected budget")
            close = output.index(248069)
            if close + 1 != witness["reasoning_tokens"]:
                raise ValueError("reasoning boundary differs from native count")
            plan = ns["read"](folder / folder.name / "plan.json")
            if plan["expected_dry_defaults"] != dry_defaults:
                raise ValueError("unexpected configured sampler")
            dry = replay_dry(api, prompt, output, close, cutoff)
            event = native_reader["response_evidence"](step, parser)
            tail = {str(width): classify(prompt, output[:close], width, window, cutoff)
                    for width in widths}
            rows.append(dict(task=task["task"], turn=turn, receipt_sha256=task["receipt_sha256"],
                             witness_sha256=ns["sha"](path), prompt_sha256=ns["sha"](prompt_path),
                             output_sha256=ns["sha"](output_path), prompt_tokens=len(prompt),
                             reasoning_before_close=close, passed=task["passed"],
                             decode_ns=witness["decode_ns"],
                             native_parser_rejection=event["native_parser_rejection_recorded"],
                             native_tool_calls=len(step.get("tool_calls") or []),
                             tail=tail, dry=dry))
    if total_calls != 230 or len(rows) != 6:
        raise ValueError("incomplete selected cohort")
    totals = {}
    for width in map(str, widths):
        totals[width] = {field: sum(row["tail"][width][field] for row in rows)
                         for field in rows[0]["tail"][width]}
    dry_totals = {h: sum(row["dry"][h]["penalized_tail_tokens"] for row in rows)
                  for h in rows[0]["dry"]}
    return dict(schema="lie.mini.long-reasoning-replay.v1", cohort_sha256=cohort_hash,
                audit_sha256=ns["sha"](Path(__file__)),
                receipt_reader_sha256=ns["sha"](loader), sampler_reader_sha256=ns["sha"](sampler),
                original_parser_sha256=parser_pin, requests_checked=total_calls,
                cutoff=cutoff, recent_history_tokens=window, widths=list(widths),
                definition=(
                    "For each reasoning token after the first 8192, count whether it ends an "
                    "exact repeated span. An earlier span may overlap and must have ended "
                    "before this token. Prompt and earlier-reasoning counts can overlap. A "
                    "prior span crossing their boundary counts toward matched. Recent "
                    "requires the whole prior span to fit in the preceding 64 tokens."
                ),
                limitations=(
                    "Fixed physical histories. Intent, usefulness, alternate sampling "
                    "choices and saved wall time are unmeasured. decode_ns covers the "
                    "entire request."
                ),
                totals=totals, dry_defaults=dry_defaults, dry_penalized_totals=dry_totals,
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    validate()
    print(json.dumps(analyze(args.root.resolve()), indent=2, allow_nan=False))
