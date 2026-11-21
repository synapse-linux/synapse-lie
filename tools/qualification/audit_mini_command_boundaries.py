# SPDX-License-Identifier: MIT
"""Join original newline warnings to model output, accepted keys, and recorded PTY input."""
from collections import Counter
from datetime import datetime
import json
from functools import cache
import re
import struct

from audit_mini_close_replays import CATALOG, DECODER, audited_stage, decode
from audit_mini_decision_histories import compare_draws, sampler
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, archived_tools, read, require, sha
from mini_physical_boundary import physical_turn_evidence


CONTROL_BYTES = {"C-c": "\x03", "C-z": "\x1a"}
WARNING = re.compile(r"(?m)^- Command (\d+) should end with newline when followed by another command\.")
FORWARDED = "Previous response had warnings:\nWARNINGS: "
HARBOR = EVIDENCE / "mini-native-audit-20261111-r915/original-harbor/harbor"
REPORT = REPORTS / "mini-cython-loop-action-r1335-2026-11-21.json"
JSON_KEYS = re.compile(rb'"keystrokes"\s*:\s*("(?:[^"\\]|\\.)*")')


def warning_indices(text):
    return [int(m[1]) - 1 for m in WARNING.finditer(text)]


def key_kind(key):
    if key in CONTROL_BYTES:
        return {"C-c": "interrupt_key", "C-z": "suspend_key"}[key]
    if key == "q":
        return "literal_q"
    return "literal_text"


@cache
def penalty_reader():
    api = sampler()
    # A repeated ordinary (non-breaker) ID must activate the original DRY policy.
    (row,) = compare_draws(api, [42] * 64, [42])
    _, affected, _, change, _ = row
    require(affected and change < 0, "positive DRY control")
    return api


def string_boundary(plan, prompt, ids, answer, keys, j):
    """Find the original draw containing the JSON closing quote. Never retokenize it."""
    fields = list(JSON_KEYS.finditer(answer))
    require([json.loads(m[1]) for m in fields] == keys, "physical JSON keystrokes spans")
    pos = fields[j].end(1) - 1
    model_size = plan["model_assets"]["qwen"]["stat"]["bytes"]
    lo, hi = 0, len(ids)
    while hi - lo > 1:
        mid = (hi + lo) // 2
        _, _, meta = decode(ids[:mid], model_size)
        if meta["answer_bytes"] <= pos:
            lo = mid
        else:
            hi = mid
    before = decode(ids[:lo], model_size)[0]
    after = decode(ids[:hi], model_size)[0]
    require(answer.startswith(after) and after.startswith(before) and len(before) <= pos < len(after)
            and answer[pos:pos+1] == b'"', "physical token and quote boundary")
    expected = {"multiplier":1,"base":1.75,"allowed_length":8,"penalty_last_n":64,
                "sequence_breakers":[":","*",'"']}
    require(plan["expected_dry_defaults"] == expected, "original penalty settings")
    # The history and all possible penalized IDs fit within the last 64 accepted IDs.
    # Both implementations check the complete support independently for this first row.
    require(pos == len(before), "closing quote begins at the sampled token boundary")
    history = (prompt + ids[:lo])[-64:]
    api = penalty_reader()
    (row,) = compare_draws(api, history, [ids[lo]])
    _, any_penalty, _, selected_change, _ = row
    penalized = 0
    penalized_lf = 0
    if any_penalty:
        for token in sorted(set(history)):
            (candidate_row,) = compare_draws(api, history, [token])
            if candidate_row[3] == 0:
                continue
            require(candidate_row[3] < 0, "unexpected positive DRY adjustment")
            penalized += 1
            alternative = decode(ids[:lo] + [token], model_size)[0]
            require(alternative.startswith(before), "alternative physical output prefix")
            piece = alternative[len(before):]
            spellings = (br'\n', br'\u000a', br'\u000A')
            if piece and any(s.startswith(piece) or piece.startswith(s) for s in spellings):
                penalized_lf += 1
    require(any_penalty == bool(penalized), "complete DRY support")
    return dict(output_index=lo, quote_offset_in_answer=pos, token_bytes=len(after)-len(before),
                quote_offset_in_token=pos-len(before), actual_token_dry_change=selected_change,
                penalized_token_count=penalized, penalized_possible_json_line_feed=penalized_lf)


def original_cases(cohort, parser, sources, only_task=None):
    folder = EVIDENCE / cohort["scope"]
    stage = folder / folder.name
    proof = read(folder / "collection-verification.json")
    require(proof["inventory_verified"] and proof["external_passed"] and
            sha(stage / "plan.json") == proof["plan_sha256"] and
            sha(stage / "strong-closure.json") == cohort["strong_sha256"] == proof["strong_sha256"],
            "archived receipts")
    index = read(stage / "strong-closure.json")["artifact_hashes"]
    plan = read(stage / "plan.json")
    require(all(plan["harbor_original_sources"][s] == digest for s, digest in sources.items()),
            "Harbor source identity")

    def checked(path):
        require(sha(path) == index[str(path.relative_to(stage))], str(path.name))
        return path

    rows, trials, count = [], 0, 0
    q2 = stage / "q2"
    for traj in sorted((q2 / "benchmark/jobs").glob("*/*__*/agent/trajectory.json")):
        task = traj.parent.parent.name.split("__")[0]
        if only_task and task != only_task:
            continue
        steps = [s for s in read(checked(traj))["steps"] if s["source"] == "agent"]
        trials += 1
        count += len(steps)
        recording = None
        for i, step in enumerate(steps):
            keys = [c["arguments"]["keystrokes"] for c in step.get("tool_calls") or []
                    if c["function_name"] == "bash_command"]
            positions = [j for j,k in enumerate(keys[:-1]) if k and not k.endswith("\n")]
            feedback = [r["content"] for r in (step.get("observation") or {}).get("results", [])
                        if isinstance(r.get("content"), str)]
            forwarded = [idx for text in feedback if text.startswith(FORWARDED)
                         for idx in warning_indices(text[len(FORWARDED):].split("\n\n", 1)[0])]
            if not positions and not forwarded:
                continue
            if recording is None:
                cast = checked(traj.with_name("recording.cast"))
                with cast.open() as stream:
                    epoch = json.loads(next(stream))["timestamp"]
                    recording = [json.loads(line) for line in stream]
                before, after = [read(checked(q2 / f"{task}-{name}.json"))["completions"]["last"]["job_id"]
                                 for name in ("before","after")]
                witnesses = {}
                for job in range(before + 1, after + 1):
                    path, = (q2 / "request-witness").glob(f"*-{job}.0.witness.json")
                    item = read(checked(path))
                    require(item["retired"] and item["job_id"] == job, "witness identity")
                    witnesses[job] = (path, item)
                receipt = traj.parent.parent / "result.json"
                rewards = read(checked(receipt))["verifier_result"]["rewards"]
            matching = [(path, item) for path, item in witnesses.values()
                        if (item["prompt_tokens"], item["output_tokens"]) ==
                        (step["metrics"]["prompt_tokens"], step["metrics"]["completion_tokens"])]
            require(len(matching) == 1, "ambiguous physical turn")
            path, witness = matching[0]
            ids_path = checked(path.with_name(path.name.replace(".witness.json",".output.json")))
            ids = read(ids_path)
            require(witness["physical_ids_complete"] and len(ids) == witness["output_tokens"], "physical IDs")
            answer, thought, _ = decode(ids, plan["model_assets"]["qwen"]["stat"]["bytes"])
            physical_turn_evidence(step, answer, thought, parser)
            parsed = parser.parse_response(answer.decode())
            require(warning_indices(parsed.warning) == positions, "original parsed command positions")
            end = datetime.fromisoformat(step["timestamp"]).timestamp() - epoch
            start = datetime.fromisoformat(steps[i-1]["timestamp"]).timestamp() - epoch if i else 0
            events = [r for r in recording if start < r[0] <= end]
            typed = "".join(r[2] for r in events if r[1] == "i")
            require(typed == "".join(CONTROL_BYTES.get(k,k) for k in keys), "native PTY input mismatch")
            for j in positions:
                a,b = keys[j:j+2]
                boundary = a[-24:] + b[:12]
                end_offset = sum(len(CONTROL_BYTES.get(k,k)) for k in keys[:j+1])
                size = 0
                between = []
                for _, kind, text in events:
                    if kind == "i":
                        size += len(text)
                    elif kind == "o" and size == end_offset:
                        between.append(text)
                prompt_seen = bool(re.search(r"root@[a-z0-9]+:[^\r\n]*# ", "".join(between)))
                decision = None
                if key_kind(a) == "literal_text":
                    pp = checked(path.with_name(path.name.replace(".witness.json",".prompt.json")))
                    decision = string_boundary(plan, read(pp), ids, answer, keys, j)
                rows.append(dict(task=task,turn=i+1,command=j+1,kind=key_kind(a),
                                 shell_prompt_before_next_input=prompt_seen,quote_draw=decision,
                                 original_warning_forwarded=j in forwarded, model_and_native_calls_match=True,
                                 entire_turn_matches_pty=True,
                                 terminal_echo_contains_literal_boundary=(
                                     any(boundary in t.partition("\n\n")[2] for t in feedback)
                                     if key_kind(a) == "literal_text" else None),
                                 reward=rewards, trajectory_sha256=sha(traj),recording_sha256=sha(cast),
                                 output_ids_sha256=sha(ids_path),job=witness["job_id"]))
    return dict(scope=folder.name, strong_sha256=cohort["strong_sha256"], trials=trials,
                agent_turns=count, warnings=rows)


def diagnostic_cases(report, parser):
    folder = EVIDENCE / "mini-cython-loop-action-20261121-r1335"
    stage, receipts = audited_stage(folder, report["plan_sha256"])
    require(receipts == report["closure"], "diagnostic receipts")
    plan = read(stage / "plan.json")
    review = read(stage / "independent-review.json")
    result = []
    for case, arm, prior in zip(plan["cases"], review["cases"], report["cases"], strict=True):
        if case["action"] != "close":
            continue
        output = stage / "capture" / arm["name"] / "continuation-output.i32"
        require(sha(output) == prior["output_sha256"] == arm["output_sha256"], "diagnostic output IDs")
        preset = stage / case["file"]
        require(sha(preset) == plan["staged_sha256"][case["file"]], "diagnostic prefix")
        ids = [t for t, in struct.iter_unpack("<i",output.read_bytes())]
        answer, _, _ = decode(read(preset)["prefix_ids"]+ids, plan["model_assets"]["qwen"]["stat"]["bytes"])
        r = parser.parse_response(answer.decode())
        require(not r.error and len(r.commands) == prior["terminal_commands"], "saved command count")
        keys = [c.keystrokes for c in r.commands]
        positions = warning_indices(r.warning)
        require(len(positions) == prior["commands_without_trailing_newline_before_next"], "warning coverage")
        result.append(dict(seed=case["seed"], warning_commands=[j+1 for j in positions],
                           warned_key_kinds=[key_kind(keys[j]) for j in positions],
                           terminal_calls=len(keys),executed_calls=0,output_sha256=sha(output)))
    return result


def main():
    report = read(REPORT)
    require(sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d" and
            sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f", "decoder")
    _, _, parser = archived_tools()
    sources = {f"agents/terminus_2/{f}":sha(HARBOR/"agents/terminus_2"/f) for f in
               ("terminus_2.py","tmux_session.py","terminus_json_plain_parser.py")}
    cohorts = [original_cases(c, parser, sources) for c in report["historical_parser_review"]["cohorts"]]
    historical = original_cases(dict(scope="halo-q2-mini-native-rope-20261112-r959",
                                strong_sha256="4f19ec46fcca84b8077d569f7656a099a03f8946c188d3796f4cfaed7cdf5790"),
                                parser, sources, only_task="build-cython-ext")
    print(json.dumps(dict(harbor_sources=sources, diagnostic=diagnostic_cases(report,parser), cohorts=cohorts,
                          historical_cython=historical,
                          warning_types=Counter(row["kind"] for c in cohorts for row in c["warnings"]),
                          scored_turns=sum(c["agent_turns"] for c in cohorts),
                          new_GPU_requests=0, new_terminal_commands=0),indent=2))


if __name__ == "__main__":
    main()
