# SPDX-License-Identifier: MIT
"""Compare native end-of-turn decisions with newly sampled free continuations."""
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from audit_mini_close_replays import (
    EVIDENCE, REPORTS, SUFFIX, archived_tools, audited_stage, decode, read, require, sha,
)
from audit_mini_hidden_draft_retries import actions, digest
from sampling_trace_reader import frames

FOLDER = EVIDENCE / "mini-hidden-eot-continuations-20261121-r1350"
PIN = "e8372a10c0e0802d4cf505c3a6f45c09f6ccafc446b0698d699b62b4e439c6a1"
JOBS = (148, 391, 397)


def terminal_scores(raw):
    """Rank and full-vocabulary softmax before any per-request sampler penalties."""
    require(len(raw) == 248320 * 4, "full vocabulary")
    logits = [value for value, in struct.iter_unpack("<f", raw)]
    maximum = max(logits)
    eot = logits[248046]
    require(math.isfinite(maximum) and math.isfinite(eot) and not any(math.isnan(x) for x in logits),
            "finite terminal score")
    denominator = math.fsum(math.exp(x - maximum) for x in logits)
    return dict(raw_rank=1 + sum(x > eot for x in logits),
                raw_probability=math.exp(eot - maximum) / denominator)


def original_rows(stage, inventory):
    path = stage / "q2/sampling/sampling.trace"
    hash_state = hashlib.sha256()
    rows = {job: [] for job in JOBS}
    for frame in frames(path, digest=hash_state):
        job = frame.get("job_id")
        if job not in rows or frame["kind"] != 2:
            continue
        decision = frame["decision"]
        if decision["token"] == 248046:
            rows[job].append(dict(
                position=frame["position_before"], decision_kind=decision["kind"],
                deferred=bool(decision["deferred"]), mapped_ids=len(decision["logit_ids"]) // 4,
                logit_count=len(decision["logits_bits"]) // 4,
                eot=terminal_scores(decision["logits_bits"]) if not len(decision["logit_ids"])
                    and len(decision["logits_bits"]) == 248320 * 4 else None,
                logits_sha256=hashlib.sha256(decision["logits_bits"]).hexdigest()))
    require(hash_state.hexdigest() == inventory[str(path.relative_to(stage))], "original trace SHA")
    return rows, hash_state.hexdigest()


def audit():
    stage, closure = audited_stage(FOLDER, PIN)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "review.json"
        subprocess.run([sys.executable, "-B", stage/"review_capture.py", stage, PIN, path],
                       check=True, stdout=subprocess.DEVNULL, timeout=180)
        require(read(path) == read(stage/"independent-review.json"), "independent local review")
    plan = read(stage/"plan.json")
    inputs = read(stage/"native-inputs.json")
    source = EVIDENCE/inputs["original_scope"]/inputs["original_scope"]
    source_pin = inputs["source_strong_sha256"]
    prior = read(REPORTS/"mini-hidden-draft-retries-2026-11-21.json")
    require(sha(source/"strong-closure.json") == prior["strong_sha256"] == source_pin, "original closure")
    inventory = read(source/"strong-closure.json")["artifact_hashes"]
    require(sha(source/"plan.json") == inventory["plan.json"] == inputs["source_plan_sha256"], "original plan")
    native, trace_hash = original_rows(source, inventory)
    size = plan["model_assets"]["qwen"]["stat"]["bytes"]
    parser = archived_tools()[2]
    review = read(stage/"independent-review.json")["cases"]
    processes = read(stage/"capture-session.json")["servers"]
    originals = {}
    for original in inputs["originals"].values():
        job = original["job"]
        row, = (r for r in prior["rows"] if r["job"] == job)
        witness = source/"q2/request-witness"
        def checked_ids(index, part):
            f, = witness.glob(f"*-{index}.0.{part}.json")
            require(sha(f) == inventory[str(f.relative_to(source))], "native physical IDs")
            if index == job:
                require(sha(f) == original[part+"_file_sha256"], "original file hash")
            return read(f)

        prompt = checked_ids(job, "prompt")
        prefix = checked_ids(job, "output")
        hidden_answer, thought, _ = decode(prefix, size)
        require(row["bytes_before_object"] == 0 and not hidden_answer, "hidden draft start")
        draft = parser.parse_response(thought[:row["object_bytes"]].decode())
        retry_answer, _, _ = decode(checked_ids(row["next_accepted_job"], "output"), size)
        retry = parser.parse_response(retry_answer.decode())
        for parsed, key in [(draft, "draft_action_sha256"), (retry, "retry_action_sha256")]:
            require(not parsed.error and digest(actions(parsed)) == row[key], "original commands")
        originals[job] = prompt, prefix, row, draft, retry

    results = []
    for entry, rec, proc in zip(plan["cases"], review, processes, strict=True):
        job = inputs["originals"][entry["task"]]["job"]
        prompt, prefix, row, draft, retry = originals[job]
        case = read(stage/entry["file"])
        require(case["prompt_ids"] == prompt and case["prefix_ids"] ==
                prefix + (list(SUFFIX) if entry["action"] == "close" else []), "intervention")
        require(not case["require_reasoning_answer"] and not case["require_reasoning_object"], "no grammar")
        capture = stage/"capture"/rec["name"]
        raw = (capture/"forced-frontier.f32").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == rec["vocabulary_sha256"], "captured frontier")
        ids = [t for t, in struct.iter_unpack("<i", (capture/"continuation-output.i32").read_bytes())]
        require(len(ids) == rec["generated"], "generated tokens")
        injected = decode(case["prefix_ids"], size)[0]
        visible, _, meta = decode(case["prefix_ids"]+ids, size, check_loop=True)
        require(visible.startswith(injected) and not injected.strip(), "no injected answer")
        sampled = visible[len(injected):]
        parsed = parser.parse_response(visible.decode())
        accepted = bool(sampled.strip()) and rec["natural_stop"] and not parsed.error
        signature = digest(actions(parsed)) if accepted else None
        ordered = [cmd.keystrokes for cmd in parsed.commands] if accepted else []
        source_hashes = {r["logits_sha256"] for r in native[job] if r["logit_count"] == 248320 and not r["mapped_ids"]}
        results.append(dict(task=row["task"], native_turn=row["native_turn"], job=job, action=entry["action"],
                            seed=entry["seed"], sampled=rec["generated"], natural_stop=rec["natural_stop"],
                            terminal_token=rec["terminal_id"], visible_sampled_bytes=len(sampled),
                            native_parser_accepted=accepted, parser_warning=bool(parsed.warning) if accepted else None,
                            commands=len(ordered), marks_complete=parsed.is_task_complete if accepted else None,
                            same_actions_as_hidden_draft=(signature == row["draft_action_sha256"]) if accepted else None,
                            same_actions_as_native_retry=(signature == row["retry_action_sha256"]) if accepted else None,
                            same_input_sequence_as_native_retry=actions(parsed, False)==actions(retry, False)
                            if accepted else None,
                            distinct_inputs_shared_with_draft=len(set(ordered) & {c.keystrokes for c in draft.commands})
                            if accepted else None,
                            distinct_inputs_shared_with_retry=len(set(ordered) & {c.keystrokes for c in retry.commands})
                            if accepted else None,
                            token_loop_episodes=meta["token_loop_episodes"], wall_seconds=round(proc["wall_seconds"],3),
                            initial_logits_sha256=rec["vocabulary_sha256"], initial_eot=terminal_scores(raw),
                            initial_logits_match_a_recorded_full_eot_row=rec["vocabulary_sha256"] in source_hashes
                            if entry["action"]=="continue" and source_hashes else None))
    require(all(any(r["eot"] for r in rows) for rows in native.values()), "archived terminal rows")
    return dict(plan_sha256=PIN, native_plan_sha256=inputs["source_plan_sha256"], native_trace_sha256=trace_hash,
                native_strong_sha256=source_pin, source_scope=inputs["original_scope"], native_eot_rows=native,
                runs=results, closure=closure, local_review_matches_remote=True, scored_tasks=0,
                generated_commands_executed=0, limitations="Three retrospectively selected hidden drafts in high thinking. "
                "Reconstructed checkpoints and fixed seeds do not restore original KV bytes or sampling entropy. "
                "The close condition inserts three physical tokens before sampling. Matching command inputs and "
                "durations tests textual agreement. The original trace was filtered to selected terminal decisions. Raw probability excludes request-time filtering and penalties.")


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
