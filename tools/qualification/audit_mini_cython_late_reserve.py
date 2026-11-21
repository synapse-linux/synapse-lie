# SPDX-License-Identifier: MIT
"""Compare an exact-fit Qwen answer reserve with natural original client turns."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from audit_mini_close_replays import (
    CATALOG, DECODER, EVIDENCE, REPORTS, SUFFIX, archived_tools, audited_stage, decode, read, require, sha,
)
from mini_physical_boundary import physical_turn_evidence

WINDOW = EVIDENCE / "mini-cython-length-gpu-20261121-r1349"
PIN = "304c4cb01cfd428c3401c96098ed104fb0130fc743439a83f80dd43d5e1d91c6"

# Describe only exact observed commands. Different future samples stay unclassified.
ACTION_KINDS = {
    "echo CHECK_STATUS\n": "print_status_marker", "C-c": "interrupt",
    "\n": "send_newline", "echo STARTING && pwd\n": "print_marker_and_working_directory",
}


def verified_json(stage, inventory, path):
    require(sha(path) == inventory[str(path.relative_to(stage))], path.name)
    return read(path)


def natural_closes(scope):
    """Count template tokens around spontaneous closes, including immediate closes."""
    stage = EVIDENCE / scope["scope"] / scope["scope"]
    require(sha(stage / "strong-closure.json") == scope["strong_sha256"], "original closure")
    inventory = read(stage / "strong-closure.json")["artifact_hashes"]

    def checked(path):
        return verified_json(stage, inventory, path)

    plan = checked(stage / "plan.json")
    jobs = set()
    for entry in plan["evaluation"]["jobs"]:
        task = entry["task"]
        lo, hi = [checked(stage / "q2" / f"{task}-{side}.json")["completions"]["last"]["job_id"]
                  for side in ("before", "after")]
        span = range(lo + 1, hi + 1)
        require(jobs.isdisjoint(span), "task range overlap")
        jobs.update(span)

    counts = Counter()
    seen = set()
    for path in (stage / "q2/request-witness").glob("*.0.witness.json"):
        witness = checked(path)
        job = witness["job_id"]
        if job not in jobs:
            continue
        require(job not in seen and witness["retired"] and witness["physical_ids_complete"]
                and witness["forced_reasoning_tokens"] == 0, "native spontaneous reply")
        seen.add(job)
        ids = checked(path.with_name(path.name.replace("witness", "output")))
        require(len(ids) == witness["output_tokens"], "original physical output length")
        if SUFFIX[1] not in ids:
            counts["no_close"] += 1
            continue
        at = ids.index(SUFFIX[1])
        require(ids.count(SUFFIX[1]) == 1 and at + 1 == witness["reasoning_tokens"], "natural channel boundary")
        if at == 0:
            counts["immediate_close"] += 1
        elif tuple(ids[at - 1:at + 2]) == SUFFIX:
            counts["exact_three_ids_after_reasoning"] += 1
        else:
            counts["other_ids_after_reasoning"] += 1
        counts["two_newline_token_after_close"] += ids[at + 1:at + 2] == [SUFFIX[2]]
    require(seen == jobs and len(seen) == scope["requests"], "complete original cohort")
    return dict(scope=scope["scope"], strong_sha256=scope["strong_sha256"], requests=len(jobs),
                counts=dict(sorted(counts.items())))


def recovery(stage, inventory, size, parser, reserve):
    """Apply the same answer-room limit to the next observed repair, without inference."""
    def checked(path):
        return verified_json(stage, inventory, path)

    trial, = stage.glob("q2/benchmark/jobs/*/*__*/agent/trajectory.json")
    steps = [s for s in checked(trial)["steps"] if s["source"] == "agent"]
    path, = (stage / "q2/request-witness").glob("*-12.0.witness.json")
    witness = checked(path)
    ids = checked(path.with_name(path.name.replace("witness", "output")))
    at = ids.index(SUFFIX[1])
    require(witness["job_id"] == 12 and witness["finish"] == 1 and witness["retired"]
            and witness["output_tokens"] == len(ids) and witness["reasoning_tokens"] == at + 1
            and tuple(ids[at - 1:at + 2]) == SUFFIX, "native retry boundary")
    answer, thought, _ = decode(ids, size)
    native = physical_turn_evidence(steps[6], answer, thought, parser)
    require(not native["native_parser_rejection"], "native retry parser")
    actions = [c.keystrokes for c in parser.parse_response(answer.decode()).commands]
    require(native["native_commands"] == len(actions) and "fix_numpy.py" in "".join(actions), "native repair")
    end = at + 2
    limited, _, _ = decode(ids[:end + reserve], size)
    limited_parse = parser.parse_response(limited.decode())
    return actions, dict(job=witness["job_id"], witness_sha256=sha(path), trajectory_sha256=sha(trial),
                         output_tokens=len(ids), sampled_tokens_after_separator=len(ids) - end,
                         after_separator_limit=reserve, limited_parser_accepted=not limited_parse.error,
                         complete_native_command_count=len(actions), core_decode_seconds=witness["decode_ns"]/1e9)


def audit():
    require(sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d"
            and sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f",
            "original decoder and token catalog")
    stage, receipts = audited_stage(WINDOW, PIN)
    host = read(REPORTS / "mini-cython-length-boundary-2026-11-21.json")
    original = EVIDENCE / host["scope"] / host["scope"]
    require(sha(original / "strong-closure.json") == host["strong_sha256"], "source closure")
    inventory = read(original / "strong-closure.json")["artifact_hashes"]
    prompt_path, = (original / "q2/request-witness").glob("*-11.0.prompt.json")
    output_path, = (original / "q2/request-witness").glob("*-11.0.output.json")
    prompt, original_ids = [verified_json(original, inventory, path) for path in (prompt_path, output_path)]
    require(sha(prompt_path) == host["prompt_file_sha256"] and sha(output_path) == host["output_file_sha256"],
            "archived inputs")
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "review.json"
        subprocess.run([sys.executable, "-B", str(stage / "review_capture.py"), str(stage), PIN, output],
                       check=True, timeout=120, stdout=subprocess.DEVNULL)
        review = read(output)
    require(review == read(stage / "independent-review.json"), "independent local review")
    plan = read(stage / "plan.json")
    parser = archived_tools()[2]
    cutoff = host["first_intervention_offset"]
    processes = read(stage / "capture-session.json")["servers"]
    size = plan["model_assets"]["qwen"]["stat"]["bytes"]
    native_actions, retry = recovery(original, inventory, size, parser, host["answer_reserve"])
    rows = []
    for case, rec, process in zip(plan["cases"], review["cases"], processes, strict=True):
        data = read(stage / case["file"])
        host_case, = (r for r in host["cases"] if r["file"] == case["file"])
        require(sha(stage / case["file"]) == host_case["sha256"], "previously qualified inputs")
        prefix = data["prefix_ids"]
        require(data["prompt_ids"] + prefix[:64] == prompt + original_ids[:cutoff], "original physical history")
        require(prefix[64:] == (list(SUFFIX) if case["action"] == "close" else []), "only appended suffix changes")
        require(len(data["prompt_ids"]) + len(prefix) + data["continuation_max_tokens"] == host["context"],
                "exact-fit context")
        path = stage / "capture" / rec["name"] / "continuation-output.i32"
        require(sha(path) == rec["output_sha256"], "raw sampled IDs")
        ids = [v for v, in struct.iter_unpack("<i", path.read_bytes())]
        answer, _, channels = decode(prefix + ids, size)
        injected = decode(prefix, size)[0]
        require(answer.startswith(injected), "output channel prefix")
        visible = answer[len(injected):]
        parsed = parser.parse_response(answer.decode())
        accepted = bool(visible.strip()) and not parsed.error
        actions = [c.keystrokes for c in parsed.commands] if accepted else []
        rows.append(dict(seed=case["seed"], action=case["action"], available_tokens=data["continuation_max_tokens"],
                         new_tokens=len(ids), natural_stop=rec["natural_stop"], reasoning_open=channels["reasoning_open"],
                         model_visible_bytes=len(visible), model_visible_nonblank=bool(visible.strip()),
                         native_parser_accepted=accepted, parser_warning=bool(parsed.warning) if accepted else None,
                         task_complete_claim=parsed.is_task_complete if accepted else None, commands=len(actions),
                         command_inputs_match_original_retry=actions == native_actions if accepted else None,
                         observed_action_kinds=[ACTION_KINDS.get(a, "unclassified") for a in actions],
                         command_sha256=[hashlib.sha256(a.encode()).hexdigest() for a in actions],
                         continuation_i32_sha256=sha(path), initial_logits_sha256=rec["vocabulary_sha256"],
                         process_wall_seconds=process["wall_seconds"]))
    scopes = read(REPORTS / "mini-answer-reserve-exposure-2026-11-21.json")["scopes"]
    full = [s for s in scopes if s["scope"] in {"halo-q2-mini-length8-full-20261114-r1094",
                                               "halo-q2-mini-high-selected-full-20261115-r1118"}]
    require(len(full) == 2, "two complete suites")
    return dict(task=host["task"], source_scope=host["scope"], source_strong_sha256=host["strong_sha256"],
                plan_sha256=PIN, model="Original Qwen Q2", runtime="ROCm 10", context=host["context"],
                source_job=host["job"], original_prompt_tokens=len(prompt), original_output_tokens=len(original_ids),
                first_forced_offset=cutoff, answer_reserve=host["answer_reserve"], forced_history_tokens=64,
                original_core_decode_seconds=host["original_core_decode_seconds"], native_retry=retry,
                native_close_format=[natural_closes(s) for s in full], rows=rows, closure=receipts,
                local_review_matches_remote=True, scored_tasks=0, generated_commands_executed=0,
                limitations="Exact original token IDs with earlier reasoning cold-prefilled. The original used a warm "
                            "12,288-token prefix and provider entropy. Each wall time includes process setup, cold "
                            "prefill and the sampled continuation. The observed native retry used a different prompt.")


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
