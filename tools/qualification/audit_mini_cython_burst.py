# SPDX-License-Identifier: MIT
"""Check the archived Cython continuations at each possible MTP commit offset."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from audit_mini_close_replays import EVIDENCE, REPORTS, SUFFIX, archived_tools, audited_stage, decode, read, require, sha
from audit_mini_cython_source_repair import UndefinedRegexFunction, digest, evaluate, literal_edits, source_blobs


FOLDER = EVIDENCE / "mini-cython-draft-burst-20261121-r1343"
PIN = "ada7768af991cc061298b2423d9906671913afe7472d86b869970e7353a737b8"


def run(repo):
    stage, closure = audited_stage(FOLDER, PIN)
    with tempfile.TemporaryDirectory(dir=FOLDER) as tmp:
        replay = Path(tmp) / "review.json"
        subprocess.run([sys.executable, "-B", stage / "review_capture.py", stage, PIN, replay],
                       check=True, stdout=subprocess.DEVNULL)
        review = read(replay)
        require(review == read(stage / "independent-review.json"), "independent review replay")
    plan, inputs = read(stage / "plan.json"), read(stage / "native-inputs.json")
    record = read(REPORTS / "mini-cython-pyknotid-source-repair-2026-11-21.json")
    original = EVIDENCE / inputs["original_scope"] / inputs["original_scope"]
    require(sha(original / "strong-closure.json") == inputs["original_strong_sha256"], "original closure")
    inventory = read(original / "strong-closure.json")["artifact_hashes"]

    def original_ids(kind):
        path, = (original / "q2/request-witness").glob("*-11.0." + kind + ".json")
        require(sha(path) == inventory[str(path.relative_to(original))], "original " + kind)
        return read(path)

    prompt, output = original_ids("prompt"), original_ids("output")
    sources = source_blobs(repo)
    inventory_digest = digest(json.dumps({name: digest(data) for name, data in sources.items()}, sort_keys=True).encode())
    require(inventory_digest == record["input_manifest_sha256"], "original package sources")
    reference = record["candidates"][0]["changed_files"]
    require(reference == record["candidates"][1]["changed_files"], "immediate closure reference")
    parser = archived_tools()[2]

    @lru_cache(maxsize=32)
    def replay_literals(command):
        try:
            ops = literal_edits(command)
        except UndefinedRegexFunction as exc:
            return {"supported": True, "undefined_before_first_write": str(exc)}
        except (ValueError, IndexError, SyntaxError):
            return {"supported": False}
        try:
            actual = evaluate(sources, ops)
        except re.error:
            return {"supported": True, "invalid_regular_expression": True}
        return dict(supported=True, matches_immediate_repair=actual["changed_files"] == reference,
                    modified_files=len(actual["changed_files"]), changed_lines=actual["changed_lines"],
                    aliases_remaining=actual["target_spellings_after"],
                    other_member_occurrences_lost=actual["other_member_occurrences_lost"])

    # Compare the two archived proposals as data. Neither is sent to the terminal or client.
    size = plan["model_assets"]["qwen"]["stat"]["bytes"]
    visible, thought, _ = decode(output[:inputs["draft_end_offset"] + 1], size)
    require(not visible, "original draft channel")
    text = thought.decode()
    at = text.index("{")
    recorded_drafts = []
    for _ in range(2):
        _, end = json.JSONDecoder().raw_decode(text, at)
        parsed = parser.parse_response(text[at:end])
        require(not parsed.error and len(parsed.commands) == 1, "archived draft structure")
        recorded_drafts.append(replay_literals(parsed.commands[0].keystrokes))
        at = end + len(text[end:]) - len(text[end:].lstrip())

    start = inputs["draft_end_offset"]
    require(start == 1551 and len(prompt) == 15712 and inputs["close_ids"] == list(SUFFIX), "original boundary")
    rows, frontiers = [], defaultdict(set)
    expected = {(seed, "close", lag) for seed in [42, 19] for lag in range(1, 8)}
    expected.update((seed, "continue", 7) for seed in [42, 19])
    for arm, reviewed in zip(plan["cases"], review["cases"], strict=True):
        lag, seed, action = arm["lag"], arm["seed"], arm["action"]
        name = f"cython-{seed}-{action}-lag{lag}"
        require(arm["file"] == name + ".case.json" and reviewed["name"] == name, "case identity")
        expected.remove((seed, action, lag))
        path = stage / arm["file"]
        require(sha(path) == arm["sha256"], "case hash")
        req = read(path)
        at = start + lag
        require(req["prompt_ids"] == prompt + output[:at-64] and req["seed"] == seed and
                req["prefix_ids"] == output[at-64:at] + (list(SUFFIX) if action == "close" else []) and
                req["continuation_max_tokens"] == 2048, "matched physical intervention")
        file = stage / "capture" / name / "continuation-output.i32"
        require(sha(file) == reviewed["output_sha256"], "physical output")
        ids = [v for v, in struct.iter_unpack("<i", file.read_bytes())]
        require(len(ids) == reviewed["generated"], "token count")
        answer, _, meta = decode(req["prefix_ids"] + ids, plan["model_assets"]["qwen"]["stat"]["bytes"])
        parsed = parser.parse_response(answer.decode()) if answer.strip() else None
        accepted = bool(parsed is not None and not parsed.error)
        commands = [c.keystrokes for c in parsed.commands] if accepted else []
        key = (action, lag)
        frontiers[key].add(reviewed["vocabulary_sha256"])
        rows.append(dict(lag=lag, seed=seed, action=action, output_sha256=sha(file), generated=len(ids),
                         natural_stop=reviewed["natural_stop"], reasoning_open=meta["reasoning_open"],
                         visible_bytes=len(answer), accepted=accepted, warning=bool(parsed and parsed.warning),
                         commands=len(commands), reports_task_complete=bool(accepted and parsed.is_task_complete),
                         writes_numpy_fix=any(re.search(r"(?m)^cat\s*>\s*(?:/app/)?fix_numpy\.py\s*<<", c) for c in commands),
                         invokes_numpy_fix=any(re.search(r"(?m)^python3?\s+(?:/app/)?fix_numpy\.py(?:\s|$)", c) for c in commands),
                         command_hashes=[digest(c.encode()) for c in commands],
                         static_source_replay=[replay_literals(c) for c in commands]))
    require(not expected and all(len(scores) == 1 for scores in frontiers.values()), "all arms and matched seed frontiers")
    return dict(scope=plan["label"], plan_sha256=PIN, closure=closure, source_task=inputs["original_scope"],
                source_strong_sha256=inputs["original_strong_sha256"], original_prompt_tokens=len(prompt),
                original_second_draft_at=start, replayed_history_tokens=64, conditional_close_ids=list(SUFFIX),
                original_cache_or_rng_restored=False,
                original_source_commit=record["original_commit"], immediate_replay_sha256=sha(REPORTS / "mini-cython-pyknotid-source-repair-2026-11-21.json"),
                archived_draft_source_replay=recorded_drafts,
                matched_vocabulary_sha256={f"{k[0]}-{k[1]}": next(iter(v)) for k, v in frontiers.items()},
                cases=rows, terminal_commands_executed=0, new_task_receipts=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source_repo", type=Path)
    print(json.dumps(run(cli.parse_args().source_repo), indent=2, allow_nan=False))
