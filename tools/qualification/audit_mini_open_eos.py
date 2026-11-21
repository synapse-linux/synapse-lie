# SPDX-License-Identifier: MIT
"""Measure a recovery policy's exposure on retired original requests."""
import argparse
import json
from pathlib import Path
import subprocess

from audit_mini_close_replays import CATALOG, DECODER, decode
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, archived_tools, read, require, sha
from audit_mini_history_shapes import joined_scope
from mini_parser_evidence import response_evidence
from mini_physical_boundary import physical_turn_evidence


def audit(scope, replay, parser):
    name = scope["scope"]
    size, checked, turns, unjoined = joined_scope(name, scope["strong_sha256"])
    q = EVIDENCE / name / name / "q2"
    native = {job: (task, turn, step) for task, turn, step, job, _, _ in turns}
    requests = set(native) | set(unjoined)
    rows, files = [], []
    ready_count = 0
    for path in sorted((q / "request-witness").glob("*.0.witness.json")):
        w = checked(path)
        if w["job_id"] not in requests:
            continue
        require(w["retired"] and w["physical_ids_complete"], "unretired request")
        if w["finish"] != 1 or w["terminal_token"] != 248046 or w["output_token_limit"] - w["output_tokens"] <= 3:
            continue
        ready_count += 1
        ids = path.with_name(path.name.replace(".witness.json", ".output.json"))
        require(len(checked(ids)) == w["output_tokens"], "incomplete output")
        rows.append(w)
        files.append(ids)
    def replay_flags(mode):
        return subprocess.check_output([replay, CATALOG, str(size), mode, *files], text=True).splitlines()
    opened = replay_flags("--open-at-terminal")
    drafted = replay_flags("--terminal-boundary")
    hits = []
    for w, path, eligible, draft in zip(rows, files, opened, drafted, strict=True):
        require(eligible in ("0", "1") and draft in ("0", "1") and draft <= eligible, "policy decisions")
        if eligible == "0":
            continue
        require(w["job_id"] in native, "trigger on unjoined physical job")
        task, turn, step = native[w["job_id"]]
        answer, thought, _ = decode(checked(path), size)
        facts = physical_turn_evidence(step, answer, thought, parser)
        hits.append(dict(task=task, turn=turn, job=w["job_id"], prompt=w["prompt_tokens"], cached=w["cached_tokens"],
                         tokens=w["output_tokens"], reasoning_tokens=w["reasoning_tokens"], visible_bytes=len(answer),
                         native_parser=facts["parser_error_category"] or "accepted", draft_only_hit=draft=="1",
                         decode_seconds=w["decode_ns"]/1e9, output_ids_sha256=sha(path)))
    recovered_jobs = {r["job"] for r in hits}
    missed = []
    for task, turn, step, job, witness, path in turns:
        if job in recovered_jobs or response_evidence(step, parser)["parser_error_category"] != "EMPTY_FINAL":
            continue
        ids = checked(path.with_name(path.name.replace(".witness.json", ".output.json")))
        answer, thought, _ = decode(ids, size)
        facts = physical_turn_evidence(step, answer, thought, parser)
        require(facts["parser_error_category"] == "EMPTY_FINAL", "native empty reply")
        missed.append(dict(task=task, turn=turn, job=job, sampled_tokens=len(ids), visible_bytes=len(answer),
                           reasoning_tokens=witness["reasoning_tokens"], finish=witness["finish"],
                           stop_id=witness["terminal_token"], room=witness["output_token_limit"]-len(ids),
                           separator_seen=248069 in ids))
    return dict(scope=name, strong_sha256=scope["strong_sha256"], physical_requests=len(requests),
                matched_native_turns=len(native), unjoined_jobs=unjoined, stop_and_room=ready_count, hits=hits, other_empty_replies=missed)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("replay", type=Path)
    binary = cli.parse_args().replay.resolve()
    require(sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d"
            and sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f", "tokenizer")
    scopes = read(REPORTS / "mini-object-grammar-stock-suites-2026-11-21.json")["suites"]
    parser = archived_tools()[2]
    return dict(replay_sha256=sha(binary), scopes=[audit(s, binary, parser) for s in scopes],
                scored_tasks=0, commands_executed=0, original_task_scores_changed=False)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
