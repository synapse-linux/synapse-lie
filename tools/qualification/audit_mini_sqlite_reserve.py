# SPDX-License-Identifier: MIT
"""Compare deterministic application probes separately from original unseeded SQLite tasks."""
import argparse
import json
from pathlib import Path

from audit_mini_close_replays import CATALOG, DECODER, decode
from audit_mini_early_reasoning_budget import SUFFIX, archived_tools, read, require, sha
from audit_mini_sqlite_original import inspect


def application_and_task(folder, reserve):
    stage = folder / folder.name
    proof = read(folder / "collection-verification.json")
    require(proof["inventory_verified"] and sha(stage / "strong-closure.json") == proof["strong_sha256"],
            "release inventory")
    inventory = read(stage / "strong-closure.json")["artifact_hashes"]

    def checked(path):
        require(sha(path) == inventory[str(path.relative_to(stage))], path.name)
        return read(path)

    plan = checked(stage / "plan.json")
    require(sha(stage / "plan.json") == proof["plan_sha256"] and
            plan["evaluation"]["selected_tasks"] == ["sqlite-with-gcov"], "plan identity")
    args = list(plan["server_arguments"])
    flag = "--reasoning-answer-reserve"
    require(args.count(flag) == int(bool(reserve)), "reserve presence")
    if reserve:
        pos = args.index(flag)
        require(int(args[pos + 1]) == reserve, "reserve value")
        del args[pos:pos + 2]
    # Only the model alias and run-specific evidence directories vary by scope.
    for option in ("--model-id", "--debug-request-dir", "--debug-sampling-dir"):
        pos = args.index(option) + 1
        require(folder.name in args[pos], option)
        args[pos] = args[pos].replace(folder.name, "{scope}")
    q = stage / "q2"
    config = dict(plan["admission_request"])
    del config["model"]
    require(config["max_tokens"] == 512 and config["seed"] == 42, "seeded application scope")
    limits = []
    for name in ("admission-before", "admission-after", "sqlite-with-gcov-before", "sqlite-with-gcov-after"):
        stats = checked(q / (name + ".json"))["completions"]
        if stats["last"] is None:
            require(name == "admission-before" and stats["retired_jobs"] == 0, "empty completion record")
            limits.append(0)
        else:
            limits.append(stats["last"]["job_id"])
    lo, first, start, end = limits
    require(first == lo + 1 and start == first + plan["admission_cache_reuse_steps"], "probe count")
    wfiles = {}
    for path in (q / "request-witness").glob("*.0.witness.json"):
        record = checked(path)
        job = record["job_id"]
        require(job not in wfiles and record["retired"] and record["physical_ids_complete"], "physical capture")
        wfiles[job] = (path, record)
    require(sorted(k for k in wfiles if lo < k <= end) == list(range(lo + 1, end + 1)), "missing request")
    rows = []
    task_forced = []
    for job in range(first, end + 1):
        path, record = wfiles[job]
        require(record["reasoning_token_limit"] == (record["output_token_limit"] - reserve if reserve else 0),
                "effective per-request cap")
        forced = record["forced_reasoning_tokens"]
        if job > start:
            if forced:
                task_forced.append(job)
            continue
        require(record["output_token_limit"] == config["max_tokens"], "unscored output cap")
        out = checked(path.with_name(path.name.replace("witness", "output")))
        prompt = checked(path.with_name(path.name.replace("witness", "prompt")))
        require(len(out) == record["output_tokens"] and len(prompt) == record["prompt_tokens"], "physical counts")
        answer, thought, _ = decode(out, plan["model_assets"]["qwen"]["stat"]["bytes"])
        offset = None
        if forced:
            offset = record["reasoning_token_limit"] - len(SUFFIX)
            require(forced == len(SUFFIX) and tuple(out[offset:offset + len(SUFFIX)]) == SUFFIX,
                    "observed complete forced model suffix")
        if job == first:
            reply = checked(q / "admission-response.json")
            msg = reply["choices"][0]["message"]
            require(msg.get("content", "").encode() == answer and
                    msg.get("reasoning_content", "").encode() == thought and
                    reply["usage"]["completion_tokens"] == len(out), "first HTTP reply against physical bytes")
            reference = (prompt, out)
        rows.append(dict(job=job, cached_tokens=record["cached_tokens"],
                         limit=record["output_token_limit"], reasoning_cap=record["reasoning_token_limit"],
                         forced=forced, forced_offset=offset, generated=len(out),
                         reasoning_tokens=record["reasoning_tokens"], answer_bytes=len(answer),
                         decode_seconds=record["decode_ns"]/1e9, finish=record["finish"]))
    reader, _, parser = archived_tools()
    scored = inspect(folder, reader, parser)
    require(scored["model_requests"] == end - start, "scored/physical request census")
    matched_settings = (config, args, plan["model_assets"]["qwen"])
    trial = dict(unscored_application_requests=rows, scored=scored,
                 scored_requests_with_forced_tokens=task_forced)
    return matched_settings, reference, trial


def run(control, candidate, reserve):
    require(reserve > 0, "candidate reserve")
    require(sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f"
            and sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d",
            "physical decoder and tokenizer catalog")
    settings, (prompt, baseline_ids), prior = application_and_task(control, 0)
    other_settings, (new_prompt, candidate_ids), current = application_and_task(candidate, reserve)
    require(settings == other_settings and prompt == new_prompt,
            "matched server options, model, first application request and physical prompt")
    for key in ("task_checksum", "source_archive_sha256", "parser_sha256", "requested_effort",
                "mtp", "object_guard", "loop_policy", "dry_history_tokens"):
        require(prior["scored"][key] == current["scored"][key], "scored settings: " + key)
    pairs = zip(baseline_ids, candidate_ids)
    common = next((i for i, (a, b) in enumerate(pairs) if a != b), min(len(baseline_ids), len(candidate_ids)))
    return dict(answer_reserve=reserve, shared_first_prompt_tokens=len(prompt),
                first_probe_common_output_tokens=common, first_probe_seed=settings[0]["seed"],
                later_probes_use_each_servers_own_history=True,
                original_task_per_arm=1, original_task_seed_unspecified=True, control=prior, candidate=current)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("control", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--reserve", type=int, required=True)
    a = cli.parse_args()
    print(json.dumps(run(a.control.resolve(), a.candidate.resolve(), a.reserve), indent=2, allow_nan=False))
