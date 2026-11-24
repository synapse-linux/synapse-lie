# SPDX-License-Identifier: MIT
"""Compare paired native continuations. Only counts and digests leave the audit."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, SUFFIX, archived_tools, read, require, sha
from mini_physical_boundary import physical_turn_evidence

CURRENT = EVIDENCE / "mini-reasoning-close-replay-20261121-r1313"
PREVIOUS = EVIDENCE / "mini-sqlite-continuation-20261121-r1312"
CURRENT_PIN = "c08029412fc42e866879db44046c05835595ca343b63d45d7bc3b37f8a1f57ca"
PREVIOUS_PIN = "1e46e47c8ea5852c28e238c229b273bfac18a1e655364863441584fc88816e7d"
TASKS = {"sqlite": ("sqlite-with-gcov", 8), "nginx": ("nginx-request-logging", 3),
         "cython": ("build-cython-ext", 36)}
ASSETS = EVIDENCE / "mini-native-capture-audit-20261112-r919"
CATALOG = ASSETS / "original-catalog.bin"
DECODER = ASSETS / "token-decode-utf8"
LOOP = ASSETS / "loop-json"


def decode(ids, model_bytes, *, check_loop=False):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        physical = root / "ids.json"
        physical.write_text(json.dumps(ids))
        meta = json.loads(subprocess.check_output(
            [DECODER, CATALOG, str(model_bytes), physical, root / "decoded"], timeout=45))
        answer = (root / "decoded.answer").read_bytes()
        thought = (root / "decoded.thought").read_bytes()
        require((len(ids), len(answer), len(thought)) ==
                (meta["physical_output_tokens"], meta["answer_bytes"], meta["thought_bytes"]), "decode")
        if check_loop:
            thought_tokens = ids.index(SUFFIX[1]) if SUFFIX[1] in ids else len(ids)
            loop = json.loads(subprocess.check_output([LOOP, physical, str(thought_tokens)], timeout=15))
            require(loop["observed_tokens"] == len(ids), "token loop coverage")
            meta["token_loop_episodes"] = loop["episodes"]
        return answer, thought, meta


def original_control(cohort, task, plan, model_bytes, parser):
    name, index = TASKS[task]
    entry, = (r for r in cohort["rows"] if r["task"] == name)
    folder = EVIDENCE / entry["source"]
    stage = folder / folder.name
    proof = read(folder / "collection-verification.json")
    require(proof["inventory_verified"] and proof["external_passed"] and
            sha(stage / "strong-closure.json") == proof["strong_sha256"] and
            sha(stage / "plan.json") == plan["source_original_plan_sha256"][task], "original receipt")
    files = read(stage / "strong-closure.json")["artifact_hashes"]

    def checked(path):
        require(sha(path) == files[str(path.relative_to(stage))], "original input")
        return read(path)

    job, = (r for r in checked(stage / "plan.json")["evaluation"]["jobs"] if r["task"] == name)
    trial, = (stage / "q2/benchmark/jobs" / job["job_name"]).glob("*__*/result.json")
    require(sha(trial) == entry["receipt_sha256"] and
            checked(trial)["verifier_result"]["rewards"] == {"reward": 1.0}, "original task")
    turns = [s for s in checked(trial.parent / "agent/trajectory.json")["steps"] if s["source"] == "agent"]
    baseline_job = checked(stage / "q2" / (name + "-before.json"))["completions"]["last"]["job_id"]
    controls = []
    for i in (index, index - 1, index + 1):
        job_id = baseline_job + i
        def witness(part):
            path, = (stage / "q2/request-witness").glob(f"*-{job_id}.0.{part}.json")
            return checked(path)
        ids = witness("output")
        record = witness("witness")
        require(record["terminal_token"] == 248046 and record["output_tokens"] == len(ids)
                and record["retired"], "original terminal")
        answer, thought, meta = decode(ids, model_bytes)
        projection = physical_turn_evidence(turns[i - 1], answer, thought, parser)
        controls.append(dict(turn=i, answer_bytes=len(answer), commands=projection["native_commands"],
                             reasoning_open=meta["reasoning_open"], rejected=projection["native_parser_rejection"]))
        if i == index:
            require(meta["reasoning_open"] and answer == b"" and projection["native_parser_rejection"],
                    "original empty replay control")
            original_output = ids
            original_prompt = witness("prompt")
            closed_answer, _, closed_meta = decode(ids + list(SUFFIX), model_bytes)
            require(not closed_meta["reasoning_open"] and not closed_answer.strip() and
                    parser.parse_response(closed_answer.decode()).error, "injected whitespace is insufficient")
        elif projection["native_commands"] and not projection["native_parser_rejection"]:
            break
    require(any(r["commands"] for r in controls), "native positive control")
    return (original_prompt, original_output, closed_answer), controls


def audited_stage(folder, pin):
    stage, = folder.glob("collected-*")
    require(sha(stage / "plan.json") == pin, "collected plan")
    proof = read(stage / "strong-closure.json")
    release = read(stage / "release.json")
    external = read(stage / "external-check.json")
    review = read(stage / "independent-review.json")
    require(proof["plan_sha256"] == release["plan_sha256"] == review["plan_sha256"] == pin and
            proof["passed"] and release["passed"] and external["passed"] and review["passed"] and
            release["strong_closure_sha256"] == sha(stage / "strong-closure.json") and
            sha(stage / "release.json") == external["release_sha256"] == external["registry_tail"]["receipt_sha256"]
            and read(stage / "external-check-exit.json")["actual_exit_code"] == 0, "closure")
    require(external["boot_matches"] and external["model_metadata_unchanged"] and all(external["ports_free"].values()),
            "post-release hardware and ports")
    require(len(external["scans"]) == 2 and all(not s["kfd"] and not s["owned_pids"] and
            not any(s["groups"].values()) for s in external["scans"]), "post-release scans")
    require(all(sha(stage / n) == v for n, v in proof["artifact_hashes"].items()), "collection")
    return stage, dict(strong_sha256=sha(stage / "strong-closure.json"), release_sha256=sha(stage / "release.json"),
                       released_at=release["released_at"], hashes=len(proof["artifact_hashes"]),
                       review_sha256=sha(stage / "independent-review.json"), empty_external_scans=2)


def audit(controls_only):
    require(sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d" and
            sha(DECODER) == "2a6fd488b60d204f1a4c80c0ed0ef2f42f24c5870298c424b1961f0accaca34f" and
            sha(LOOP) == "88b4f0bc090152b7e84c8cbe24a3cb4f486889244d83baa34ed8ae7bad66abb2", "original tools")
    require(sha(CURRENT / "window-plan.json") == CURRENT_PIN, "frozen plan")
    plan = read(CURRENT / "window-plan.json")
    model_bytes = plan["model_assets"]["qwen"]["stat"]["bytes"]
    cohort = read(REPORTS / "mini-selected-medium-core19-2026-11-19.json")
    _, _, parser = archived_tools()
    originals, controls = {}, {}
    for task in TASKS:
        originals[task], controls[task] = original_control(cohort, task, plan, model_bytes, parser)
    if controls_only:
        return controls
    rows, receipts = [], {}
    for folder, pin in ((PREVIOUS, PREVIOUS_PIN), (CURRENT, CURRENT_PIN)):
        stage, receipts[pin] = audited_stage(folder, pin)
        require(read(folder / "local-review.json") == read(stage / "independent-review.json"), "local reviewer replay")
        captured = read(stage / "plan.json")
        require(all(captured[k] == plan[k] for k in ("lie_client_sha256", "generation_controls", "original_penalty_argv", "model_assets")),
                "identical capture binary and sampling")
        review = read(stage / "independent-review.json")
        for name, entry, case, proc in zip(captured["runs"], captured["cases"], review["cases"],
                                           read(stage / "capture-session.json")["servers"], strict=True):
            task, arm = (entry["task"], entry["arm"]) if folder == CURRENT else ("sqlite", "free")
            source = stage / entry["file"]
            require(sha(source) == entry["sha256"] and name == proc["name"], "case identity")
            inputs = read(source)
            prompt, original, suffix_visible = originals[task]
            ids = inputs["prefix_ids"]
            expected_prefix = original + (list(SUFFIX) if arm == "close" else [])
            require(inputs["prompt_ids"] == prompt and ids == expected_prefix and inputs["seed"] == case["seed"],
                    "exact original prompt and history")
            require(inputs["context"] == 262144 and inputs["chunk"] == 2048 and inputs["continuation_max_tokens"] == 4096,
                    "original geometry")
            f = stage / "capture" / name / "continuation-output.i32"
            new_ids = [t for t, in struct.iter_unpack("<i", f.read_bytes())]
            require(sha(f) == case["output_sha256"] and len(new_ids) == case["generated"], "captured IDs")
            answer, _, meta = decode(ids + new_ids, model_bytes, check_loop=True)
            injected = suffix_visible if arm == "close" else b""
            require(answer.startswith(injected), "visible channel prefix")
            visible = answer[len(injected):]
            parsed = parser.parse_response(answer.decode())
            complete = case["natural_stop"]
            accepted = complete and bool(visible.strip()) and not parsed.error
            # Parser messages can include private response text. Export only a fixed category.
            error_family = None
            if parsed.error:
                if not visible.strip():
                    error_family = "empty"
                else:
                    error_family = next((label for prefix, label in (
                        ("Invalid JSON", "invalid_json"), ("No valid JSON", "no_json_object"),
                        ("Missing required fields", "missing_fields"), ("Command", "command_schema"),
                    ) if parsed.error.startswith(prefix)), "other")
            vocab = sha(f.parent / "forced-frontier.f32")
            rows.append(dict(task=task, arm=arm, seed=case["seed"], generated=len(new_ids),
                             restored_prompt_tokens=inputs["restore_prompt_tokens"],
                             natural_stop=complete, terminal_id=case["terminal_id"],
                             reasoning_open=meta["reasoning_open"], injected_visible_bytes=len(injected),
                             model_visible_bytes=len(visible), model_visible_nonblank=bool(visible.strip()),
                             parser_accepted=accepted if complete else None,
                             parsed_commands=len(parsed.commands) if accepted else None,
                             error_family=error_family if complete else None,
                             parser_warning=bool(parsed.warning) if accepted else None,
                             task_complete_marker=parsed.is_task_complete if accepted else None,
                             token_loop_episodes=meta["token_loop_episodes"], client_seconds=round(proc["wall_seconds"], 3),
                             initial_vocabulary_sha256=vocab,
                             matches_archived_vocabulary=vocab == plan["original_vocabulary_sha256"][task],
                             output_sha256=case["output_sha256"]))
    pairs = {}
    for task, seeds in (("sqlite", range(42, 46)), ("nginx", range(42, 44)), ("cython", range(42, 44))):
        group = [r for r in rows if r["task"] == task]
        counts = {}
        for arm in ("free", "close"):
            arm_rows = [r for r in group if r["arm"] == arm]
            require(sorted(r["seed"] for r in arm_rows) == list(seeds) and
                    len({r["initial_vocabulary_sha256"] for r in arm_rows}) == 1, "matched seeds and initial scores")
            counts[arm] = dict(accepted=sum(r["parser_accepted"] is True for r in arm_rows),
                               visible=sum(r["model_visible_nonblank"] for r in arm_rows),
                               censored=sum(not r["natural_stop"] for r in arm_rows),
                               with_commands=sum(bool(r["parsed_commands"]) for r in arm_rows), cases=len(arm_rows))
        require(len({r["restored_prompt_tokens"] for r in group}) == 1, "identical KV restoration")
        pairs[task] = counts
    return dict(plan_sha256=CURRENT_PIN, sqlite_controls_plan_sha256=PREVIOUS_PIN, forced_suffix_ids=list(SUFFIX),
                original_controls=controls, pairs=pairs, cases=rows, receipts=receipts,
                original_tasks_passed=len(originals), decoder_sha256=sha(DECODER), tokenizer_catalog_sha256=sha(CATALOG),
                loop_checker_sha256=sha(LOOP), parser_sha256="ba7eeaeb28e2f72ecdc5850617c77cc571692c68698306637cc2cfed41130688",
                new_scored_tasks=0, generated_commands_executed=False, default_changed=False,
                original_rng_state_available=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--controls-only", action="store_true")
    args = cli.parse_args()
    print(json.dumps(audit(args.controls_only), indent=2))
