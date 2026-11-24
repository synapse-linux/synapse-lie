# SPDX-License-Identifier: MIT
"""Replay the selected sampler on original-weight Qwen capture rows."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from audit_mini_close_replays import CATALOG, TASKS, audited_stage, original_control
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, ROOT, archived_tools, read, require, sha

CAPTURE = EVIDENCE / "mini-history-cold-continuation-20261121-r1314"
PLAN = "f0b977e49a30a3f82bf18a6eb248e541962c18e2344762a93aa802c5da668549"
BUILD = ROOT / "build/mini-terminal-draft-server-r1351"
PROVIDER = EVIDENCE / "mini-reasoning-object-20261121-r1331"
VARIANT = ROOT / "build/mini-reasoning-text-sampling-OFF/variant"


def build(output):
    # Resolve the same C17 grammar composition member used by the candidate ELF.
    # The transitional provider archive also contains an older copy.
    subprocess.run([
        "c++", "-Wall", "-Wextra", "-Werror", "-O2", "-std=c++20",
        "-DLIE_C17_SAMPLING=1", "-DLIE_QWEN_Q2_OPTIMIZED=1",
        "-I" + str(PROVIDER / "include"), "-I" + str(VARIANT),
        "-Iinclude", "-Iadapters", "-I.deps/gufo-f783fedb",
        "tools/qualification/mini-reasoning-frontier.cpp", "-Wl,-u,lie_composition_description_init",
        "-Wl,--start-group", *sorted(BUILD.glob("liblie*.a")), PROVIDER / "libgufo_core.a",
        "-Wl,--end-group", "-licuuc", "-licui18n", "-lcrypto", "-ljson-c", "-o", output,
    ], cwd=ROOT, check=True, timeout=120)


def breaker_ids():
    require(sha(CATALOG) == "2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d",
            "original model vocabulary")
    breakers = EVIDENCE / "mini-cython-cold-ram-current-20261115-r1169/compiled-breakers.bin"
    require(sha(breakers) == "67be573db39c85b74705d8cc72cf16f1fcbbbd75cc4f0eee02063a0039adcd3c",
            "compiled DRY sequences")
    records = list(struct.iter_unpack("<II", breakers.read_bytes()))
    require(len(records) == 1714 and all(tail_count == 0 for _, tail_count in records),
            "single-token compiled breakers")
    return [head for head, _ in records]


def first_draw(probe, model_bytes, scores, heads, prompt, prefix, *options):
    stdin = "".join(" ".join(map(str, [len(ids), *ids])) + "\n" for ids in (heads, prompt, prefix))
    result = subprocess.check_output([probe, CATALOG, str(model_bytes), scores, *options],
                                     input=stdin, text=True, timeout=60)
    return result.split()


def audit(probe):
    stage, receipt = audited_stage(CAPTURE, PLAN)
    plan = read(stage / "plan.json")
    comparison = read(REPORTS / "mini-history-cold-continuation-2026-11-21.json")
    require(comparison["plan_sha256"] == PLAN and comparison["receipts"] == receipt,
            "reference sampler measurement")
    heads = breaker_ids()
    model_bytes = plan["model_assets"]["qwen"]["stat"]["bytes"]
    cohort = read(REPORTS / "mini-selected-medium-core19-2026-11-19.json")
    _, _, parser = archived_tools()
    rows = []
    for task, (name, turn) in TASKS.items():
        run = task + "-preserve-42"
        original, _ = original_control(cohort, task, plan, model_bytes, parser)
        prompt, prefix, _ = original
        case = read(stage / (run + ".case.json"))
        require(case["prompt_ids"] == prompt and case["prefix_ids"] == prefix and case["seed"] == 42,
                "original physical prompt and reasoning")
        directory = stage / "capture" / run
        capture = read(directory / "capture.json")
        scores = directory / "forced-frontier.f32"
        archived, = (r for r in comparison["cases"] if r["task"] == task and r["arm"] == "preserve")
        require(sha(scores) == archived["logit_sha256"] and
                capture["generation_controls"] == plan["generation_controls"] == comparison["settings"],
                "matched input and sampling controls")
        mass, count, first_off, first_on, stop_seed, replacement = first_draw(
            probe, model_bytes, scores, heads, prompt, prefix)
        observed = (directory / "continuation-output.i32").read_bytes()
        first_gpu = struct.unpack_from("<i", observed)[0] if observed else capture["continuation_terminal_token"]
        require(int(first_off) == first_gpu and float(mass) == archived["end_turn_probability"],
                "archived first GPU draw and independently reconstructed probability")
        rows.append(dict(task=name, turn=turn, reasoning_tokens=len(prefix), vocabulary_sha256=sha(scores),
                         stop_probability_off=float(mass), stop_probability_on=0, allowed_after_nucleus=int(count),
                         first_id_gpu_seed42=first_gpu, first_id_guarded_cpu_seed42=int(first_on),
                         baseline_stop_rng_state=int(stop_seed), replacement_id_same_rng=int(replacement),
                         synthetic_MTP_stop_proposals_rejected=2))
    return dict(capture_plan_sha256=PLAN, receipts=receipt, cases=rows,
                check="Each guarded distribution exactly matches masking both terminal logits before selection. "
                      "Each injected MTP stop is rejected and its deferred replacement consumes no extra draw.",
                original_trial_rng_recovered=False, new_model_generations=0, new_scored_tasks=0)


def audit_headless(probe):
    heads = breaker_ids()
    controls = dict(temperature=1, top_k=20, top_p=0.95, frequency_penalty=0, presence_penalty=0,
                    repeat_penalty=1, repeat_last_n=64, dry_multiplier=1, dry_base=1.75,
                    dry_allowed_length=8, dry_penalty_last_n=64, dry_sequence_breakers=[":", "*", '"'])
    sources = [
        ("mini-headless-paired-stop-20261119-r1245", "mini-headless-paired-stop-r1245-2026-11-19.json"),
        ("mini-headless-fresh-reference-20261115-r1110", "mini-headless-fresh-reference-r1110-2026-11-15.json"),
    ]
    rows = []
    for folder, report in sources:
        stage, = (EVIDENCE / folder).glob("collected-*")
        ref = read(REPORTS / report)
        pins = ref.get("receipts", ref)
        for filename, key in [("plan", "plan_sha256"), ("strong-closure", "strong_sha256"),
                              ("release", "release_sha256")]:
            require(sha(stage / (filename + ".json")) == pins[key], filename)
        inventory = read(stage / "strong-closure.json")["artifact_hashes"]
        plan = read(stage / "plan.json")
        if "cases" in plan:
            cases = [("lie-" + c["category"], c["file"]) for c in plan["cases"]]
        else:
            cases = [(name, name + ".case.json") for name in ("earlier", "terminal")]
        for name, filename in cases:
            casefile = stage / filename
            directory = stage / "capture" / name
            manifest = directory / "capture.json"
            scores = directory / "forced-frontier.f32"
            for path in (casefile, manifest, scores):
                require(sha(path) == inventory[str(path.relative_to(stage))], path.name)
            capture = read(manifest)
            event = capture["arms"][0]["events"][0]
            case = read(casefile)
            prompt, prefix = case["prompt_ids"], case["prefix_ids"]
            require(capture["generation_controls"] == controls and event["rng_before"] == 42
                    and not event["deferred"], "archived sampling controls")
            require(sha(scores) == sha(directory / event["logits"]), "archived sampler row")
            history = (directory / event["history"]).read_bytes()
            require(struct.unpack("<64I", history) == tuple((prompt + prefix)[-64:]), "penalty history")
            mass, count, off, on, _, _, selected_probability = first_draw(
                probe, plan["model_assets"]["qwen"]["stat"]["bytes"], scores, heads, prompt, prefix,
                "--object-dry8")
            require(int(off) == event["token"], "original reconstructed GPU decision")
            rows.append(dict(scope=folder, frontier=name, prompt=len(prompt), generated_prefix=len(prefix),
                             target_sha256=sha(scores), gpu_baseline_draw=int(off), baseline_stop_probability=float(mass),
                             guarded_draw=int(on), guarded_draw_probability=float(selected_probability),
                             guarded_support_after_sampling=int(count), guarded_stop_probability=0,
                             forbidden_MTP_stop_proposals_rejected=2))
    return dict(rows=rows, original_trial_rng_recovered=False, new_model_generations=0, new_scored_tasks=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Check JSON-object sampling at DRY length eight")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        executable = Path(tmp) / "frontier"
        build(executable)
        report = audit_headless(executable) if args.headless else audit(executable)
        print(json.dumps(report, indent=2, allow_nan=False))
