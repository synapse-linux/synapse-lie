#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Summarize retained C2 observations; no model execution or parity promotion."""

import csv
import hashlib
import json
import os
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
EVIDENCE = ROOT / "evidence"
CAMPAIGNS = {
    "sdk": "collective-sampling-alignment-sdk-r1",
    "native": "collective-sampling-alignment-c2-model-r1",
    "original": "collective-original-c2-r1",
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def event(records, name):
    found = [r for r in records if r["event"] == name]
    assert len(found) == 1, (name, len(found))
    return found[0]


def measure(requests, generation_ns):
    assert len(requests) == 2
    for r in requests:
        assert r["prompt_tokens"] == 8192 and r["outputs"] == 256
        assert len(r["ids"]) == len(r["token_ns"]) == 256
        assert all(a < b for a, b in zip(r["token_ns"], r["token_ns"][1:]))
    start = max(r["token_ns"][0] for r in requests)
    end = min(r["token_ns"][-1] for r in requests)
    assert end > start
    counts = [sum(start < t <= end for t in r["token_ns"]) for r in requests]
    return {
        "common_active_decode": {
            "start_ns": start,
            "end_ns": end,
            "duration_ns": end - start,
            "outputs_after_start_through_end": counts,
            "aggregate_tps": sum(counts) * 1e9 / (end - start),
        },
        "cumulative_prefill_to_last_first_output_tps": 16384 * 1e9 / start,
        "whole_generation_ns": generation_ns,
        "whole_generation_output_tps": 512 * 1e9 / generation_ns,
        "requests": [
            {
                "request": r["request"],
                "first_output_ns": r["token_ns"][0],
                "last_output_ns": r["token_ns"][-1],
                "prompt_to_first_output_tps": 8192 * 1e9 / r["token_ns"][0],
                "inter_output_tps": 255 * 1e9 / (r["token_ns"][-1] - r["token_ns"][0]),
                "output_ids_sha256": hashlib.sha256(
                    json.dumps(r["ids"], separators=(",", ":")).encode()
                ).hexdigest(),
            }
            for r in requests
        ],
    }


def main():
    collected = {name: EVIDENCE / path / "collected" for name, path in CAMPAIGNS.items()}
    results = {name: read(path / "result.json") for name, path in collected.items()}
    statuses = {name: read(path / "status.json") for name, path in collected.items()}
    for name in CAMPAIGNS:
        result, status = results[name], statuses[name]
        assert result["exit_code"] == 0 and not result["errors"]
        assert all(arm["exit_code"] == 0 for arm in result["arms"])
        assert not status["supervisor"]["same_identity"]
        assert all(not p["same_identity"] for p in status["owned_processes"])
        assert status["container_inspect_exit"] == 1
        assert "no such object" in status["container_inspect_stderr"].lower()
        assert status["lease_observed_free"] and not status["gpu_clients"].strip()
        assert result["reference_stopped"] and result["reference_configuration_preserved"]
        assert result["sources_preserved"]
        for command in ["launch", "collect"]:
            assert (EVIDENCE / CAMPAIGNS[name] / (command + ".exit")).read_text().strip() == "0"

    prep = read(EVIDENCE / CAMPAIGNS["sdk"] / "preparation.json")
    build = read(collected["sdk"] / "build/summary.json")
    assert prep["checkpoint"] == "3f24279176bd297cee365c95425c63043721c8b1"
    assert prep["files"] == 321
    assert build["exit_code"] == 0 and build["compiled_c17_units"] == 8
    assert build["numerical_units_recompiled"] == 0
    assert len(build["retained_archives"]) == 101
    assert build["retained_project_dependencies"] == 254
    assert len(read(collected["sdk"] / "artifacts.json")) == 107

    native_path = collected["native"] / "native.jsonl"
    original_path = collected["original"] / "original.jsonl"
    native, original = rows(native_path), rows(original_path)
    plan, run = event(native, "plan"), event(native, "run")
    loaded, trial = event(original, "loaded"), event(original, "trial")
    requests = {
        "native": sorted((r for r in native if r["event"] == "request"), key=lambda r: r["request"]),
        "original": sorted(trial["requests"], key=lambda r: r["request"]),
    }
    assert run["status"] == 0 and run["mode"] == "ar"
    assert event(native, "complete")["exit_code"] == event(original, "complete")["exit_code"] == 0
    assert trial["concurrency"] == plan["concurrency"] == 2 and trial["draft"] is False
    assert plan["context"] == loaded["context"] == 262144
    assert plan["cache_physical_positions"] == loaded["cache_slots"] == 262151
    assert plan["collective_slots"] == loaded["slots"] == 5 and loaded["depth"] == 6
    assert plan["chunk"] == loaded["prefill_rows"] == 2048
    assert plan["kv_bits"] == 8 and loaded["kv"] == "int8"
    for field in ["temperature", "top_k", "top_p", "seed", "ignore_eos"]:
        assert run[field] == trial[field] == results["native"][field] == results["original"][field]
    assert run["temperature"] == 0
    for field in ["prefill_schedule", "prefetch_schedule", "sampling_position", "decode_share"]:
        assert plan[field] == run[field]
    assert run["mixed_layers"] == 192 and run["collective_rounds"] == 263
    assert run["moe_launches"] == 12624
    assert not run["admission"]["waits"] and not run["admission"]["ends"]
    for name in ["native", "original"]:
        assert results[name]["binary_preserved"] and results[name]["model_metadata_preserved"]
        assert results[name]["output_sha256"] == digest(collected[name] / (name + ".jsonl"))
        assert results[name]["prompt_sha256"] == digest(collected[name] / "prompt.tokens")
    assert (collected["native"] / "prompt.tokens").read_bytes() == (collected["original"] / "prompt.tokens").read_bytes()
    prompt = [int(x) for x in (collected["native"] / "prompt.tokens").read_text().split()]
    assert event(native, "input")["ids"] == prompt and len(prompt) == 8192
    assert read(collected["native"] / "model-metadata.json") == read(collected["original"] / "model-metadata.json")
    assert all(a["request"] == b["request"] and a["ids"] == b["ids"] for a, b in zip(requests["native"], requests["original"]))

    workers = event(native, "ple_gather_workers")
    c1_path = EVIDENCE / "collective-sampling-model-r1/collected/native.jsonl"
    assert workers == event(rows(c1_path), "ple_gather_workers")
    assert workers["started"] == workers["maximum"] == 16
    assert workers["direct_workers"] == workers["future_workers"] == 1

    measured = {
        "native": measure(requests["native"], run["generation_ns"]),
        "original": measure(requests["original"], trial["wall_ns"]),
    }
    metrics = [
        ("common_active_decode_aggregate_tps", measured["native"]["common_active_decode"]["aggregate_tps"], measured["original"]["common_active_decode"]["aggregate_tps"]),
        ("cumulative_prefill_to_last_first_output_tps", measured["native"]["cumulative_prefill_to_last_first_output_tps"], measured["original"]["cumulative_prefill_to_last_first_output_tps"]),
        ("whole_generation_output_tps", measured["native"]["whole_generation_output_tps"], measured["original"]["whole_generation_output_tps"]),
    ]
    changes = {name: 100 * (n / o - 1) for name, n, o in metrics}
    comparison = {
        "scope": "Single native3f242 and unchanged original TensorFold v0.6.1 C2 observations; identical greedy outputs, differing startup/cache histories",
        "prompt_tokens_per_request": 8192,
        "output_tokens_per_request": 256,
        "concurrency": 2,
        "logical_context": 262144,
        "physical_context": 262151,
        "common_interval_definition": "start=max(first output timestamps), end=min(last output timestamps); sum counts(start < token_ns <= end)/(end-start)",
        "common_interval_scope": "Excludes prefill and final solo tail; original sequential callback and native cohort timestamps retain actual boundary counts",
        "prefill_definition": "16384 prompt tokens/max(first output timestamps), measured from common generation clock through sampling",
        "whole_generation_definition": "512 output tokens/generation wall time, including both prefills and final solo tail, excluding loading/startup",
        "request_order": "Original request1 reaches first output first; native request0 does. Per-request IDs match; first/second join roles differ.",
        "output_ids_equal": True,
        "compared_outputs": 512,
        "cases": measured,
        "native_vs_original_changes_percent": changes,
        "native_worker_observations": {
            "gather_pool_started": 16,
            "gather_pool_maximum": 16,
            "direct_io_workers": 1,
            "future_io_workers": 1,
            "equal_retained_native_c1": True,
            "compute_queue": plan["compute_queue"],
            "inference_owner_count_from_core_contract": 1,
            "raw_plan_io_workers_field_scope": "Direct I/O queue; CLI --io-workers16 configures the separate gather pool",
        },
        "native_submission_counters": {k: run[k] for k in ["collective_rounds", "mixed_layers", "moe_launches"]},
        "native_admission": run["admission"],
        "native_ple_read_ahead": event(native, "ple_read_ahead"),
        "native_memory": event(native, "native_memory"),
        "original_source": {k: loaded[k] for k in ["source_pin", "recipe_pin", "source_version", "patches", "profile_id", "profile_environment"]},
        "startup_limit": "Original constructor retains synthetic MTP warm/cut; native has no equivalent startup. Both measured requests use draft=False/AR, with no user-request warmups.",
        "algorithmic_parity_accepted": False,
        "performance_parity_accepted": False,
        "repeatability_accepted": False,
        "reactive_speedup_accepted": False,
        "full_state_logit_parity_accepted": False,
        "stochastic_sampling_accepted": False,
    }
    bound_files = []
    for name, campaign in CAMPAIGNS.items():
        root = EVIDENCE / campaign
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name not in ["source.tar.gz", "collected.tar.gz"] and path.suffix not in [".png", ".svg"] and not {"report-native", "plot-cache"}.intersection(path.parts):
                bound_files.append({"path": str(path.relative_to(ROOT)), "sha256": digest(path)})
    receipt = {
        "scope": "Source-bound SDK, original-weight native C2 and unchanged original C2; no full parity/performance acceptance",
        "native_source_commit": prep["checkpoint"],
        "source_capsule": results["sdk"]["source_capsule"],
        "source_file_count": prep["files"],
        "source_archive_sha256": prep["source_archive_sha256"],
        "native_binary_sha256": build["binary_sha256"],
        "original_binary_note": "Controller binary_sha256 binds the preserved native SDK; original arm executes python3 and the captured driver/source pins, not that C binary",
        "sdk": {"exit_code": 0, "compiled_c17_units": 8, "numerical_units_recompiled": 0, "retained_archives": 101, "retained_project_dependencies": 254, "artifacts": 107},
        "campaigns": {name: {"path": str(collected[name].relative_to(ROOT)), "controller_result": results[name], "closure_snapshot": statuses[name]} for name in CAMPAIGNS},
        "model_metadata": read(collected["native"] / "model-metadata.json"),
        "bound_local_files": bound_files,
        "comparison": comparison,
        "prior_failure": {"source_commit": "305bdfa1", "model_exit_code": 3, "receipt": "../collective-sampling-alignment/verification.json", "retained": True, "throughput_accepted": False},
        "closure_limit": "Recorded independent collection snapshots, not standing admission or current remote host state",
    }
    (OUT / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    (OUT / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    with (OUT / "observations.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["metric", "native_3f242", "original_v061", "native_change_percent", "trials_per_arm", "prompt_tokens_per_request", "output_tokens_per_request", "concurrency"])
        for name, n, o in metrics:
            writer.writerow([name, n, o, changes[name], 1, 8192, 256, 2])

    os.environ.setdefault("MPLCONFIGDIR", str(EVIDENCE / CAMPAIGNS["native"] / "plot-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    titles = ["Decode: common C2 interval", "Prefill: through both first outputs", "Whole generation: includes prefill"]
    for ax, (name, n, o), title in zip(axes, metrics, titles):
        bars = ax.bar(["Original v0.6.1", "LIE C17 3f242"], [o, n], color=["#63768d", "#127c72"])
        ax.bar_label(bars, labels=[f"{o:,.2f}", f"{n:,.2f}"], padding=4)
        ax.set_ylim(0, max(n, o) * 1.18)
        ax.set_ylabel("token/s")
        ax.set_title(f"{title}\nLIE change {changes[name]:+.2f}%", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Observed C2 on DGX Spark: 8,192 input + 256 output tokens per request; AR, KV8", fontsize=12)
    fig.text(0.5, 0.025, "512/512 output IDs match. One trial per arm; startup/cache histories differ. Full parity and reactive causation remain open.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    for extension in ["svg", "png"]:
        fig.savefig(OUT / ("observations." + extension), dpi=150)
    svg = OUT / "observations.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    print(json.dumps({"outputs_matched": 512, "metrics": metrics, "changes_percent": changes, "worker_pool_unchanged_from_c1": True, "closures_verified": list(CAMPAIGNS)}, indent=2))


if __name__ == "__main__":
    main()
