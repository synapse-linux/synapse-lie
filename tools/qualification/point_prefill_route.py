#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the exact original Point binaries and their PP2048 device traces."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

RUNS = {
    "october": ("g01-point-route-old-20261218-r2",
                "63908364f49aebed49d5742453650684790b7a95d588d78f532ac3c0bd4ef229",
                "g01-point-october-replay-20261218-r1", "WmmaCausalAttentionKernel"),
    "integrated": ("g01-point-route-new-20261218-r1",
                   "75a40bdf02b0052ec740eed96119839738e5d5a37915a0466053181bc7e22197",
                   "g01-point-integrated-20261218-r1", "AttentionPointDenseFullTiles"),
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verified_run(evidence, label):
    root = evidence / label
    remote = root / "remote"
    plan = read(remote / "manifest.json")
    receipt = read(remote / "release.json")
    strong = read(remote / "strong.json")
    result = read(remote / "result.json")
    post = read(root / "post-check.log")
    require(plan["label"] == receipt["label"] == strong["label"] == label
            and receipt["strong"] == digest(remote / "strong.json")
            and post["release"] == digest(remote / "release.json")
            and not receipt["future_grant"], "wrong receipt")
    require(strong["kfd_scans"] == [[], []] and len(set(post["scans"])) == 2
            and all(post[key] for key in ("owned_gone", "original_lock_reacquired",
                                           "unchanged", "kfd_empty"))
            and all(strong[key] for key in ("passed", "unchanged", "container_retired"))
            and result["exit_code"] == result["child_exit_code"] == 0
            and not result["cleanup_failures"], "unverified retirement")
    require(all(Path(name).name == name and digest(remote / name) == want
                for name, want in strong["files"].items())
            and result["manifest_sha256"] == digest(remote / "manifest.json"),
            "receipt file mismatch")
    return remote, plan, result, dict(plan_sha256=result["manifest_sha256"],
        release_sha256=post["release"], strong_sha256=receipt["strong"], released=receipt["at"],
        files=len(strong["files"]))


def workload(remote, warmups):
    rows = [json.loads(line) for line in (remote / "measurements.jsonl").read_text().splitlines()]
    identity, = [row for row in rows if row["event"] == "identity"]
    first = next(row for row in rows if row["event"] == "input" and row["users"] == 1)
    sample = next(row for row in rows if row["event"] == "sample" and row["users"] == 1)
    require(not identity["synthetic"] and identity["suite"] == "multi"
            and identity["mode"] == "ar" and identity["prefill_chunk"] == 2048
            and identity["warmups"] == warmups
            and first["context_capacity"] == 4096 and first["prompt_tokens"] == 2048
            and sample["finite_frontiers"] and len(sample["output_ids"]) == sample["output_tokens"]
            and rows[-1]["event"] == "complete" and rows[-1]["exit_code"] == 0,
            "invalid workload")
    return first, sample


def report(evidence):
    traces = {}
    common = None
    for arm, (run, pin, baseline, family) in RUNS.items():
        root, plan, result, record = verified_run(evidence, run)
        original_root, original, _, _ = verified_run(evidence, baseline)
        binary = "runtime/bin/synapse-lie-bench"
        require(record["plan_sha256"] == pin and plan["artifacts"] == original["artifacts"]
                and result["bench_command"] == plan["command"]
                and result["models_before"] == result["models_after"] == plan["model_stat"]
                and plan["image"] == original["image"] and plan["model_stat"] == original["model_stat"],
                "binary, image or model mismatch")
        command, = [entry["argv"] for entry in result["commands"]
                    if entry["argv"][:2] == ["docker", "create"]]
        require(command[command.index("--entrypoint")+1:] ==
                [plan["profile"][0], plan["image"], *plan["profile"][1:], *plan["command"]],
                "unexpected profiler command")
        first, sample = workload(root, 0)
        old_first, old_sample = workload(original_root, 1)
        require(first["physical_ids"] == old_first["physical_ids"]
                and first["physical_ids_sha256"] == old_first["physical_ids_sha256"]
                and sample["output_ids"] == old_sample["output_ids"][:1]
                and sample["prefill_logits_sha256"] == old_sample["prefill_logits_sha256"],
                "prefill logits or prompt drift within arm")
        identity = (first["physical_ids"], plan["image"], plan["model_stat"])
        require(common is None or identity == common, "unmatched Point arms")
        common = identity
        name = result["trace_file"]
        counts, times = Counter(), Counter()
        with (root / name).open(newline="") as source:
            for row in csv.DictReader(source):
                dt = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
                require(dt > 0 and row["Kernel_Name"], "invalid dispatch duration")
                counts[row["Kernel_Name"]] += 1
                times[row["Kernel_Name"]] += dt
        selected, = (kernel for kernel in counts if family in kernel)
        require(counts[selected] == 12 and not any(
            name in k for k in counts for name in
            {entry[-1] for entry in RUNS.values()} - {family}), "unexpected attention dispatch")
        traces[arm] = dict(window=record, source=plan["source_commit"],
            binary_sha256=plan["artifacts"][binary], trace_sha256=digest(root / name),
            input_sha256=first["physical_ids_sha256"], output_ids=sample["output_ids"],
            prefill_logits_sha256=sample["prefill_logits_sha256"], prefill_ns=sample["prefill_ns"],
            attention=dict(name=selected, calls=counts[selected], ns=times[selected]),
            device_calls=sum(counts.values()), sum_device_ns=sum(times.values()))
    return traces


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), indent=2, sort_keys=True))
