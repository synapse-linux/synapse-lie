#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the exact original Point binaries and their PP2048 device traces."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import subprocess
from tempfile import TemporaryDirectory

from amdgpu_function_isa import count_function
from hip_codeobjects import extract_codeobjects

from row_residency_records import union_ns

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


def prefill_spans(evidence, traces):
    """Use matched token-embedding and vocabulary-head launches as landmarks."""
    measurements = {}
    for arm, (run, _, _, family) in RUNS.items():
        remote = evidence / run / "remote"
        trace = traces[arm]
        kernel_file = remote / read(remote / "result.json")["trace_file"]
        copy_file = remote / "pointtrace_memory_copy_trace.csv"
        copied = read(remote / "strong.json")["files"][copy_file.name]
        require(digest(copy_file) == copied, "memory-copy trace changed")

        def records(path):
            with path.open(newline="") as stream:
                return list(csv.DictReader(stream))

        def interval(row):
            a, b = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            require(a < b, "invalid GPU interval")
            return a, b

        def grid(row):
            return tuple(int(row["Grid_Size_" + axis]) for axis in "XYZ")

        kernels = sorted(records(kernel_file), key=interval)
        embed, = [r for r in kernels if "::EmbedKernel(" in r["Kernel_Name"]
                  and grid(r) == (524288, 1, 1)]
        first_head, decode_head = [r for r in kernels if "mul_mat_vec_q8<" in r["Kernel_Name"]
                                   and grid(r) == (7946240, 1, 1)]
        start, end = interval(embed)[0], interval(first_head)[1]
        width = end - start
        _, sample = workload(remote, 0)
        require(0 < width <= trace["prefill_ns"] and end < interval(decode_head)[0],
                "unexpected prefill landmarks")
        if "prefill_begin_monotonic_ns" in sample:
            require(sample["prefill_begin_monotonic_ns"] <= start < end
                    <= sample["prefill_end_monotonic_ns"] < interval(decode_head)[0],
                    "landmark outside the owner clock")

        reached = [r for r in kernels if start <= interval(r)[0] < end]
        require(all(interval(r)[1] <= end for r in reached), "kernel crosses the vocabulary head")
        attention = [i for i, r in enumerate(reached) if family in r["Kernel_Name"]]
        chosen = [interval(reached[i]) for i in attention]
        other = [interval(r) for r in reached if family not in r["Kernel_Name"]]
        copies = [(max(start, a), min(end, b)) for a, b in map(interval, records(copy_file))
                  if a < end and start < b]
        require(len(chosen) == trace["attention"]["calls"]
                and sum(b-a for a, b in chosen) == trace["attention"]["ns"]
                and copies, "missing prefill work")
        gate = []
        for i in attention:
            offset = 2 if arm == "integrated" else 1
            rows = reached[i:i+offset+1]
            require(len(rows) == offset+1 and "QuantizeQ8TiledVec4Kernel" in rows[-1]["Kernel_Name"]
                    and grid(rows[-1]) == (3145728, 1, 1)
                    and len({r["Stream_Id"] for r in rows}) == 1
                    and all(interval(a)[1] <= interval(b)[0] for a, b in zip(rows, rows[1:])),
                    "wrong post-attention boundary")
            if arm == "integrated":
                require("SigmoidMulKernel" in rows[1]["Kernel_Name"]
                        and grid(rows[1]) == (12582912, 1, 1), "different gate geometry")
                gate.append(interval(rows[1]))
        device = union_ns(chosen + other + copies)
        other_busy = union_ns(other + copies)
        parts = dict(attention_only=device-other_busy, remaining_device=other_busy,
                     between_device_intervals=width-device, outside_landmarks=trace["prefill_ns"]-width)
        require(min(parts.values()) >= 0 and sum(parts.values()) == trace["prefill_ns"],
                "prefill accounting does not close")
        measurements[arm] = dict(window=trace["window"], binary_sha256=trace["binary_sha256"],
            prefill_ns=trace["prefill_ns"], landmark_ns=width, kernels=len(reached), transfers=len(copies),
            copy_trace_sha256=copied, copy_union_ns=union_ns(copies),
            post_attention_gates=len(gate), post_attention_gate_ns=union_ns(gate), time_ns=parts)
    old, new = measurements["october"], measurements["integrated"]
    delta = {k: v-old["time_ns"][k] for k, v in new["time_ns"].items()}
    require(sum(delta.values()) == new["prefill_ns"] - old["prefill_ns"], "wrong prefill delta")
    return dict(runs=measurements, delta_ns=delta, profiled=True)


def prefill_isa(evidence, traces):
    """Match the selected kernels to the full executable bodies."""
    result = {}
    with TemporaryDirectory(prefix="lie-point-isa-") as directory:
        for arm, (_, _, baseline, family) in RUNS.items():
            binary = evidence / baseline / "bench"
            trace = traces[arm]
            require(digest(binary) == trace["binary_sha256"], "unexpected Point executable")
            objects = extract_codeobjects(binary, Path(directory) / arm)
            text = "WmmaCausalAttentionKernelILj16ELj16ELb0ELb0EE" if arm == "october" else family
            hits = []
            for device in objects:
                if text.encode() not in device.read_bytes():
                    continue
                names = subprocess.check_output(["llvm-nm", "--defined-only", str(device)], text=True)
                for line in names.splitlines():
                    fields = line.split()
                    if len(fields) == 3 and fields[1] in ("t", "T") and text in fields[2]:
                        hits.append((device, fields[2]))
            (device, symbol), = hits
            metadata = subprocess.check_output(["llvm-readelf", "-h", str(device)], text=True)
            require("gfx1150" in metadata, "unexpected Point ISA target")
            asm = subprocess.check_output(["llvm-objdump", "--triple=amdgcn-amd-amdhsa", "--mcpu=gfx1150",
                                          "--disassemble-symbols=" + symbol, str(device)], text=True)
            data = count_function(device, symbol, asm)
            opcodes = data["instructions"]
            important = {name: n for name, n in opcodes.items() if any(
                choice in name for choice in ("wmma", "fmac_f32", "fma_f32", "cvt_f32_f16", "barrier"))}
            require(any("wmma" in name for name in important) == (arm == "october")
                    and any("fma" in name for name in important), "unexpected attention arithmetic")
            result[arm] = dict(binary_sha256=trace["binary_sha256"], codeobject_sha256=digest(device),
                selected=trace["attention"]["name"], symbol=symbol, arch="gfx1150",
                code_sha256=data["code_sha256"], bytes=data["byte_size"],
                static_packets=data["instruction_packets"], selected_static_opcodes=important)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--prefill-spans", action="store_true", help="partition the profiled prefill interval")
    args = cli.parse_args()
    traces = report(args.evidence)
    data = traces
    if args.prefill_spans:
        data = prefill_spans(args.evidence, traces)
        data["isa"] = prefill_isa(args.evidence, traces)
    print(json.dumps(data, indent=2, sort_keys=True))
