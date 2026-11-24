# SPDX-License-Identifier: MIT
"""Classify the two closed R580 profiles using hash-bound retained functions."""
import ast
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import types

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


reference_path = ROOT / "docs/development/validation/qwen-q2-panel-short-profile-attribution-2026-10-29.json"
reference = read(reference_path)
paths = [E / "r253-iq2-commit-model128k/families.py", E / "r363-current-normal-stage-costs/analyze.py",
         E / "r417-selected-context-costs/analyze.py", E / "r559-q2-panel-short-model256k/attribute-result.py"]
for path in paths:
    assert sha(path) == reference["source_sha256"][str(path.relative_to(ROOT))]


def functions(path, names, namespace):
    # Evaluate selected pure functions only: never execute a historical main,
    # import its profiler harness, or write its qualification files.
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


base = functions(paths[0], ["family", "family_at", "union"], {})
base_object = types.SimpleNamespace(**base)
old = functions(paths[1], ["classify", "stats"], dict(base=base_object, re=re, math=math))
tree = ast.parse(paths[2].read_text())
field_nodes = [node for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "FIELDS" for target in node.targets)]
assert len(field_nodes) == 1
fields = ast.literal_eval(field_nodes[0].value)
selected = functions(paths[2], ["classify", "split", "decode_steps"],
                     dict(namespace={"classify": old["classify"]}, FIELDS=fields, collections=collections))
current = functions(paths[3], ["classify"], dict(prior_classify=selected["classify"], re=re))
plan = read(H / "window-plan.json")
run = H / plan["label"]
review = read(run / "independent-review.json")
strong = read(run / "strong-closure.json")
assert review["passed"] and strong["passed"]
rows_out = []
full = []
for profile in review["profiles"]:
    path = run / profile["path"]
    assert sha(path) == profile["sha256"] == strong["artifact_hashes"][profile["path"]]
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    initial, chunks, decode = selected["split"](rows, 262144)
    assert len(chunks) == 128 and selected["decode_steps"](decode) == 1
    prefill = [row for chunk in chunks for row in chunk]
    durations = collections.Counter()
    for row in prefill:
        durations[row["Kernel_Name"]] += int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
    assert dict(durations) == profile["prefill_durations_ns"]
    assert dict(collections.Counter(row["Kernel_Name"] for row in prefill)) == profile["prefill_counts"]
    assert dict(collections.Counter(row["Kernel_Name"] for row in decode)) == profile["decode_counts"]
    scopes = [("prefill_full", 262144, prefill, 262144), ("decode_diagnostic", 262144, decode, 1)]
    scopes.extend(("prefill_chunk", (index + 1) * 2048, chunk, 2048) for index, chunk in enumerate(chunks))
    full_scope = []
    for phase, depth, events, divisor in scopes:
        total = old["stats"](events, divisor)
        assert total["kernel_ns"] - total["overlap_ns"] + total["gap_ns"] == total["span_ns"]
        if phase in ["prefill_full", "decode_diagnostic"]:
            expected = profile["prefill" if phase == "prefill_full" else "decode"]
            assert all(total[key] == expected[key] for key in ["kernel_ns", "union_ns", "span_ns", "gap_ns", "overlap_ns"])
        groups = collections.defaultdict(list)
        for event in events:
            name = event["Kernel_Name"]
            if name == plan["candidate_ssm_kernel"]:
                name = plan["native_ssm_kernel"]  # Exact frozen original-Q8 role; no generic alias.
            family = current["classify"](name, int(event["Grid_Size_X"]))
            assert family != "UNCLASSIFIED"
            groups[family].append(event)
        group_rows = []
        for family, values in groups.items():
            stat = old["stats"](values, divisor)
            item = dict(case=profile["case"], candidate=profile["candidate"], phase=phase,
                        context=depth, family=family, milliseconds=stat["kernel_ns"] / 1e6,
                        share_percent=100 * stat["kernel_ns"] / total["kernel_ns"], **stat)
            rows_out.append(item)
            group_rows.append(item)
        assert sum(item["kernel_ns"] for item in group_rows) == total["kernel_ns"]
        assert sum(item["calls"] for item in group_rows) == len(events)
        if phase == "prefill_full":
            full_scope = sorted(group_rows, key=lambda item: -item["kernel_ns"])
        if phase != "prefill_chunk":
            full.append(dict(case=profile["case"], candidate=profile["candidate"], phase=phase,
                             token_divisor=divisor, **{key: total[key] for key in ["kernel_ns", "union_ns", "span_ns", "gap_ns", "overlap_ns"]}))
    assert sum(item["kernel_ns"] for item in rows_out if item["case"] == profile["case"]
               and item["phase"] == "prefill_chunk") == profile["prefill"]["kernel_ns"]
    print(json.dumps(dict(case=profile["case"], top_prefill=[dict(family=item["family"], ms=item["milliseconds"],
          share=item["share_percent"]) for item in full_scope[:7]])), flush=True)
destination = ROOT / "docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-Q8-BUFFER-MODEL256K-R580-FAMILIES.csv"
with destination.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows_out[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows_out)
assert b"\r" not in destination.read_bytes()
result = dict(passed=True, GPU_used=False, new_model_measurement=False,
              profile_cases=2, actual_prefill_chunks=256, unclassified_dispatches=0,
              phase_and_family_time_closure=True, full_phase_totals=full,
              full_prefill_families=[row for row in rows_out if row["phase"] == "prefill_full"],
              family_CSV=str(destination.relative_to(ROOT)), family_CSV_sha256=sha(destination),
              raw_trace_sha256={profile["path"]: profile["sha256"] for profile in review["profiles"]},
              reused_function_source_sha256={str(path.relative_to(ROOT)): sha(path) for path in paths},
              reference_rule_receipt_sha256=sha(reference_path), source_sha256=sha(Path(__file__)),
              measured_DRAM_bandwidth=None, measured_DRAM_ceiling=None, model_throughput_claim=False,
              limitation="Continuous-prefix profiled attribution;decode is one diagnostic step,not sustained TG128. Unprofiled corpus-walk rates remain separate.")
(H / "profile-attribution.json").write_text(json.dumps(result, indent=2) + "\n")
