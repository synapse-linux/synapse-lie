# SPDX-License-Identifier: MIT
"""Independently check saved timing numerators and decide this exact instance."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(left, right):
    assert math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-10), (left, right)


plan = read(H / "window-plan.json")
run = H / plan["label"]
record_path = ROOT / "docs/development/validation/qwen-hc-moe-balanced-model256k-2026-10-29.json"
result = read(record_path)
verification = read(H / "verification.json")
replay = read(H / "independent-exact-CPU-replay.json")
assert verification["passed"] and replay["passed"] and replay["saved_review_exactly_reproduced"]
assert result["passed"] and result["full_output_input_frontiers"] == 770
assert sha(run / "strong-closure.json") == result["strong_sha256"]
assert sha(run / "release.json") == result["release_sha256"]
strong = read(run / "strong-closure.json")
sample_path = ROOT / result["sample_CSV"]
with sample_path.open() as stream:
    samples = list(csv.DictReader(stream))
assert len(samples) == 768
sample_rows = {(row["case"], int(row["context"])): row for row in samples}
assert len(sample_rows) == 768
raw = {}
raw_hashes = {}
for index, spec in enumerate(plan["case_specs"]):
    if index < 2:
        continue
    name = spec["name"]
    path = run / (str(index) + "-" + name + ".jsonl")
    raw_hashes[path.name] = sha(path)
    assert raw_hashes[path.name] == strong["artifact_hashes"][path.name]
    points = [json.loads(line) for line in path.read_text().splitlines()]
    points = [point for point in points if point.get("event") == "walk_point"]
    assert [point["prompt_tokens"] for point in points] == list(range(2048, 262145, 2048))
    assert [point["point"] for point in points] == list(range(128))
    for point in points:
        assert point["prefill_tokens"] == 2048 and point["output_tokens"] == 128
        assert point["prefill_scope"] == "core_sync_elapsed"
        assert point["prefill_ns"] > 0 and point["decode_ns"] > 0
        cell = sample_rows[(name, point["prompt_tokens"])]
        assert int(cell["prefill_ns"]) == point["prefill_ns"]
        assert int(cell["decode_ns"]) == point["decode_ns"]
        assert (cell["candidate"] == "True") == name.startswith("candidate")
        assert (cell["warmup"] == "True") == name.endswith("warmup")
        assert (cell["performance_assessed"] == "True") != name.endswith("warmup")
        equal(float(cell["PP_tps"]), 2048e9 / point["prefill_ns"])
        equal(float(cell["AR_tps"]), 128e9 / point["decode_ns"])
        raw[(name, point["prompt_tokens"])] = point
assert len(raw) == 768
assert sum(row["warmup"] == "True" for row in samples) == 256
for point in result["points"]:
    depth = point["context"]
    for phase, field, tokens in [("PP", "prefill_ns", 2048), ("AR", "decode_ns", 128)]:
        for kind in ["control", "candidate"]:
            times = [raw[(kind + "-" + pair, depth)][field] for pair in ["a", "b"]]
            equal(point[kind][phase], 2 * tokens * 1e9 / sum(times))
            expected_range = sorted(tokens * 1e9 / value for value in times)
            assert len(point[kind][phase + "_range"]) == 2
            for actual, expected in zip(point[kind][phase + "_range"], expected_range):
                equal(actual, expected)
        equal(point[phase + "_delta_percent"], (point["candidate"][phase] / point["control"][phase] - 1) * 100)
        for index, pair in enumerate(["a", "b"]):
            equal(point["pair_changes"][phase][index],
                  (raw[("control-" + pair, depth)][field] / raw[("candidate-" + pair, depth)][field] - 1) * 100)
for phase, field, tokens in [("PP", "prefill_ns", 2048), ("AR", "decode_ns", 128)]:
    for kind in ["control", "candidate"]:
        times = [point[field] for (case, _), point in raw.items()
                 if case in [kind + "-a", kind + "-b"]]
        assert len(times) == 256
        equal(result["equal_token_aggregate"][kind][phase], 256 * tokens * 1e9 / sum(times))
    for index, pair in enumerate(["a", "b"]):
        control = sum(raw[("control-" + pair, depth)][field] for depth in range(2048, 262145, 2048))
        candidate = sum(raw[("candidate-" + pair, depth)][field] for depth in range(2048, 262145, 2048))
        equal(result["aggregate_pairs"][index][phase + "_delta_percent"], (control / candidate - 1) * 100)
signs = {}
for phase in ["PP", "AR"]:
    counter = collections.Counter()
    for point in result["points"]:
        pair = point["pair_changes"][phase]
        counter["both_positive" if min(pair) > 0 else "both_negative" if max(pair) < 0 else "mixed_or_zero"] += 1
    signs[phase] = dict(counter)
assert signs["PP"] == dict(both_positive=32, both_negative=31, mixed_or_zero=65)
assert all(point["PP_delta_percent"] < 0 for point in result["aggregate_pairs"][:1])
assert result["aggregate_pairs"][1]["PP_delta_percent"] > 0
assert all(ledger["closure_residual_ns"] == 0 for ledger in result["diagnostic_profile_ledgers"])
numeric_fields = ["points", "equal_token_aggregate", "aggregate_pairs", "diagnostics", "diagnostic_profile_ledgers"]
numeric_sha = hashlib.sha256(json.dumps({key: result[key] for key in numeric_fields}, sort_keys=True).encode()).hexdigest()
checks = dict(passed=True, GPU_used=False, numerical_reviewer_repeated=False,
              raw_timing_points_checked=768, measured_points=512, warmup_points=256,
              complete_depths_checked=128, all_raw_timing_and_rate_fields_match=True,
              sample_CSV_sha256=sha(sample_path), numeric_scope_sha256=numeric_sha,
              raw_JSONL_sha256=raw_hashes, paired_signs=signs,
              source_sha256=sha(Path(__file__)))
(H / "final-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
decision = dict(passed=True, measurement_complete=True,
                state="COMPONENT_POSITIVE_RETAINED_MODEL_PP_INCONCLUSIVE_NORMAL_NOT_ADMITTED",
                normal_default_changed=False, accepted_normal_delivery=False,
                positive_component_retained=True, component_latency_change_percent=result["component_latency_change_percent"],
                model_PP_delta_percent=result["equal_token_aggregate"]["PP_delta_percent"],
                model_AR_guard_delta_percent=result["equal_token_aggregate"]["AR_delta_percent"],
                ordinary_AR_dispatch_unchanged=True, causal_AR_gain_established=False,
                aggregate_pairs=result["aggregate_pairs"], per_context_pair_signs=signs,
                decision_basis="Whole-curve PP pairs oppose;31depths lose PP in both pairs,32win and65are mixed. Do not enable this instance globally or fit a context cutoff from this run.",
                minimum_gain_cutoff=None, unchanged_model_retry_required=False,
                prospective_normal_patch_applied=False, numeric_scope_sha256=numeric_sha,
                final_check_sha256=sha(H / "final-checks.json"),
                next="Retain positive R567and all complete model evidence;rank the current dominant prefill families before a distinct next mechanism. No unchanged short/full-curve retry or post-hoc selector.",
                strong_sha256=result["strong_sha256"], release_sha256=result["release_sha256"], future_grant=False)
(H / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
result.update(state=decision["state"], automatic_admission_decision_pending=False,
              automatic_normal_delivery_accepted=False,
              decision=str((H / "decision.json").relative_to(ROOT)), decision_sha256=sha(H / "decision.json"),
              independent_timing_check=str((H / "final-checks.json").relative_to(ROOT)),
              independent_timing_check_sha256=sha(H / "final-checks.json"))
record_path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(passed=True, model_PP_delta_percent=decision["model_PP_delta_percent"],
                      per_context_pair_signs=signs, normal_default_changed=False)))
