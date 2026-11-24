# SPDX-License-Identifier: MIT
"""Reconcile two closed negative instances using retained, immutable records.

No remote access, model execution, or repeated numerical qualification.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RECORDS = (
    "qwen-q8-compact-scales-component-2026-10-27.json",
    "qwen-q8-scale-publication-component-2026-10-27.json",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reconcile(name):
    path = ROOT / "docs/development/validation" / name
    record_bytes = path.read_bytes()
    record = json.loads(record_bytes)
    home = ROOT / record["evidence_root"]
    checked = {}
    for leaf, expected in record["evidence_sha256"].items():
        actual = digest((home / leaf).read_bytes())
        assert actual == expected, (name, leaf, actual, expected)
        checked[leaf] = actual
    with tarfile.open(home / "metadata.tar.gz") as archive:
        members = {
            item.name.removeprefix(record["label"] + "/"): archive.extractfile(item).read()
            for item in archive.getmembers() if item.isfile()
        }
    strong_bytes = members["strong-closure.json"]
    release_bytes = members["release.json"]
    assert digest(strong_bytes) == record["strong_sha256"]
    assert digest(release_bytes) == record["release_sha256"]
    strong = json.loads(strong_bytes)
    release = json.loads(release_bytes)
    assert strong["passed"] and release["passed"]
    assert strong["independent_review_exit_code"] == 0
    assert release["strong_closure_sha256"] == digest(strong_bytes)
    assert strong["plan_sha256"] == release["plan_sha256"] == record["plan_sha256"]
    absent = []
    metadata_verified = 0
    for leaf, expected in strong["artifact_hashes"].items():
        if leaf not in members:
            absent.append(leaf)
            continue
        assert digest(members[leaf]) == expected, (name, leaf)
        metadata_verified += 1
    # The large output archive was verified in the original qualification;
    # this bounded local audit does not download or re-verify those arrays.
    assert absent == ["arrays.bin.gz"], absent
    assert record["exact_independent_CPU_replay"]
    review = json.loads(members["independent-review.json"])
    assert review["passed"] and review["timing"] == record["timing"]
    rows = [json.loads(line) for line in members["fixture.stdout.jsonl"].splitlines()]
    timing = [row for row in rows if "native_ms" in row]
    assert len(timing) == 28
    shapes = {}
    for shape, summary in record["timing"].items():
        raw = [row for row in timing if row["m"] == int(shape)]
        assert raw == summary["all_pairs"]
        assert len(raw) == 14 and sum(row["warmup"] for row in raw) == 2
        measured = [row for row in raw if not row["warmup"]]
        assert len(measured) == summary["measured_pairs"] == 12
        parent = statistics.mean(row["native_ms"] / row["calls"] for row in measured)
        candidate = statistics.mean(row["candidate_ms"] / row["calls"] for row in measured)
        delta = (candidate / parent - 1) * 100
        assert math.isclose(parent, summary["native_ms_per_call"], rel_tol=1e-12)
        assert math.isclose(candidate, summary["candidate_ms_per_call"], rel_tol=1e-12)
        assert math.isclose(delta, summary["latency_delta_percent"], abs_tol=1e-10)
        assert all(row["candidate_ms"] > row["native_ms"] for row in measured)
        assert summary["improving_pairs"] == 0
        orders = {}
        for first in (0, 1):
            pairs = [row for row in measured if row["first"] == first]
            assert len(pairs) == 6
            p = statistics.mean(row["native_ms"] / row["calls"] for row in pairs)
            c = statistics.mean(row["candidate_ms"] / row["calls"] for row in pairs)
            assert c > p
            orders[str(first)] = (c / p - 1) * 100
        shapes[shape] = dict(parent_ms=parent, candidate_ms=candidate,
                             latency_delta_percent=delta, improving_pairs=0,
                             measured_pairs=12, order_deltas_percent=orders)
    assert record["normal_default_changed"] is False
    assert record["model_inference"] is False
    return dict(record=str(path.relative_to(ROOT)), record_sha256=digest(record_bytes),
                checked_local_evidence=checked, metadata_artifacts_rehashed=metadata_verified,
                raw_arrays_rehashed_in_this_audit=False, remote_only_artifacts=absent,
                strong_sha256=digest(strong_bytes), release_sha256=digest(release_bytes),
                shapes=shapes, decision="INSTANCE_CLOSED_NEGATIVE_MODEL_DELIVERY_INELIGIBLE",
                shared_model_integration_pending=False, broader_family_closed=False)


def q2_intake():
    record_path = ROOT / "docs/development/validation/qwen-q2-panel-short-policy-2026-10-29.json"
    record = json.loads(record_path.read_bytes())
    pinned = {}
    for path, expected in record["implementation_sha256"].items():
        actual = digest((ROOT / path).read_bytes())
        assert actual == expected, path
        pinned[path] = actual
    delta_path = "evidence/q2-ar-prefill-recovery-20261019/r558-q2-panel-short-policy/bound-source-delta.json"
    assert digest((ROOT / delta_path).read_bytes()) == record["evidence_sha256"][delta_path]
    delta = json.loads((ROOT / delta_path).read_bytes())
    relative = "src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    executor_path = ROOT / "build/q2-panel-short-policy-r558/source" / relative
    executor_bytes = executor_path.read_bytes()
    assert digest(executor_bytes) == delta["compiled_sha256"][relative]
    lines = executor_bytes.decode().splitlines()
    # Source reachability, not a new claim that every fallback ran on the GPU.
    paths = (
        ("compact_scaled_half", "!LieQ2PanelDown(l,admission.compact_down", "Private panel consumer qualified by R559 only within its context/phase gate."),
        ("scaled_float_fallback", ": RoutedQ2ScaledGemm(l.ffn_down_exps.data", "The panel adapter's noncompact fallback still reads original row-major weights."),
        ("generic_residual_matrix", "if (!RoutedQ2Gemm(l.ffn_down_exps.data", "A separate residual matrix consumer requires a layout adapter or qualified original-layout fallback."),
        ("expert_dispatch", "if (!Experts(l.ffn_down_exps", "Source fallback enters the shared Experts dispatcher; do not replace its weight pointer globally."),
        ("fixed_rows4", "rc = Q2DecodeDownRows4(mmq_scratch_, w.data", "R563/R565 qualify a private scalar panel adapter but its complete operator is slower."),
        ("generic_vector", "rc = lie_qwen_mmq_moe_vec(mmq_scratch_", "Other admitted vector shapes remain on the original layout; scalar Rows4 evidence does not cover them."),
        ("generic_tiled_mmq", "rc = lie_qwen_mmq_q2_K_moe_raw(mmq_scratch_", "A statically supported guarded fallback, not a newly observed runtime branch."),
        ("batched_exact_rows4", "if (down_ready && Q2DecodeDownRows4(mmq_scratch_, l.ffn_down_exps.data", "Optional multirow verifier caller remains a separate regime; MTP optimization is paused."),
    )
    consumers = []
    for name, needle, remaining in paths:
        matches = [index for index, line in enumerate(lines) if needle in line]
        assert len(matches) == 1, (name, matches)
        index = matches[0]
        excerpt = "\n".join(lines[max(0, index - 2):index + 6]) + "\n"
        consumers.append(dict(name=name, line=index + 1, source_excerpt=excerpt,
                              source_excerpt_sha256=digest(excerpt.encode()),
                              remaining=remaining, new_runtime_observation=False))
    return dict(evidence_level="HASH_BOUND_SAVED_SOURCE_INTAKE_ONLY",
                record=str(record_path.relative_to(ROOT)),
                record_sha256=digest(record_path.read_bytes()),
                tracked_implementation_rehashed=pinned,
                compiled_executor=str(executor_path.relative_to(ROOT)),
                compiled_executor_sha256=digest(executor_bytes),
                source_binding_receipt=delta_path,
                source_binding_receipt_sha256=digest((ROOT / delta_path).read_bytes()),
                consumers=consumers, mirror_bytes=record["mirror_bytes"],
                model_bytes_removed=0, complete_runtime_consumer_census=False,
                remaining="Resolve scalar delivery and other supported consumers before single-copy upload; retain typed layout, generation/graph lifetime and native fallback contracts.")


result = dict(schema="synapse-lie.pending-delivery-reconciliation.v1",
              passed=True, GPU_used=False, model_run=False,
              numerical_qualification_repeated=False, new_performance_measurement=False,
              cases=[reconcile(name) for name in RECORDS],
              q2_single_layout_intake=q2_intake(),
              normal_default_changed=False,
              next="Finish the live R570 full-context model envelope; retain broader P01/P03/P05 work.")
(HERE / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(passed=result["passed"], instances=len(result["cases"]),
                      measured_pairs_recomputed=48, model_delivery_eligible=0)))
