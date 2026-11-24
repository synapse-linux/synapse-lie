# SPDX-License-Identifier: MIT
"""Review capsule bytes; the caller owns scope, input-argv and GPU provenance."""
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

from .row_math import difference, require, terminal


def _file(path, limit, *, allow_empty=False):
    path = Path(path)
    require(not path.is_symlink(), "capsule_symlink")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and (before.st_size > 0 or allow_empty) and before.st_size <= limit, "capsule_file_bound")
        raw = stream.read(limit+1)
        after = os.fstat(stream.fileno())
    require(len(raw) <= limit and (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns), "capsule_file_changed")
    return raw


def _json(path):
    raw = _file(path, 8*1024**2)
    value = json.loads(raw)
    require(type(value) is dict, "capsule_object_required")
    return value, hashlib.sha256(raw).hexdigest()


def _digest(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _row(raw):
    require(len(raw) == 248320*4 and sys.byteorder == "little", "frontier_row_geometry_invalid")
    out = array.array("f")
    out.frombytes(raw)
    require(all(math.isfinite(x) for x in out), "frontier_row_nonfinite")
    return out


def review_pair(lie_directory, reference_directory, *, case_sha256, prompt_tokens,
                accepted_prefix_tokens, terminal_token, context=262144, chunk=2048):
    """Return observations, preserving differences rather than treating them as failure.

    These bytes cannot establish actual GPU execution, original-state resumption,
    correct reference argv, model identity or final inventory reconciliation.
    The outer frozen-scope reviewer must verify each of those independently.
    """
    require(_digest(case_sha256), "expected_case_digest_invalid")
    require(type(prompt_tokens) is int and prompt_tokens > 0 and
            type(accepted_prefix_tokens) is int and accepted_prefix_tokens > 0,
            "expected_frontier_counts_invalid")
    require(type(terminal_token) is int and 0 <= terminal_token < 248320, "expected_terminal_invalid")
    require(type(context) is int and type(chunk) is int and context == 262144 and chunk == 2048 and
            prompt_tokens+accepted_prefix_tokens+16 < context, "expected_context_invalid")
    left, right = Path(lie_directory), Path(reference_directory)
    require(left.is_dir() and right.is_dir() and not left.is_symlink() and not right.is_symlink(), "capsule_directory_invalid")
    lie, lie_meta_sha = _json(left / "capture.json")
    ref, ref_meta_sha = _json(right / "result.json")
    require(all(type(lie.get(k)) is int for k in ["completed_arms", "prompt_count", "forced_prefix_count", "vocab",
            "context", "chunk", "seed", "warmup_cycles_limit", "new_warmup_tokens", "common_frontier_tokens"]),
            "LIE_capsule_integer_field_invalid")
    require(lie.get("capture_valid") is True and lie.get("completed_arms") == 11 and
            lie.get("interrupted") is False, "LIE_capsule_incomplete")
    require(lie.get("case_sha256") == case_sha256 and lie.get("prompt_count") == prompt_tokens and
            lie.get("forced_prefix_count") == accepted_prefix_tokens and lie.get("vocab") == 248320,
            "LIE_capsule_frontier_mismatch")
    require(lie.get("context") == context and lie.get("chunk") == chunk and lie.get("seed") == 42 and
            lie.get("warmup_cycles_limit") == 0 and lie.get("new_warmup_tokens") == 0 and
            lie.get("common_frontier_tokens") == prompt_tokens+accepted_prefix_tokens,
            "LIE_capsule_geometry_mismatch")
    require(ref.get("status") == "COMPLETED" and type(ref.get("actual_exit_code")) is int and ref["actual_exit_code"] == 0 and
            type(ref.get("CPU_graphs_refused")) is int and ref["CPU_graphs_refused"] == 0 and
            type(ref.get("CPU_backends_guarded")) is int and ref["CPU_backends_guarded"] >= 1 and
            ref.get("sampler_or_MTP_predictor_used") is False, "reference_capsule_incomplete_or_CPU_unqualified")
    require(type(ref.get("prompt_count")) is int and type(ref.get("forced_prefix_count")) is int and
            ref.get("prompt_count") == prompt_tokens and ref.get("forced_prefix_count") == accepted_prefix_tokens,
            "reference_capsule_frontier_mismatch")
    oracle = lie.get("independent_prefix_oracle")
    require(type(oracle) is dict and oracle.get("rebuilt_without_state_restore") is True and
            oracle.get("comparison_complete") is True, "fresh_LIE_repeat_missing")
    artifacts = lie.get("artifacts")
    require(type(artifacts) is dict and 3 <= len(artifacts) <= 4096, "LIE_inventory_invalid")
    hashes = {}
    total_artifact_bytes = 0
    for name, record in artifacts.items():
        require(type(name) is str and name not in (".", "..") and Path(name).name == name and
                not Path(name).is_absolute(), "LIE_inventory_path_invalid")
        require(type(record) is dict and type(record.get("bytes")) is int and 0 <= record["bytes"] <= 32*1024**2 and
                _digest(record.get("sha256")), "LIE_inventory_entry_invalid")
        total_artifact_bytes += record["bytes"]
        require(total_artifact_bytes <= 512*1024**2, "LIE_inventory_total_bound")
        raw = _file(left / name, 32*1024**2, allow_empty=True)
        require(len(raw) == record["bytes"] and hashlib.sha256(raw).hexdigest() == record["sha256"], "LIE_inventory_bytes_differ")
        hashes["lie/"+name] = record["sha256"]
    for name in ["forced-frontier.f32", "independent-forced-frontier.f32"]:
        require(name in artifacts and artifacts[name]["bytes"] == 248320*4, "LIE_frontier_row_missing_or_wrong_size")
    ref_raw = _file(right / "target-logits.f32", 248320*4)
    require(len(ref_raw) == 248320*4 and _digest(ref.get("logits_sha256")) and
            hashlib.sha256(ref_raw).hexdigest() == ref["logits_sha256"], "reference_row_bytes_differ")
    # Decode bounded, sealed bytes once. Only the unchanged qualified scalar
    # functions compute the differences and terminal probabilities.
    raw = _file(left / "forced-frontier.f32", 248320*4)
    repeated = _file(left / "independent-forced-frontier.f32", 248320*4)
    independent_raw = ref_raw
    local, repeat, independent = map(_row, [raw, repeated, independent_raw])
    require(hashlib.sha256(raw).hexdigest() == artifacts["forced-frontier.f32"]["sha256"] and
            hashlib.sha256(repeated).hexdigest() == artifacts["independent-forced-frontier.f32"]["sha256"] and
            hashlib.sha256(independent_raw).hexdigest() == ref["logits_sha256"], "frontier_row_changed_during_review")
    return dict(schema="synapse-lie.fresh-prefix-pair-data-review.v1", pair_data_valid=True,
        case_sha256=case_sha256, prompt_tokens=prompt_tokens, accepted_prefix_tokens=accepted_prefix_tokens,
        fresh_LIE_repeat_bit_equal=raw == repeated, fresh_LIE_repeat_difference=difference(local, repeat),
        fresh_LIE_vs_independent=difference(local, independent),
        fresh_LIE=terminal(local, terminal_token), independent=terminal(independent, terminal_token),
        actual_original_logits_comparison_available=False,
        original_HTTP_cache_or_RNG_state_resumed=False, original_task_quality_assessed=False,
        GPU_execution_or_reference_input_argv_verified_by_helper=False,
        caller_must_bind_frozen_scope_inventory_GPU_runtime_and_same_case_argv=True,
        numerical_equivalence_or_quality_claimed=False, raw_logits_or_token_IDs_exported=False,
        source_metadata_sha256=dict(LIE=lie_meta_sha, independent=ref_meta_sha),
        LIE_artifact_hashes_verified=len(hashes), independent_row_sha256=hashlib.sha256(independent_raw).hexdigest())
