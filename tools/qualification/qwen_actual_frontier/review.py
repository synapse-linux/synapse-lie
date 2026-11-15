# SPDX-License-Identifier: MIT
"""Bind fixed Qwen row geometry and compare sealed original/cold capsule data.

This reader does not authenticate an original source, run a model, establish
GPU execution, restore original state or qualify a numerical/quality fix.
The frozen-scope caller independently owns those gates and the final inventory.
"""
import hashlib
import os
from pathlib import Path
import stat

from .pair import _digest, _file, _row, review_pair
from .row_math import difference, require, terminal

VOCABULARY = 248320
ROW_BYTES = VOCABULARY * 4


def _private_row(path, expected_sha256):
    require(_digest(expected_sha256), "original_row_digest_invalid")
    path = Path(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        owner = os.fstat(directory)
        require(owner.st_uid == os.geteuid() and not owner.st_mode & 0o077,
                "original_directory_private_required")
        fd = os.open(path.name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            require(stat.S_ISREG(before.st_mode) and before.st_uid == os.geteuid()
                    and not before.st_mode & 0o077 and before.st_nlink == 1,
                    "original_private_regular_file_required")
            require(before.st_size == ROW_BYTES, "original_row_size_invalid")
            raw = stream.read(ROW_BYTES + 1)
            after = os.fstat(stream.fileno())
            fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_mode", "st_uid", "st_nlink")
            require(all(getattr(before, key) == getattr(after, key) for key in fields)
                    and len(raw) == ROW_BYTES, "original_row_changed_during_read")
    finally:
        os.close(directory)
    require(hashlib.sha256(raw).hexdigest() == expected_sha256, "original_row_sha256_mismatch")
    return raw


def review_original_pair(lie_directory, reference_directory, *, original_row,
                         original_binding, case_sha256, prompt_tokens,
                         accepted_prefix_tokens, terminal_token,
                         context=262144, chunk=2048):
    """Return data observations, retaining differences without a pass threshold.

    original_binding is PRIVATE: it includes the terminal ID. Do not log it.
    Its hashes bind a row to one case and exact committed-token geometry, but
    are not authentication. The caller must reconcile the actual prefix,
    witness and producer/final-I/O receipts before any original-source claim.
    No metadata switch can make this helper claim those external checks.
    """
    require(type(original_binding) is dict and set(original_binding) == {
        "schema", "case_sha256", "row_sha256", "source_plan_sha256", "source_prefix_sha256",
        "vocab", "prompt_count", "output_count", "position", "context", "chunk", "terminal_token"},
        "original_binding_fields_invalid")
    b = original_binding.copy()
    require(b["schema"] == "synapse-lie.original-frontier-row-binding.v1"
            and all(_digest(b[key]) for key in ("case_sha256", "row_sha256", "source_plan_sha256", "source_prefix_sha256")),
            "original_binding_schema_or_digest_invalid")
    require(all(type(b[key]) is int for key in ("vocab", "prompt_count", "output_count", "position",
                                               "context", "chunk", "terminal_token")),
            "original_binding_integer_invalid")
    require(type(prompt_tokens) is int and type(accepted_prefix_tokens) is int
            and type(terminal_token) is int and type(context) is int and type(chunk) is int,
            "expected_original_integer_invalid")
    require(b["case_sha256"] == case_sha256 and b["vocab"] == VOCABULARY
            and b["prompt_count"] == prompt_tokens and b["output_count"] == accepted_prefix_tokens
            and b["position"] == prompt_tokens + accepted_prefix_tokens
            and b["terminal_token"] == terminal_token and b["context"] == context and b["chunk"] == chunk,
            "original_case_or_frontier_mismatch")
    original = _private_row(original_row, b["row_sha256"])
    actual = _row(original)
    pair = review_pair(lie_directory, reference_directory, case_sha256=case_sha256,
                       prompt_tokens=prompt_tokens, accepted_prefix_tokens=accepted_prefix_tokens,
                       terminal_token=terminal_token, context=context, chunk=chunk)
    # Bind the exact sealed bytes to those already checked by the existing
    # capsule reader. Never silently compare a second, changed row file.
    local_raw = _file(Path(lie_directory) / "forced-frontier.f32", ROW_BYTES)
    independent_raw = _file(Path(reference_directory) / "target-logits.f32", ROW_BYTES)
    require(hashlib.sha256(local_raw).hexdigest() == _capsule_local_sha(
                lie_directory, pair["source_metadata_sha256"]["LIE"])
            and hashlib.sha256(independent_raw).hexdigest() == pair["independent_row_sha256"],
            "frontier_changed_after_pair_review")
    local, independent = _row(local_raw), _row(independent_raw)
    return dict(schema="synapse-lie.original-versus-fresh-frontier-data.v1",
        classification="OFFLINE-DATA-REVIEW-NOT-INFERENCE", pair_data_valid=True,
        case_sha256=case_sha256, original_row_sha256=b["row_sha256"],
        source_plan_sha256=b["source_plan_sha256"], source_prefix_sha256=b["source_prefix_sha256"],
        original_vs_fresh_LIE_bit_equal=original == local_raw,
        original_vs_independent_bit_equal=original == independent_raw,
        original_vs_fresh_LIE=difference(actual, local),
        original_vs_independent=difference(actual, independent),
        original_recorded=terminal(actual, terminal_token), fresh_pair=pair,
        original_source_or_final_inventory_verified_by_helper=False,
        GPU_execution_or_model_identity_verified_by_helper=False,
        original_HTTP_cache_or_RNG_state_resumed=False,
        numerical_equivalence_or_quality_claimed=False,
        caller_must_bind_original_source_and_fresh_GPU_scope=True,
        raw_row_token_ID_or_RNG_exported=False)


def _capsule_local_sha(directory, expected_metadata_sha256):
    # Return the inventory hash only after proving this second metadata read
    # still names the same case/row. The public pair result binds metadata SHA.
    from .pair import _json
    value, digest = _json(Path(directory) / "capture.json")
    require(digest == expected_metadata_sha256, "LIE_metadata_changed_after_pair_review")
    return value["artifacts"]["forced-frontier.f32"]["sha256"]
