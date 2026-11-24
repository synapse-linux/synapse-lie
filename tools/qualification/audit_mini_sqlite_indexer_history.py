# SPDX-License-Identifier: MIT
"""Locate changed final-query key selections in the original SQLite token history."""
import hashlib
import json
import math
from pathlib import Path

from sqlite_indexer_membership import floats, native_selection, reference_selection

SOURCE = Path(__file__).resolve().parents[2] / "evidence/mini-sqlite-native-indexer-20261121-r1304"
STRONG = "3747a67ccfbaab2a8a6173b31c7bd9925445dfcf8c99df8179993ec18910b484"
RANGES = (
    ("ram_prefix", 0, 2048),
    ("second_prefill_chunk", 2048, 4096),
    ("last_prefill_chunk", 4096, 5176),
    ("reasoning_except_current_pool", 5176, 5364),
    ("current_pool", 5364, 5368),
)


def compare(left, right):
    left_scores, left_mask = left
    right_scores, right_mask = right
    stages = []
    for name, start, stop in RANGES:
        assert start % 4 == stop % 4 == 0
        blocks = range(start // 4, stop // 4)
        squared = math.fsum((left_scores[b] - right_scores[b])**2 for b in blocks)
        stages.append(dict(
            range=name, begin_token=start, end_token_exclusive=stop, pooled_keys=len(blocks),
            score_rms=math.sqrt(squared / len(blocks)), squared_error=squared,
            selected_left=len(left_mask.intersection(blocks)), selected_right=len(right_mask.intersection(blocks)),
            left_only=len((left_mask - right_mask).intersection(blocks)),
            right_only=len((right_mask - left_mask).intersection(blocks)),
        ))
    for field, expected in (("selected_left", 512), ("selected_right", 512),
                            ("left_only", len(left_mask - right_mask)),
                            ("right_only", len(right_mask - left_mask)), ("pooled_keys", 1342)):
        assert sum(row[field] for row in stages) == expected
    return stages


def main():
    if not __debug__:
        raise RuntimeError("Input digest and extent checks require assertions")
    source, = SOURCE.glob("collected-*")
    receipt = (source / "strong-closure.json").read_bytes()
    assert hashlib.sha256(receipt).hexdigest() == STRONG
    closed = json.loads(receipt)
    plan = (source / "plan.json").read_bytes()
    assert hashlib.sha256(plan).hexdigest() == closed["plan_sha256"]
    pins = json.loads(plan)["staged_sha256"] | closed["artifact_hashes"]

    def raw(name):
        data = (source / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == pins[name], name
        return data

    case = json.loads(raw("sqlite.case.json"))
    assert (len(case["prompt_ids"]), len(case["prefix_ids"]), case["chunk"]) == (5176, 192, 2048)
    scores, selected, checks = native_selection(
        raw("capture/lie/qsa-block-scores.f32"), raw("capture/lie/qsa-block-mask.u32"))
    assert checks == dict(selected=512, missing=[], unexpected=[])
    native = scores, selected
    reference = {}
    for arm in ("reference", "lie-entry"):
        before = raw(arm + "-before.u8")
        expanded = floats(raw(arm + "-scores.f32"), len(before))
        ranked, _, _ = reference_selection(expanded, before, raw(arm + "-after.u8"))
        reference[arm] = expanded[:5368:4], set(ranked[:512])
    return dict(
        native_source_strong_sha256=STRONG, position_zero_based=5367, group_tokens=4,
        native_vs_reference_original=compare(native, reference["reference"]),
        native_vs_reference_with_native_current_input=compare(native, reference["lie-entry"]),
        reference_original_vs_reference_with_native_current_input=compare(reference["reference"], reference["lie-entry"]),
        scope="Final-query scores and top-512 memberships grouped by the original position of each pooled key. "
              "The pools share the same final query within each engine. These ranges do not date the onset "
              "of recurrent-state differences or isolate key-side error.",
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
