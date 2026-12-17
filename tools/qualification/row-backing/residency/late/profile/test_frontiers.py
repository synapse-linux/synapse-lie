# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import unittest

from compare_frontiers import scores
from frontiers import INPUT, inspect, phase


def fixture():
    # Synthetic observer fixture, no model output or timing claims.
    rows = [
        dict(event="identity", build_id="fixture", suite="corpus-walk-core",
             measurement_contract="core-ar-frontier-v1", ctx_start=10240, ctx_max=10240,
             step_incr=2048, frontier_count=1, context_capacity=262273, rope_scaling="yarn2",
             users=1, mode="ar", prefill_chunk=2048, input_kind="physical-tokens",
             output_limit=3, warmups=0, repetitions=1, eos_policy="ignore", cache_policy="off",
             prefix_cache_bytes=0, live_session_cache=False),
        dict(event="input", physical_ids=[1]*10240, physical_ids_sha256=INPUT),
        dict(event="job", prompt_tokens=10240, prefill_tokens=10240, cached_tokens=0,
             output_tokens=3, output_ids=[11, 198, 11], finish="length",
             mtp_drafted_tokens=0, mtp_accepted_tokens=0),
        dict(event="walk_point", prompt_tokens=10240, prefill_tokens=10240, cached_tokens=0,
             output_tokens=3, restore_method="none", replayed_tokens=0),
        dict(event="ar_frontier_summary", complete=True, selected_matches_output=True,
             captured_tokens=3, expected_tokens=3, missed_events=0, incomplete_scopes=0),
    ]
    for i, token in enumerate(rows[2]["output_ids"]):
        rows.append(dict(event="ar_frontier", position=10240+i, vocabulary=248320,
                         argmax_id=token, selected_id=token, runner_up_id=1789,
                         argmax_logit=5.0, selected_logit=5.0, runner_up_logit=4.5,
                         full_logits_sha256="b"*64))
    rows.append(dict(event="complete", exit_code=0))
    profile = [[i*2048, 0, 0, 1, 31, 36, 47, 48, 0] for i in range(5)]
    return rows, ["G01_PROFILE " + json.dumps(r) for r in profile]


def observe(rows, lines, arm="trial-a"):
    return scores(inspect(rows, lines, [1]*10240, "fixture", arm))


class Frontiers(unittest.TestCase):
    def test_control_and_interventions(self):
        rows, lines = fixture()
        self.assertEqual(observe(rows, lines)["margin"], 0.5)
        for name in ("base-a", "without-panel", "without-hc", "without-both", "panel-only"):
            with self.assertRaisesRegex(ValueError, "dispatch"):
                observe(rows, lines, name)
        with self.assertRaisesRegex(ValueError, "dispatch"):
            observe(rows, lines[1:])

    def test_disputed_token_must_be_present(self):
        for index, field, value in ((0, "mode", "mtp"), (1, "physical_ids", []),
                                    (2, "cached_tokens", 8192), (3, "restore_method", "snapshot"),
                                    (4, "missed_events", 1), (5, "position", 0),
                                    (6, "full_logits_sha256", "bad"), (6, "selected_id", 11),
                                    (7, "runner_up_id", 110), (7, "runner_up_logit", float("nan")),
                                    (7, "vocabulary", 248319), (8, "exit_code", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                rows, lines = fixture()
                rows[index][field] = value
                observe(rows, lines)

    def test_common_prefix_and_signed_margin(self):
        rows, lines = fixture()
        rows[2]["output_ids"][2] = 1789
        rows[7].update(argmax_id=1789, selected_id=1789, runner_up_id=11)
        self.assertEqual(observe(rows, lines)["margin"], -0.5)
        rows[2]["output_ids"][1] = 123
        rows[6].update(argmax_id=123, selected_id=123)
        with self.assertRaisesRegex(ValueError, "generated prefix"):
            observe(rows, lines)

    def test_only_the_requested_selector_changes(self):
        job = dict(argv=["--ctx-start", "2048", "--ctx-max", "20480", "--gen-tokens",
                         "128", "--output", "old"], env={"G01_Q4_PROFILE_20K": "0"})
        for paired, new, selector in (("trial-a", "without-hc", "LATE_RESIDUAL"),
                                      ("without-panel", "without-both", "LATE_RESIDUAL"),
                                      ("trial-a", "without-order", "MIXED_LATE"),
                                      ("without-both", "without-three", "MIXED_LATE")):
            before, after = [phase({"work": [None, job]}, Path("."), arm) for arm in (paired, new)]
            self.assertEqual(after["env"], {**before["env"], "LIE_DIAG_QWEN_Q4_" + selector: "0"})
            self.assertEqual(after["argv"][:-2], before["argv"][:-2])
            self.assertEqual(job["argv"][-1], "old")
