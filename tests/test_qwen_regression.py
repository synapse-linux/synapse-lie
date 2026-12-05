# SPDX-License-Identifier: MIT
"""CPU fixtures for the regression checker."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools/qualification"
CHECKER = TOOLS / "qwen-regression.py"
sys.path.insert(0, str(TOOLS))
METHOD = runpy.run_path(str(CHECKER))


def fixture(mode="mtp", prompt_tokens=8192):
    identity = dict.fromkeys(METHOD["COMMON"], 0)
    identity.update(event="identity", schema="synapse-lie.core-bench.v1",
                    execution="shared-reactive-core", suite="core", mode=mode,
                    users=2, context_capacity=prompt_tokens + 8192, prefill_chunk=2048,
                    prefill_capacity=2048, generation={"temperature": 0},
                    eos_policy="ignore", output_limit=128, repetitions=1,
                    input_kind="physical-tokens", cache_policy="off", synthetic=False)
    input_row = dict(event="input", physical_ids=list(range(prompt_tokens)))
    job = dict(event="job", rep=0, warmup=False, prompt_tokens=prompt_tokens,
               prefill_tokens=prompt_tokens, prefill_chunk=2048, cached_tokens=0,
               output_tokens=128, output_ids=list(range(128)),
               mtp_drafted_tokens=16 if mode == "mtp" else 0)
    sample = dict(event="sample", rep=0, users=2, warmup=False,
                  output_tokens=256, cache_hits=0, ssd_hits=0)
    return [identity, input_row, dict(job, user=0), dict(job, user=1), sample,
            dict(event="complete", exit_code=0)]


class QwenRegression(unittest.TestCase):
    def compare(self, reference, candidate, mode="mtp", extra=()):
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp) / name for name in ("serial", "candidate")]
            for path, records in zip(paths, (reference, candidate), strict=True):
                path.write_text("".join(json.dumps(row) + "\n" for row in records))
            result = subprocess.run([sys.executable, "-B", str(CHECKER), mode, *paths, *extra],
                                    capture_output=True, text=True, check=False)
        return result.returncode, json.loads(result.stdout)

    def test_mtp_exact_and_one_bad_token(self):
        self.assertEqual(self.compare(fixture(), fixture()), (0, dict(status="pass", differences=[])))
        candidate = fixture()
        candidate[3]["output_ids"] = candidate[3]["output_ids"].copy()
        candidate[3]["output_ids"][67] = 11
        code, report = self.compare(fixture(), candidate)
        self.assertEqual(code, 1)
        self.assertEqual(report["differences"],
                         [dict(rep=0, user=1, token=68, reference_id=67, candidate_id=11)])

    def test_mtp_refuses_different_input_and_incomplete_cohort(self):
        candidate = fixture()
        candidate[1]["physical_ids"][0] = 8193
        code, report = self.compare(fixture(), candidate)
        self.assertEqual((code, report["status"]), (2, "invalid"))
        code, report = self.compare(fixture(), fixture()[:-1])
        self.assertEqual((code, report["status"]), (2, "invalid"))

    def test_ar_requires_no_drafting_and_detects_a_changed_session(self):
        serial, candidate = fixture("ar"), fixture("ar")
        self.assertEqual(self.compare(serial, candidate, "ar"),
                         (0, dict(status="pass", differences=[])))
        candidate[3]["output_ids"] = candidate[3]["output_ids"].copy()
        candidate[3]["output_ids"][10] = 248046
        code, report = self.compare(serial, candidate, "ar")
        self.assertEqual(code, 1)
        self.assertEqual(report["differences"],
                         [dict(rep=0, user=1, token=11, reference_id=10, candidate_id=248046)])
        candidate[3]["mtp_drafted_tokens"] = 1
        code, report = self.compare(serial, candidate, "ar")
        self.assertEqual((code, report["status"]), (2, "invalid"))

    def test_long_cohort_requires_the_declared_prompt_length(self):
        serial, candidate = fixture(prompt_tokens=32768), fixture(prompt_tokens=32768)
        self.assertEqual(self.compare(serial, candidate)[0], 2)
        length = ("--prompt-tokens", "32768")
        self.assertEqual(self.compare(serial, candidate, extra=length),
                         (0, dict(status="pass", differences=[])))
        candidate[3]["prefill_tokens"] = 8192
        self.assertEqual(self.compare(serial, candidate, extra=length)[0], 2)

    def test_seeded_choices_use_their_own_reference(self):
        serial, candidate = fixture("ar"), fixture("ar")
        for rows in (serial, candidate):
            rows[0]["generation"] = {"temperature": 0.75, "seed": 45934}
            rows[3]["output_ids"] = [128] * 128
        self.assertEqual(self.compare(serial, candidate, "ar", ("--seed", "45934"))[0], 0)
        candidate[3]["output_ids"] = candidate[2]["output_ids"]
        self.assertEqual(self.compare(serial, candidate, "ar", ("--seed", "45934"))[0], 1)
        self.assertEqual(self.compare(serial, candidate, "ar", ("--seed", "45935"))[0], 2)

    def test_ram_gate_requires_a_real_restore(self):
        def ram_fixture():
            rows = fixture()
            rows[0].update(cache_policy="ram", cache_budget_mode="auto",
                           prefix_cache_bytes=None, repetitions=2)
            for row in rows[2:4]:
                row.update(live_cached_tokens=0, ssd_cached_tokens=0)
            hot_jobs = [dict(row, rep=1, cached_tokens=6144, prefill_tokens=2048)
                        for row in rows[2:4]]
            return rows[:-1] + hot_jobs + [dict(rows[4], rep=1, cache_hits=2), rows[-1]]

        serial, candidate = ram_fixture(), ram_fixture()
        self.assertEqual(self.compare(serial, candidate, extra=("--ram-restore",))[0], 0)
        candidate[5].update(cached_tokens=0, prefill_tokens=8192)
        self.assertEqual(self.compare(serial, candidate, extra=("--ram-restore",))[0], 2)

    def test_prefill_requires_both_orders_and_checks_each_frontier(self):
        report = METHOD["prefill_report"]
        aggregate = dict(context="whole_curve", ab_percent=1, ba_percent=0)
        frontier = dict(context=131072, ab_percent=-12, ba_percent=-9)
        self.assertEqual(report([aggregate, frontier], 3)["status"], "regression")
        frontier["ba_percent"] = 0
        self.assertEqual(report([aggregate, frontier], 3)["status"], "inconclusive")
        frontier["ab_percent"] = -3
        self.assertEqual(report([aggregate, frontier], 3)["status"], "pass")


if __name__ == "__main__":
    unittest.main()
