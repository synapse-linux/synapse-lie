# SPDX-License-Identifier: MIT
"""Counterexamples for physical C8 qualification. No GPU or archived files required."""
import copy
import unittest

from c8_images import diagnostic_change
from c8_pairs import clocks, compare_rows, decode_cost, order, prepared_times, summarize


def fixture():
    inputs = [dict(event="input", user=i, physical_ids=[i]*8192) for i in range(8)]
    jobs = [dict(event="job", user=i, finish="length", prompt_tokens=8192, prefill_tokens=8192,
                 prefill_calls=4, cached_tokens=0, checkpoint_replayed_tokens=0,
                 decode_calls=109, mtp_accepted_tokens=19, mtp_drafted_tokens=31,
                 output_ids=[i]*128) for i in range(8)]
    return inputs+jobs


def cohort():
    return dict(users=8, warmup=False, output_tokens=1024, wall_ns=200,
                diagnostics=dict(valid=True, prefill_ns=140, decode_ns=50,
                                 prefill_sizes=[dict(calls=32, tokens=65536, duration_ns=140)]))


class PhysicalPairs(unittest.TestCase):
    def test_prepared_clocks_need_all_users_and_one_scope(self):
        jobs = [dict(user=i, prefill_scope="prepared_phase_elapsed", prefill_ns=i+1)
                for i in range(8)]
        self.assertEqual(prepared_times(jobs), list(range(1, 9)))
        for bad in (dict(user=6), dict(prefill_scope="executor"), dict(prefill_ns=0)):
            with self.assertRaisesRegex(ValueError, "prepared"):
                prepared_times(jobs[:-1] + [dict(jobs[-1], **bad)])

    def test_batch_is_charged_once_for_all_eight_users(self):
        samples = [dict(logical="q2-"+mode, arm="bench", dispatches=calls, accepted=accepted,
                        drafted=accepted, calls_by_user=[calls]*8, ns={"decode": duration})
                   for mode,calls,accepted,duration in
                   (("ar",128,0,128000000),("mtp",64,512,160000000)) for _ in range(2)]
        result = decode_cost(samples, "q2", "bench")
        self.assertEqual(result["ar"]["mean_ms"], 1)
        self.assertEqual(result["mtp"]["mean_ms"], 2.5)
        self.assertEqual(result["break_even_ms"], 2)
        self.assertAlmostEqual(result["tg_gain_pct"], -20)
        self.assertEqual(result["per_cohort_extra_ms"], 32)
        samples[2]["accepted"] -= 1
        with self.assertRaisesRegex(ValueError, "speculative accounting"):
            decode_cost(samples, "q2", "bench")

    def test_order_per_model_and_per_mode(self):
        for model in ("q2", "q4"):
            names = list(order(model))
            self.assertEqual(len(set(names)), 8)
            for mode in ("ar", "mtp"):
                arms = [s.split("-")[-1] for s in names if s.startswith(model+"-"+mode+"-")]
                self.assertEqual(arms, arms[::-1])
                self.assertNotEqual(arms[0], arms[1])
        self.assertEqual(next(order("q2")), "q2-ar-a-prior")
        self.assertEqual(next(order("q4")), "q4-ar-a-bench")

    def test_detect_mismatch_only_on_last_user(self):
        ref = fixture()
        actual = copy.deepcopy(ref)
        self.assertEqual(compare_rows(actual, ref)[:2], (8, 8))
        actual[-1]["output_ids"][-1] += 1
        self.assertEqual(compare_rows(actual, ref)[:2], (7, 8))
        actual[-1]["mtp_drafted_tokens"] += 1
        self.assertEqual(compare_rows(actual, ref)[:2], (7, 7))

    def test_reject_repeated_input(self):
        ref = fixture()
        actual = copy.deepcopy(ref)
        actual[7]["physical_ids"] = actual[0]["physical_ids"]
        with self.assertRaisesRegex(ValueError, "input mismatch"):
            compare_rows(actual, ref)

    def test_reject_missing_or_reordered_job(self):
        ref = fixture()
        for bad in (ref[:-1], ref[:-2]+ref[-2:][::-1]):
            with self.assertRaisesRegex(ValueError, "user mismatch"):
                compare_rows(bad, ref)

    def test_reject_short_output_restore_or_reuse(self):
        for field, value in [("output_ids", [7]*127), ("checkpoint_replayed_tokens", 1),
                             ("cached_tokens", 2048), ("prefill_calls", 3), ("decode_calls", 128)]:
            actual = fixture()
            actual[-1][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "row work"):
                compare_rows(actual, fixture())

    def test_pp_histogram_and_clock_boundaries(self):
        self.assertEqual(clocks(cohort()), dict(prefill=140, decode=50, wall=200))
        for key in ("tokens","calls","duration_ns"):
            sample = cohort()
            sample["diagnostics"]["prefill_sizes"][0][key] -= 1
            with self.assertRaisesRegex(ValueError, "PP population"):
                clocks(sample)
        sample = cohort()
        sample["wall_ns"] = 189
        with self.assertRaisesRegex(ValueError, "phase clocks"):
            clocks(sample)

    def test_rate_over_total_duration_never_mean_of_rates(self):
        group = [dict(arm=arm, rep=rep, ns=dict(decode=seconds*10**9))
                 for arm,rep,seconds in [("prior","a",1),("bench","a",4),("bench","b",2),("prior","b",2)]]
        cell = summarize(group,"decode")
        self.assertEqual(cell["bench"]["pooled"], 2048/6)
        self.assertEqual(cell["bench"]["median"], 384)
        self.assertEqual(cell["screen"], "overlap")
        self.assertEqual(cell["paired_pct"], [-75,0])
        group[2]["ns"]["decode"] += 1
        self.assertEqual(summarize(group,"decode")["screen"], "below")
        with self.assertRaisesRegex(ValueError, "missing or reordered"):
            summarize(group[:-1],"decode")

    def test_unrelated_instruction_change_is_rejected(self):
        suffix = b"g01-halo-serving/kernels/hip/mmq_matrix.hpp\0"
        path = b"x"*(114-len(suffix))+suffix
        filename = path.replace(b"g01-halo-serving",b"g01-unified-qualification/build/g01-c8-parent-67bce4242-r1")
        text = b"ERROR: HIP kernel".ljust(95)
        before = (123456).to_bytes(4,"little")*5000
        after = bytearray(before)
        for offset in (56,100,6392,10360,10404,10460,10532,15928,19896):
            diff = -95 if 10360 <= offset <= 10532 else 156
            after[offset:offset+4] = (123456+diff).to_bytes(4,"little")
        a = {".text": (0,before), ".rodata": (7,bytes(30784)+text+path)}
        b = {".text": (0,after), ".rodata": (7,bytes(30784)+filename+text)}
        self.assertEqual(diagnostic_change(a,b),9)
        after[-1] ^= 1
        with self.assertRaisesRegex(ValueError,"unexplained changes"):
            diagnostic_change(a,b)
