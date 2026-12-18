# SPDX-License-Identifier: MIT
import unittest

from c8_gdn_model import REVERSE_ORDER, compare, duration_checks, job_rows, prefill_dispatch, witness


class GdnModel(unittest.TestCase):
    def test_prefill_is_checked_independently_of_outputs(self):
        diag = dict(owner_ns=1300, prefill_ns=1000, decode_ns=250, owner_other_ns=50,
                    prefill_sizes=[dict(calls=32, tokens=65536, duration_ns=1000)])
        counts = dict(scalar_dense=96, scalar_sparse=288, attention_rows=786432,
                      matrix_dense=0, matrix_sparse=0, geometry_refusals=0, mask_pitch_refusals=0)
        audit = dict(scope="model-cohort-delta", supported=True, exact=True, pending=False,
                     overflowed=False, confirmed_batches=32, unconfirmed_batches=0,
                     confirmed=counts, unconfirmed=dict.fromkeys(counts, 0))
        sample = dict(diagnostics=diag, prefill_attention_dispatch=audit)
        self.assertEqual(prefill_dispatch(sample), counts)
        for field, update in ((audit, dict(pending=True)), (diag, dict(owner_other_ns=0)),
                              (counts, dict(scalar_dense=95, matrix_dense=1)),
                              (diag["prefill_sizes"][0], dict(duration_ns=990))):
            previous = field.copy()
            field.update(update)
            with self.assertRaises(ValueError):
                prefill_dispatch(sample)
            field.update(previous)

    def test_control_spread_per_duration(self):
        def case(*values):
            return dict(zip(REVERSE_ORDER[:-1], values, strict=True))

        # Only the first three runs set the allowance. Decode must beat
        # the range AND both controls. Other clocks must stay within it.
        pp = case(100, 102, 101, 105, 100, 100, 99)
        tg = case(100, 100, 103, 95, 100, 100, 97)
        wall = case(100, 101, 101, 103, 100, 100, 100)
        results = {k: dict(prefill_ns=pp[k], decode_ns=tg[k], wall_ns=wall[k]) for k in pp}
        checks = duration_checks(results)
        self.assertTrue(checks["prefill_ns"]["passed"])
        self.assertTrue(checks["decode_ns"]["passed"])
        self.assertFalse(checks["wall_ns"]["passed"])
        self.assertAlmostEqual(checks["decode_ns"]["span"], 0.03)
        self.assertAlmostEqual(checks["decode_ns"]["delta"], -0.04)
        results["on1"]["decode_ns"] = 99
        self.assertFalse(duration_checks(results)["decode_ns"]["passed"])
        results["on1"]["decode_ns"] = 85
        results["on2"]["decode_ns"] = 100
        self.assertFalse(duration_checks(results)["decode_ns"]["passed"])
        results["offa"]["wall_ns"] = 0
        with self.assertRaises(ValueError):
            duration_checks(results)

    def test_require_both_orders(self):
        def result(duration):
            return dict(prefill_ns=100, decode_ns=duration, wall_ns=100+duration,
                        pp=1, tg=100/duration)

        data = dict(control=result(60), off1=result(80), off2=result(100),
                    on1=result(70), on2=result(95))
        self.assertTrue(compare(data)["both_faster"])
        self.assertLess(compare(data)["candidate_vs_ar_tg_pct"], 0)
        # A median gain must not hide a tie or a reversal in the second pair.
        for duration in (100, 101):
            data["on2"] = result(duration)
            self.assertFalse(compare(data)["both_faster"])

    def test_dispatch_and_tail(self):
        pair = "LIE_QWEN_GDN_PAIR sessions=8 positions=16"
        target = "LIE_QWEN_MTP_BATCH_WITNESS sessions=8 target_rows="
        trace = [pair, target+"16"]*76 + [target+"15"]
        self.assertEqual(witness(trace), 76)
        for bad in (trace[:-1], [pair]+trace, [target+"16", pair]+trace[2:],
                    trace[:-1]+[target+"16"], trace[:2]+[pair, target+"15"]+trace[4:]):
            with self.assertRaises(ValueError):
                witness(bad)

    def test_exact_inputs_outputs_and_no_replay(self):
        ids = list(range(65536))
        outputs = [[i]*128 for i in range(8)]
        inputs = [dict(event="input", user=i, physical_ids=ids[i*8192:(i+1)*8192])
                  for i in range(8)]
        jobs = [dict(event="job", user=i, output_ids=outputs[i][:], output_tokens=128,
                     prefill_chunk=2048, prefill_capacity=2048, prefill_tokens=8192,
                     prompt_tokens=8192, cached_tokens=0, live_cached_tokens=0,
                     ssd_cached_tokens=0, checkpoint_replayed_tokens=0, checkpoint_replay_calls=0,
                     mtp_accepted_tokens=i, mtp_drafted_tokens=80) for i in range(8)]
        self.assertEqual(job_rows(inputs + jobs[::-1], ids, outputs), [(80, i) for i in range(8)])
        for change in (dict(user=0), dict(output_ids=outputs[0]), dict(prefill_chunk=1024),
                       dict(checkpoint_replay_calls=1), dict(live_cached_tokens=1),
                       dict(mtp_accepted_tokens=81)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                job_rows(inputs + jobs[:-1] + [jobs[-1] | change], ids, outputs)
        inputs[7]["physical_ids"][-1] -= 1
        with self.assertRaises(ValueError):
            job_rows(inputs + jobs, ids, outputs)
