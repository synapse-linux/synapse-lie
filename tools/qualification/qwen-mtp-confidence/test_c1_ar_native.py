# SPDX-License-Identifier: MIT
"""Counterexamples for the short native C1 qualification."""
import unittest

from c1_ar_native import between, common_dense, measure


def series():
    events = [dict(event="identity", suite="core", mode="ar", context_capacity=4096,
                   prefill_chunk=2048, output_limit=128, users=1, warmups=1, repetitions=3,
                   cache_policy="off", prefix_cache_bytes=0, live_session_cache=False,
                   eos_policy="ignore", synthetic=False),
              dict(event="input", physical_ids=list(range(2048)))]
    for i in range(4):
        events.append(dict(event="job", rep=i, warmup=i == 0, finish="length",
                           prefill_calls=1, prefill_tokens=2048, prompt_tokens=2048,
                           output_tokens=128, output_ids=list(range(128)),
                           prefill_scope="phase", cached_tokens=0, live_cached_tokens=0,
                           ssd_cached_tokens=0, checkpoint_replayed_tokens=0,
                           mtp_drafted_tokens=0, mtp_accepted_tokens=0, decode_calls=128,
                           prefill_ns=(i+1)*1000000000, decode_ns=4000000000))
        events.append(dict(event="sample", prefill_attention_dispatch=dict(
            supported=True, exact=True, pending=False, overflowed=False,
            confirmed_batches=1, unconfirmed_batches=0,
            confirmed=dict(scalar_dense=12, attention_rows=24576, sparse=0))))
    return events + [dict(event="complete", exit_code=0)]


def replay(events):
    return measure(events, "ar", list(range(2048)), list(range(128)), [0, 0, 128])


class NativeReplay(unittest.TestCase):
    def test_require_zero_predictor_work_inside_prefill(self):
        entries = [dict(phase="prefill", name=str(i), dispatch_count=696 if i == 0 else 0,
                        fallback_reason=0) for i in range(20)]
        plan = dict(entries=entries, supported=True, host_dispatch_observed=True,
                    provider="qwen-dense", abi=2)
        reference = common_dense(plan, False)
        for key in ("embedding", "hidden", "head.up", "head.down"):
            entries.append(dict(phase="prefill", name="mtp." + key, dispatch_count=0,
                                observed_route_mask="0"))
        self.assertEqual(common_dense(plan, True), reference)
        entries[-1]["dispatch_count"] = 1
        with self.assertRaises(ValueError):
            common_dense(plan, True)

    def test_exclude_polls_crossing_uncertain_boundaries(self):
        # Latest possible submission is 30. Earliest first token is 60.
        polls = [[0, size, count, 0, 0, freq, t, t+3]
                 for size, count, freq, t in ((1, 0, 1, 10), (2, 1, 2, 28), (2, 4, 3, 32),
                                              (2, 8, 4, 52), (2, 9, 5, 59), (3, 10, 6, 127))]
        self.assertEqual(between(polls, 2, 3, dict(total_ns=100, first_token_ns=50)),
                         dict(pre_token_freq_hz=[3, 4], pre_token_read_floor=4,
                              turn_read_ceiling=10, start_uncertainty_ns=20))

    def test_keep_first_request_out_of_median(self):
        rates = replay(series())
        self.assertEqual(len(rates["ns"]), 4)
        self.assertAlmostEqual(rates["pp"], 2048 / 3)
        self.assertEqual(rates["tg"], 32)

    def test_require_physical_history_even_on_warmup(self):
        for key in ("prefill_calls", "cached_tokens", "checkpoint_replayed_tokens",
                    "mtp_drafted_tokens", "decode_calls"):
            events = series()
            events[2][key] += 1
            with self.assertRaises(ValueError):
                replay(events)
        for event, key in ((1, "physical_ids"), (2, "output_ids")):
            events = series()
            events[event][key][-1] += 1
            with self.assertRaises(ValueError):
                replay(events)

    def test_reject_incomplete_or_extra_dispatch(self):
        for key in ("pending", "overflowed", "unconfirmed_batches"):
            events = series()
            events[-2]["prefill_attention_dispatch"][key] = 1
            with self.assertRaises(ValueError):
                replay(events)
        events = series()
        events[3]["prefill_attention_dispatch"]["confirmed"]["sparse"] = 1
        with self.assertRaises(ValueError):
            replay(events)
