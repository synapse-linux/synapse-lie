# SPDX-License-Identifier: MIT
"""Counterexamples for the C1 restart audit. These inputs are synthetic."""
import unittest

from q2_ssd_restart import digest, signature, trial


PROMPT = list(range(2048))


def fixture(hot):
    return [
        dict(event='identity', suite='core', execution='shared-reactive-core',
             mode='mtp', input_kind='physical-tokens', users=1, output_limit=128,
             context_capacity=4096, prefill_capacity=4096, prefill_chunk=2048,
             warmups=0, repetitions=1, eos_policy='ignore', rope_scaling='native',
             reasoning_mode='on', cache_policy='ssd', checkpoint_policy='ds4',
             cache_capture_finish=False, live_session_cache=False,
             prefix_cache_bytes=0, ssd_quota_bytes=3 << 30, ssd_staging_bytes=1 << 30,
             synthetic=True, generation=dict(temperature=0)),
        dict(event='core_ready'),
        dict(event='input', physical_ids=PROMPT.copy(), physical_ids_sha256=digest(PROMPT),
             prompt_tokens=2048),
        dict(event='job', finish='length', prompt_tokens=2048, output_tokens=128,
             output_ids=list(range(128)), mtp_drafted_tokens=83, mtp_accepted_tokens=43,
             decode_calls=85, live_cached_tokens=0, checkpoint_replayed_tokens=0,
             checkpoint_replay_calls=0, prefill_tokens=0 if hot else 2048,
             prefill_calls=int(not hot), cached_tokens=2048 if hot else 0,
             ssd_cached_tokens=2048 if hot else 0, cache_restore_ns=2 if hot else 0,
             ssd_read_ns=1),
        dict(event='sample', output_tokens=128, ssd_hits=int(hot), ssd_misses=int(not hot),
             ssd_errors=0, ssd_skipped=0, ssd_evictions=0),
        dict(event='ssd_drained', pending=0, writes=int(not hot), write_ns=0 if hot else 1,
             errors=0, skipped=0, evictions=0, entries=1, disk_bytes=1024),
        dict(event='complete', exit_code=0),
    ]


class RestartTest(unittest.TestCase):
    def test_device_events_are_mandatory_and_match_reuse(self):
        for hot in (True, False):
            rows = fixture(hot)
            rows[0]['synthetic'] = False
            selected = dict(abi=2, provider='qwen-dense', supported=True, fingerprint='sample',
                            entries=[dict(phase=p, dispatch_count=0, observed_route_mask='0')
                                     for p in ('prefill', 'decode')])
            rows[1]['kernel_plan'] = selected
            with self.assertRaises(ValueError):
                trial(rows, PROMPT, hot)
            dispatch = dict(selected, host_dispatch_observed=True, entries=[
                dict(r, dispatch_count=n, observed_route_mask=str(n))
                for r, n in zip(selected['entries'], [int(not hot), 1])])
            rows.insert(5, dict(event='kernel_dispatch', kernel_plan=dispatch))
            self.assertEqual(trial(rows, PROMPT, hot)['host_dispatch']['prefill'], int(not hot))
            dispatch['entries'][0].update(dispatch_count=int(hot), observed_route_mask=str(int(hot)))
            with self.assertRaisesRegex(ValueError, 'dispatch disagrees'):
                trial(rows, PROMPT, hot)
            dispatch['entries'][0]['observed_route_mask'] = str(int(not hot))
            with self.assertRaisesRegex(ValueError, 'inconsistent dispatch'):
                trial(rows, PROMPT, hot)
            rows.insert(5, rows[5])
            with self.assertRaisesRegex(ValueError, 'incomplete C1 trial'):
                trial(rows, PROMPT, hot)

    def test_cold_and_hot(self):
        cold, hot = [trial(fixture(hit), PROMPT, hit) for hit in (False, True)]
        self.assertEqual((cold['computed'], hot['restored']), (2048, 2048))
        self.assertEqual(cold['output_sha256'], hot['output_sha256'])
        for hit in (False, True):
            with self.assertRaises(ValueError):
                trial(fixture(hit), PROMPT, not hit)

    def test_prompt_and_drain_are_required(self):
        for hot in (False, True):
            rows = fixture(hot)
            rows[2]['physical_ids'][0] += 1
            with self.assertRaises(ValueError):
                trial(rows, PROMPT, hot)
            rows = fixture(hot)
            del rows[-2]
            with self.assertRaises(ValueError):
                trial(rows, PROMPT, hot)

    def test_reject_inconsistent_receipts(self):
        for hot in (False, True):
            for index, field in (
                (0, 'prefix_cache_bytes'), (0, 'live_session_cache'), (0, 'context_capacity'),
                (3, 'prefill_calls'), (3, 'cached_tokens'), (3, 'decode_calls'),
                (3, 'ssd_cached_tokens'), (3, 'live_cached_tokens'), (3, 'checkpoint_replayed_tokens'),
                (4, 'ssd_hits'), (4, 'ssd_misses'), (4, 'ssd_errors'),
                (5, 'writes'), (5, 'errors'), (5, 'pending'), (5, 'evictions'), (6, 'exit_code'),
            ):
                rows = fixture(hot)
                rows[index][field] += 1
                with self.subTest(field=field, hot=hot), self.assertRaises(ValueError):
                    trial(rows, PROMPT, hot)


def cohort(hot):
    identity, ready, physical, job, sample, drained, complete = fixture(hot)
    identity.update(users=8, input_kind='physical-token-cohort', cohort_kind='physical-token-cohort',
                    cohort_prompt_tokens=2048, cohort_stride_tokens=2048)
    sample.update(users=8, output_tokens=1024, ssd_hits=8*int(hot), ssd_misses=8*int(not hot),
                  decode_batches=85, decode_batch_rows=680, decode_single_calls=0,
                  decode_service=dict(calls=85, tokens=1024, duration_ns=100))
    drained.update(entries=8, writes=8*int(not hot))
    rows, tokens = [identity, ready], []
    for user in range(8):
        prompt = [user] + PROMPT[1:]
        tokens.extend(prompt)
        rows.extend([dict(physical, user=user, physical_ids=prompt, physical_ids_sha256=digest(prompt)),
                     dict(job, user=user, output_ids=[user]*128)])
    return rows+[sample, drained, complete], tokens


class CohortTest(unittest.TestCase):
    def test_require_matched_restarts_by_user(self):
        cold, tokens = cohort(False)
        hot, _ = cohort(True)
        before = signature(trial(cold, tokens, False, 8))
        self.assertEqual(len(before), 8)
        self.assertEqual(before, signature(trial(hot, tokens, True, 8)))
        hot[3]['output_ids'], hot[17]['output_ids'] = hot[17]['output_ids'], hot[3]['output_ids']
        self.assertNotEqual(before, signature(trial(hot, tokens, True, 8)))

    def test_disallow_duplicate_prompts(self):
        rows, tokens = cohort(False)
        rows[16] = dict(rows[2], user=7)
        tokens[-2048:] = tokens[:2048]
        with self.assertRaisesRegex(ValueError, 'duplicate input'):
            trial(rows, tokens, False, 8)

    def test_no_missing_or_miscounted_user(self):
        for hot in (False, True):
            for index, field in ((0, 'cohort_stride_tokens'), (2, 'user'), (17, 'user'),
                                 (17, 'ssd_cached_tokens'), (17, 'prefill_tokens'),
                                 (17, 'live_cached_tokens'), (17, 'checkpoint_replayed_tokens'),
                                 (18, 'decode_batches'), (18, 'decode_batch_rows'),
                                 (18, 'output_tokens'), (19, 'writes'), (19, 'pending')):
                rows, tokens = cohort(hot)
                rows[index][field] += 1
                with self.subTest(field=field, hot=hot), self.assertRaises(ValueError):
                    trial(rows, tokens, hot, 8)
