# SPDX-License-Identifier: MIT
"""Asymmetric fault/cancellation cases; no model, GPU or Harbor execution."""
import copy
import unittest

from mini_executor_outcomes import classify, UnclassifiedExecutorOutcome


def evidence():
    phase = dict(calls=3, tokens=12, duration_ns=100, failed_calls=0)
    first = dict(ready=True, backend=dict(state='READY', native_batch_capacity=1),
        scheduler=dict(max_active=1, active=0, queued=0, cancelled=0,
            output_validation_errors=0, executor=dict(phase='none',
                prefill_started=3, prefill_returned=3, decode_started=3, decode_returned=3,
                cancel_during_prefill=0, cancel_during_decode=0)),
        throughput=dict(prefill=copy.deepcopy(phase), decode=copy.deepcopy(phase)),
        diagnostics=dict(enabled=True, valid=True, prefill=copy.deepcopy(phase),
                         decode=copy.deepcopy(phase)))
    last = copy.deepcopy(first)
    last['scheduler']['cancelled'] = 1
    last['scheduler']['executor'].update(decode_started=4, decode_returned=4, cancel_during_decode=1)
    last['throughput']['decode'].update(calls=4, duration_ns=120, failed_calls=1)
    last['diagnostics']['decode']['failed_calls'] = 1
    native = dict(passed=False, exception_info=dict(exception_type='AgentTimeoutError'))
    return first, last, native


class Outcomes(unittest.TestCase):
    def test_single_native_timeout_keeps_the_failure_and_original_counters(self):
        args = evidence()
        original = copy.deepcopy(args)
        row = classify(*args)
        self.assertEqual(row['classification'], 'one_decode_cancellation_at_native_agent_timeout')
        self.assertEqual(row['original_failed_calls'], dict(prefill=0, decode=1))
        self.assertFalse(row['native_passed'])
        self.assertFalse(row['quality_verdict_changed'])
        self.assertEqual(args, original)

    def test_native_reward_zero_alone_does_not_stop_executor_qualification(self):
        before, _, _ = evidence()
        for native in (dict(passed=False, exception_info=None), dict(passed=True, exception_info=None)):
            row = classify(before, copy.deepcopy(before), native)
            self.assertEqual(row['classification'], 'no_failed_executor_call')
            self.assertIs(row['native_passed'], native['passed'])

    def test_backend_fault_coincident_with_cancel_still_refuses(self):
        for field in ('ready', 'state'):
            args = evidence()
            if field == 'ready': args[1]['ready'] = False
            else: args[1]['backend']['state'] = 'BROKEN'
            with self.subTest(field=field), self.assertRaises(UnclassifiedExecutorOutcome):
                classify(*args)

    def test_unclassified_or_inconsistent_outcomes_refuse(self):
        def mutate(after, native, case):
            if case == 'prefill_failure':
                for owner in ('throughput', 'diagnostics'): after[owner]['prefill']['failed_calls'] = 1
            elif case == 'two_decode_failures':
                for owner in ('throughput', 'diagnostics'): after[owner]['decode']['failed_calls'] = 2
            elif case == 'no_cancel': after['scheduler']['cancelled'] = 0
            elif case == 'no_dispatch_cancel': after['scheduler']['executor']['cancel_during_decode'] = 0
            elif case == 'wrong_native_exception': native['exception_info']['exception_type'] = 'BadRequestError'
            elif case == 'native_passed': native['passed'] = True
            elif case == 'clock_invalid': after['diagnostics']['valid'] = False
            elif case == 'output_invalid': after['scheduler']['output_validation_errors'] = 1
            elif case == 'dispatch_inflight': after['scheduler']['executor']['decode_started'] += 1
            elif case == 'owner_active': after['scheduler']['active'] = 1
            elif case == 'ledger_mismatch': after['diagnostics']['decode']['failed_calls'] = 0
            elif case == 'C8': after['scheduler']['max_active'] = 8
            elif case == 'missing': del after['scheduler']['executor']['decode_returned']
            elif case == 'bool_counter': after['throughput']['decode']['failed_calls'] = True
            elif case == 'bool_capacity': after['backend']['native_batch_capacity'] = True
            elif case == 'malformed_exception': native['exception_info'] = 'not a native exception'
            elif case == 'regressed_counter': after['throughput']['decode']['calls'] = 2
        cases = ('prefill_failure', 'two_decode_failures', 'no_cancel', 'no_dispatch_cancel',
            'wrong_native_exception', 'native_passed', 'clock_invalid', 'output_invalid',
            'dispatch_inflight', 'owner_active', 'ledger_mismatch', 'C8', 'missing',
            'bool_counter', 'bool_capacity', 'malformed_exception', 'regressed_counter')
        for case in cases:
            before, after, native = evidence()
            mutate(after, native, case)
            with self.subTest(case=case), self.assertRaises(UnclassifiedExecutorOutcome):
                classify(before, after, native)


if __name__ == '__main__':
    unittest.main(verbosity=2)
