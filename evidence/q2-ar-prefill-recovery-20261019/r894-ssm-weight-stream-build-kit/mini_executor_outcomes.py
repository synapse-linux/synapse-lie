# SPDX-License-Identifier: MIT
"""Separate a strictly observed C1 timeout cancellation from executor faults.

This is LIE qualification orchestration, not a Harbor patch or numerical policy.
Original phase counters and native verdicts are returned/retained unchanged.
The C17 inference contract promotes any non-cancellation row failure to a failed
dispatch and poisons the core. A healthy, quiescent owner is therefore required
in addition to matching one decode failure with one in-dispatch cancellation.
"""


class UnclassifiedExecutorOutcome(ValueError):
    """Missing, inconsistent or unsafe evidence must stop the window."""


def _require(condition, reason):
    if not condition:
        raise UnclassifiedExecutorOutcome(reason)


def _count(value):
    _require(type(value) is int and 0 <= value <= (1 << 64) - 1,
             'invalid_counter')
    return value


def _delta(before, after, key):
    a, b = _count(before[key]), _count(after[key])
    _require(b >= a, 'counter_regressed')
    return b - a


def classify(before, after, native_result):
    """Return an operational continuation decision; never a quality PASS.

The sole exceptional continuation is ONE cancelled decode at an original
AgentTimeoutError. Prefill failures, clock failures, faults coincident with
cancellation, inconsistent counters and all unclassified cases still refuse.
"""
    try:
        for snapshot in (before, after):
            _require(snapshot['ready'] is True and
                     snapshot['backend']['state'] == 'READY', 'backend_not_ready')
            _require(_count(snapshot['backend']['native_batch_capacity']) == 1 and
                     _count(snapshot['scheduler']['max_active']) == 1, 'not_qualified_C1')
            _require(_count(snapshot['scheduler']['active']) == 0 and
                     _count(snapshot['scheduler']['queued']) == 0 and
                     snapshot['scheduler']['executor']['phase'] == 'none',
                     'owner_not_quiescent')
            _require(snapshot['diagnostics']['enabled'] is True and
                     snapshot['diagnostics']['valid'] is True, 'invalid_clock_diagnostics')
        _require(type(native_result['passed']) is bool, 'invalid_native_verdict')
        executor_before = before['scheduler']['executor']
        executor_after = after['scheduler']['executor']
        failures, calls = {}, {}
        for phase in ('prefill', 'decode'):
            for executor in (executor_before, executor_after):
                _require(_count(executor[phase + '_started']) ==
                         _count(executor[phase + '_returned']), 'incomplete_dispatch_snapshot')
            counters = before['throughput'][phase], after['throughput'][phase]
            failures[phase] = _delta(*counters, 'failed_calls')
            calls[phase] = _delta(*counters, 'calls')
            for key in ('tokens', 'duration_ns'):
                _delta(*counters, key)
            _require(failures[phase] <= calls[phase], 'failures_exceed_calls')
            _require(failures[phase] == _delta(before['diagnostics'][phase],
                     after['diagnostics'][phase], 'failed_calls'), 'phase_ledgers_disagree')
            starts = _delta(executor_before, executor_after, phase + '_started')
            returns = _delta(executor_before, executor_after, phase + '_returned')
            _require(starts == returns == calls[phase], 'unretired_or_inconsistent_dispatch')
        errors = _delta(before['scheduler'], after['scheduler'], 'output_validation_errors')
        _require(errors == 0, 'output_validation_failure')
        cancels = _delta(before['scheduler'], after['scheduler'], 'cancelled')
        cancel_decode = _delta(executor_before, executor_after, 'cancel_during_decode')
        cancel_prefill = _delta(executor_before, executor_after, 'cancel_during_prefill')
        exception = native_result.get('exception_info')
        _require(exception is None or isinstance(exception, dict), 'invalid_native_exception')
        exception_type = exception.get('exception_type') if isinstance(exception, dict) else None
        _require(exception is None or type(exception_type) is str, 'invalid_native_exception')
        if not any(failures.values()):
            classification = 'no_failed_executor_call'
        else:
            _require(failures == {'prefill': 0, 'decode': 1}, 'unclassified_phase_failure')
            _require(cancels == cancel_decode == 1 and cancel_prefill == 0,
                     'not_one_matching_decode_cancellation')
            _require(native_result['passed'] is False and exception_type == 'AgentTimeoutError',
                     'not_an_original_agent_timeout')
            classification = 'one_decode_cancellation_at_native_agent_timeout'
        return dict(allowed_to_continue=True, classification=classification,
            original_failed_calls=failures, original_cancelled_jobs=cancels,
            original_cancel_during_decode=cancel_decode,
            original_cancel_during_prefill=cancel_prefill,
            native_passed=native_result['passed'], native_exception_type=exception_type,
            quality_verdict_changed=False, counters_rewritten=False,
            scope='C1 owned dispatch outcomes; expected cancellation is not a hardware-fault waiver')
    except (KeyError, TypeError, IndexError) as error:
        raise UnclassifiedExecutorOutcome('missing_or_invalid_outcome_evidence') from error
