# SPDX-License-Identifier: MIT
"""Private initial-target rows from bounded full traces, not GPU provenance.

Reuse the qualified physical-witness and full-wire readers. One-token scope,
exact caller-bound physical inputs and controls are additional data checks.
No model, command, network request, row repair or quality decision occurs here.
"""
import hashlib
import os
from pathlib import Path
import re
import struct

import sampling_trace_reader as wire
import sampling_trace_witness as witness
from .pair import _digest, _row
from .row_math import difference, require

VOCABULARY = 248320


class PrivateInitialRows:
    """Private borrowed evidence owner; printing the object exports no rows.

    _entries includes token IDs, RNG words and raw logits. Never serialize it.
    Only public_summary() and compare_initial() return publishable observations.
    """
    def __init__(self, entries, summary):
        self._entries = entries
        self._summary = summary

    def public_summary(self):
        return dict(self._summary)


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value < 2**64


def _words(raw):
    return [word[0] for word in struct.iter_unpack('<I', raw)]


def _float_bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def read_initial_rows(manifest_path, expected, *, server_sha256, compiled_breakers):
    """Return PRIVATE rows, refusing another case, role, seed, cap or policy.

    expected maps private job IDs to caller-bound dictionaries with exactly:
    label, prompt (physical ID list), request_sha256, cached_tokens.
    compiled_breakers is the exact ordered (head, little-endian tail bytes)
    sequence compiled independently from the caller's tokenizer and strings.
    A string count is not a compiled token-record count.
    Hashes and exit/log fields are checked as data. The outer frozen scope must
    independently authenticate producer identity, GPU/runtime and final inventory.
    """
    require(_digest(server_sha256) and type(expected) is dict and 0 < len(expected) <= 3,
            'initial_expected_binding_invalid')
    require(type(compiled_breakers) in (list, tuple) and
            0 < len(compiled_breakers) <= wire.MAX_BREAKERS and all(
                type(record) is tuple and len(record) == 2 and
                _integer(record[0]) and record[0] < VOCABULARY and
                type(record[1]) is bytes and len(record[1]) % 4 == 0 and
                len(record[1]) <= 80 and all(token < VOCABULARY for token in _words(record[1]))
                for record in compiled_breakers), 'initial_expected_breakers_invalid')
    compiled_breakers = tuple(compiled_breakers)
    labels = set()
    for job, value in expected.items():
        require(_integer(job, 1) and type(value) is dict and set(value) == {
            'label', 'prompt', 'request_sha256', 'cached_tokens'}, 'initial_expected_job_invalid')
        label = value['label']
        require(type(label) is str and re.fullmatch('[a-z0-9-]{1,32}', label) and label not in labels,
                'initial_expected_label_invalid')
        labels.add(label)
        prompt = value['prompt']
        require(type(prompt) is list and 0 < len(prompt) < 262144 and
                all(type(token) is int and 0 <= token < VOCABULARY for token in prompt),
                'initial_expected_prompt_invalid')
        require(_digest(value['request_sha256']) and _integer(value['cached_tokens']) and
                value['cached_tokens'] <= len(prompt), 'initial_expected_input_invalid')
    expected = {job: dict(value, prompt=value['prompt'].copy()) for job, value in expected.items()}
    path = Path(manifest_path)
    bound = witness.bind(path, VOCABULARY)
    require(bound['physical_output_coverage_complete'] and bound['jobs'] == bound['scopes'] ==
            bound['decisions'] == len(expected) and
            bound['server_sha256_as_recorded'] == server_sha256,
            'initial_closed_physical_binding_invalid')
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        try:
            os.stat('sampling-selection.json', dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise RuntimeError('initial_full_trace_has_selection_sidecar')
        raw_manifest = witness.read_private(directory, path.name)
        require(hashlib.sha256(raw_manifest).hexdigest() == bound['manifest_sha256'],
                'initial_manifest_changed_after_binding')
        manifest = witness.document(raw_manifest)
        def read(ref):
            raw = witness.read_private(directory, ref['file'])
            require(hashlib.sha256(raw).hexdigest() == ref['sha256'], 'initial_binding_changed')
            return witness.document(raw)
        physical = {}
        for item in manifest['jobs']:
            w, prompt, output, request = map(read, [item['witness'], item['prompt'], item['output'], item['request']])
            job = w['job_id']
            require(job in expected and job not in physical, 'initial_job_scope_mismatch')
            want = expected[job]
            require(prompt == want['prompt'] and item['request']['sha256'] == want['request_sha256'],
                    'initial_physical_case_mismatch')
            require(type(request) is dict and set(request) == {'model', 'messages', 'max_tokens', 'seed'} and
                    type(request['max_tokens']) is int and request['max_tokens'] == 1 and
                    type(request['seed']) is int and request['seed'] == 42,
                    'initial_request_scope_mismatch')
            require(w['output_token_limit'] == 1 and len(output) <= 1 and
                    all(_integer(w.get(key)) for key in ['cached_tokens', 'live_cached_tokens', 'prefill_tokens', 'prefill_calls']) and
                    w['cached_tokens'] == want['cached_tokens'] and w['live_cached_tokens'] == 0 and
                    w['prefill_tokens'] + w['cached_tokens'] == len(prompt),
                    'initial_cache_or_output_scope_mismatch')
            if w['cached_tokens'] == len(prompt):
                require(w['prefill_tokens'] == w['prefill_calls'] == 0, 'initial_exact_repeat_prefilled')
            physical[job] = dict(witness=w, prompt=prompt, output=output)
        entries = {}
        digest = hashlib.sha256()
        for event in wire.frames(manifest['trace']['file'], digest=digest, dir_fd=directory):
            if event['kind'] != 2:
                continue
            job = event['job_id']
            require(job in physical and job not in entries, 'initial_duplicate_or_extra_decision')
            source = physical[job]
            d, p = event['decision'], event['decision']['policy']
            require(d['kind'] == 1 and not d['deferred'] and not event['flags'] & 2 and
                    event['position_before'] == len(source['prompt']) and event['reserved_tokens'] == 1,
                    'initial_target_position_or_role_invalid')
            chosen = source['output'][0] if source['output'] else source['witness']['terminal_token']
            require(d['token'] == chosen and 0 <= d['token'] < VOCABULARY,
                    'initial_chosen_token_physical_mismatch')
            require(d['rng_before'] == 42 and p['seed_bits'] == 42 and
                    p['temperature_bits'] == _float_bits(1) and p['top_k_bits'] == 20 and
                    p['top_p_bits'] == _float_bits(.95) and p['min_p_bits'] == 0 and p['min_keep'] == 0 and
                    p['repeat_penalty_bits'] == _float_bits(1) and p['repeat_last_n'] == 64 and
                    p['frequency_penalty_bits'] == p['presence_penalty_bits'] == 0 and
                    p.get('dry') == [_float_bits(1), _float_bits(1.75), 8, 64],
                    'initial_sampling_policy_mismatch')
            require(tuple(d['breakers']) == compiled_breakers, 'initial_compiled_breakers_mismatch')
            require(not len(d['logit_ids']) and not len(d['allowed']) and not len(d['bias_bits']) and
                    not len(d['proposal_ids']), 'initial_remapped_masked_or_proposal_input')
            require(_words(d['history']) == source['prompt'][-64:] and
                    _words(d['dry_history']) == source['prompt'][-64:], 'initial_prompt_history_mismatch')
            raw = bytes(d['logits_bits'])
            _row(raw)  # Fixed F32 shape, little endian, all finite.
            entries[job] = dict(label=expected[job]['label'], raw=raw, decision=d, flags=event['flags'],
                prompt=source['prompt'], request_sha256=expected[job]['request_sha256'])
        require(digest.hexdigest() == bound['trace_sha256'] and set(entries) == set(expected),
                'initial_trace_changed_or_target_missing')
    finally:
        os.close(directory)
    summary = dict(classification='OFFLINE-INITIAL-ROW-DATA-NOT-INFERENCE',
        initial_rows=len(entries), complete_physical_data_binding=True,
        trace_sha256=bound['trace_sha256'], manifest_sha256=bound['manifest_sha256'],
        source_GPU_or_final_inventory_authenticated=False, original_entropy_or_neural_state_restored=False,
        numerical_equivalence_or_quality_claimed=False, raw_token_row_or_RNG_exported=False)
    return PrivateInitialRows(entries, summary)


def compare_initial(left, left_job, right, right_job):
    """Return numeric observations; differences never become a quality veto."""
    require(isinstance(left, PrivateInitialRows) and isinstance(right, PrivateInitialRows),
            'initial_rows_owner_required')
    require(_integer(left_job, 1) and _integer(right_job, 1) and
            left_job in left._entries and right_job in right._entries, 'initial_comparison_job_invalid')
    a, b = left._entries[left_job], right._entries[right_job]
    require(a['prompt'] == b['prompt'] and a['request_sha256'] == b['request_sha256'],
            'initial_comparison_case_mismatch')
    ignore = {'logits_bits', 'token', 'rng_after'}
    controls = all(a['decision'][key] == b['decision'][key] for key in a['decision'] if key not in ignore)
    require(controls and a['flags'] == b['flags'], 'initial_comparison_controls_or_history_mismatch')
    return dict(classification='OFFLINE-INITIAL-ROW-COMPARISON-NOT-INFERENCE',
        same_physical_case_and_sampling_inputs=True, raw_row_bit_equal=a['raw'] == b['raw'],
        raw_row_difference=difference(_row(a['raw']), _row(b['raw'])),
        left_row_sha256=hashlib.sha256(a['raw']).hexdigest(),
        right_row_sha256=hashlib.sha256(b['raw']).hexdigest(),
        chosen_token_equal=a['decision']['token'] == b['decision']['token'],
        RNG_after_equal=a['decision']['rng_after'] == b['decision']['rng_after'],
        source_GPU_or_final_inventory_authenticated=False, quality_fix_claimed=False,
        original_terminal_state_or_earlier_generation_replayed=False, raw_token_row_or_RNG_exported=False)
