#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay selected C17 Qwen conditional decisions, RNG and emitted token order.

Uses an explicitly supplied HOST C17 diagnostic library. No model, device,
request execution, response repair or benchmark parser is involved. A passing
replay does not verify the final writer I/O receipt or qualify model inference.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import struct
import stat
import sys

import sampling_trace_reader as wire

U32, U64, Size, Float = C.c_uint32, C.c_uint64, C.c_size_t, C.c_float
P32, PF, P8 = C.POINTER(U32), C.POINTER(Float), C.POINTER(C.c_uint8)


class Policy(C.Structure):
    _fields_ = [('temperature', Float), ('top_k', C.c_int32), ('top_p', Float),
                ('min_p', Float), ('min_keep', Size), ('seed', C.c_int64),
                ('repeat_penalty', Float), ('repeat_last_n', Size),
                ('frequency_penalty', Float), ('presence_penalty', Float)]


class Penalty(C.Structure):
    _fields_ = [('token', U32), ('generated_count', U32), ('repeated', U32)]


class Dry(C.Structure):
    _fields_ = [('abi_version', U32), ('struct_bytes', U32), ('multiplier', Float),
                ('base', Float), ('allowed_length', U32), ('penalty_last_n', U32)]


class Breaker(C.Structure):
    _fields_ = [('head', U32), ('tail_count', U32), ('tail', U32 * 20)]


class History(C.Structure):
    _fields_ = [('spans', P32 * 2), ('counts', Size * 2)]


class Observation(C.Structure):
    _fields_ = [('abi_version', U32), ('struct_bytes', U32), ('kind', C.c_int),
                ('token', U32), ('accepted', U32), ('deferred', U32),
                ('rng_before', U64), ('rng_after', U64), ('logits', PF),
                ('logit_count', Size), ('logit_ids', P32), ('allowed', P8),
                ('allowed_count', Size), ('history', P32), ('history_count', Size),
                ('penalties', C.POINTER(Penalty)), ('penalty_count', Size),
                ('proposal_ids', P32), ('proposal_probabilities', PF),
                ('proposal_count', Size), ('proposal_token', U32),
                ('proposal_probability', Float)]


class Controls(C.Structure):
    _fields_ = [('abi_version', U32), ('struct_bytes', U32), ('policy', Policy),
                ('dry', C.POINTER(Dry)), ('breakers', C.POINTER(Breaker)),
                ('breaker_count', Size), ('logit_bias', PF), ('logit_bias_count', Size),
                ('dry_history', History)]


class Result(C.Structure):
    _fields_ = [('token', U32), ('accepted', U32), ('rng', U64),
                ('selected_probability', C.c_double), ('support_count', U64)]


STATUS = ('ok', 'invalid_observation', 'resource_limit', 'numerical_refusal',
          'draw_token_mismatch', 'rng_mismatch', 'acceptance_mismatch',
          'proposal_mismatch', 'deferred')


def f32(target, field, bits):
    C.memmove(C.addressof(target) + getattr(type(target), field).offset,
              struct.pack('<I', bits), 4)


class Bridge:
    def __init__(self, library):
        wire.require(sys.byteorder == 'little', 'unsupported_host_byte_order')
        self.library = C.CDLL(str(library.resolve()))
        self.layout = self.library.lie_trace_replay_layout
        self.layout.argtypes = [C.POINTER(Size), Size]
        self.layout.restype = Size
        expected = [C.sizeof(t) for t in (Observation, Controls, Policy, Penalty,
                    Dry, Breaker, History, Result)]
        expected += [Observation.rng_before.offset, Observation.logits.offset,
                     Observation.proposal_probability.offset, Controls.policy.offset,
                     Controls.dry_history.offset, Policy.seed.offset, Policy.repeat_last_n.offset]
        actual = (Size * len(expected))()
        wire.require(self.layout(actual, len(actual)) == len(expected) and
                     list(actual) == expected, 'replay_binding_layout_mismatch')
        self.call = self.library.lie_trace_replay_decision
        self.call.argtypes = [Size, C.POINTER(Observation), C.POINTER(Controls), C.POINTER(Result)]
        self.call.restype = C.c_int

    def replay(self, vocabulary, decision):
        # Owners survive the synchronous call; C retains no borrowed pointer.
        owners = []

        def array(view, element):
            wire.require(len(view) % C.sizeof(element) == 0, 'binding_array_length')
            count = len(view) // C.sizeof(element)
            if not count:
                return None, 0
            value = (element * count).from_buffer_copy(view)
            owners.append(value)
            return value, count

        d, c, p = Observation(), Controls(), Policy()
        d.abi_version, d.struct_bytes = 1, C.sizeof(d)
        c.abi_version, c.struct_bytes = 2, C.sizeof(c)
        for field in ('kind', 'token', 'accepted', 'deferred', 'rng_before', 'rng_after', 'proposal_token'):
            setattr(d, field, decision[field])
        f32(d, 'proposal_probability', decision['proposal_probability_bits'])
        for field, key, element, pointer, count_field in (
            ('logits', 'logits_bits', Float, PF, 'logit_count'),
            ('logit_ids', 'logit_ids', U32, P32, None),
            ('allowed', 'allowed', C.c_uint8, P8, 'allowed_count'),
            ('history', 'history', U32, P32, 'history_count'),
            ('penalties', 'penalties', Penalty, C.POINTER(Penalty), 'penalty_count'),
            ('proposal_ids', 'proposal_ids', U32, P32, 'proposal_count'),
            ('proposal_probabilities', 'proposal_probability_bits_array', Float, PF, None)):
            value, count = array(decision[key], element)
            setattr(d, field, C.cast(value, pointer) if value is not None else pointer())
            if count_field:
                setattr(d, count_field, count)
        policy = decision['policy']
        wire.require(policy['min_keep'] <= Size(-1).value and
                     policy['repeat_last_n'] <= Size(-1).value, 'binding_size_limit')
        for field in ('temperature', 'top_p', 'min_p', 'repeat_penalty',
                      'frequency_penalty', 'presence_penalty'):
            f32(p, field, policy[field + '_bits'])
        p.top_k = C.c_int32(policy['top_k_bits']).value
        p.min_keep, p.seed, p.repeat_last_n = policy['min_keep'], C.c_int64(policy['seed_bits']).value, policy['repeat_last_n']
        c.policy = p
        if 'dry' in policy:
            dry = Dry(1, C.sizeof(Dry))
            f32(dry, 'multiplier', policy['dry'][0])
            f32(dry, 'base', policy['dry'][1])
            dry.allowed_length, dry.penalty_last_n = policy['dry'][2:]
            owners.append(dry)
            c.dry = C.pointer(dry)
        if decision['breakers']:
            breakers = (Breaker * len(decision['breakers']))()
            for entry, (head, tail) in zip(breakers, decision['breakers']):
                values = list(struct.unpack('<' + 'I' * (len(tail) // 4), tail))
                entry.head, entry.tail_count = head, len(values)
                for index, value in enumerate(values):
                    entry.tail[index] = value
            owners.append(breakers)
            c.breakers, c.breaker_count = breakers, len(breakers)
        bias, count = array(decision['bias_bits'], Float)
        if bias is not None:
            c.logit_bias, c.logit_bias_count = C.cast(bias, PF), count
        history, count = array(decision['dry_history'], U32)
        if history is not None:
            c.dry_history.spans[0], c.dry_history.counts[0] = history, count
        result = Result()
        status = self.call(vocabulary, C.byref(d), C.byref(c), C.byref(result))
        wire.require(0 <= status < len(STATUS), 'invalid_replay_status')
        return status, result


def next_random(state):
    """Independent xorshift64* controller seed step, including the mixed word."""
    mask = (1 << 64) - 1
    value = state or 0x9e3779b97f4a7c15
    value ^= value >> 12
    value ^= (value << 25) & mask
    value ^= value >> 27
    value &= mask
    return value, (value * 0x2545f4914f6cdd1d) & mask


def words(view):
    return list(struct.unpack('<' + 'I' * (len(view) // 4), view))


def configuration(decision):
    digest = hashlib.sha256(json.dumps(decision['policy'], sort_keys=True).encode())
    digest.update(struct.pack('<QQ', len(decision['bias_bits']), len(decision['breakers'])))
    digest.update(decision['bias_bits'])
    for head, tail in decision['breakers']:
        digest.update(struct.pack('<II', head, len(tail)))
        digest.update(tail)
    return digest.digest()


def proposal_signature(decision):
    return (bytes(decision['proposal_ids']), bytes(decision['proposal_probability_bits_array']),
            decision['proposal_token'], decision['proposal_probability_bits'])


def private_bytes(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as source:
        info = os.fstat(source.fileno())
        wire.require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and
                     not info.st_mode & 0o077 and info.st_nlink == 1 and
                     0 < info.st_size <= limit, 'private_prompt_file_required')
        data = source.read(limit + 1)
        wire.require(len(data) == info.st_size, 'prompt_file_changed')
        return data


def initial_prompts(path, vocabulary):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            wire.require(key not in result, 'duplicate_prompt_manifest_key')
            result[key] = value
        return result
    try:
        manifest = json.loads(private_bytes(path, 16 * 1024**2), object_pairs_hook=unique)
        wire.require(isinstance(manifest, dict) and set(manifest) == {'schema', 'jobs'} and
                     manifest['schema'] == 'synapse-lie.trace-initial-prompts.v1' and
                     isinstance(manifest['jobs'], list) and len(manifest['jobs']) <= 65536,
                     'invalid_prompt_manifest')
        result, total = {}, 0
        for entry in manifest['jobs']:
            wire.require(isinstance(entry, dict) and set(entry) == {'job_id', 'file', 'sha256'},
                         'invalid_prompt_manifest')
            job = entry['job_id']
            name, digest = entry['file'], entry['sha256']
            wire.require(type(job) is int and 0 < job < 2**64 and job not in result and
                         isinstance(name, str) and name and '\0' not in name and Path(name).name == name and
                         name not in ('.', '..') and isinstance(digest, str) and len(digest) == 64 and
                         all(c in '0123456789abcdef' for c in digest), 'invalid_prompt_manifest')
            data = private_bytes(path.parent / name, 16 * 1024**2)
            wire.require(hashlib.sha256(data).hexdigest() == digest, 'prompt_sha256_mismatch')
            tokens = json.loads(data)
            wire.require(isinstance(tokens, list) and 0 < len(tokens) <= wire.MAX_ARRAY and
                         all(type(token) is int and 0 <= token < vocabulary for token in tokens),
                         'invalid_prompt_ids')
            total += len(tokens)
            wire.require(total <= 4 * wire.MAX_ARRAY, 'prompt_manifest_budget')
            result[job] = tokens
        return result
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise wire.InvalidTrace('invalid_prompt_manifest') from None


class TerminalPolicy:
    """Check selected EOS omission against a separately bound private policy.

    The caller must establish tokenizer/HTTP-witness provenance. This class
    checks the supplied predicate and metadata, not their model origin.
    """
    def __init__(self, path, vocabulary):
        def unique(pairs):
            result = {}
            for key, value in pairs:
                wire.require(key not in result, 'invalid_terminal_policy')
                result[key] = value
            return result
        try:
            raw = json.loads(private_bytes(path, 4 * 1024**2), object_pairs_hook=unique)
            wire.require(isinstance(raw, dict) and set(raw) == {'schema', 'vocabulary', 'stop_ids', 'jobs'} and
                         raw['schema'] == 'synapse-lie.trace-terminal-policy.v1' and
                         type(raw['vocabulary']) is int and raw['vocabulary'] == vocabulary,
                         'invalid_terminal_policy')
            ids, jobs = raw['stop_ids'], raw['jobs']
            wire.require(isinstance(ids, list) and 0 < len(ids) <= 64 and
                         all(type(token) is int and 0 <= token < vocabulary for token in ids) and
                         len(set(ids)) == len(ids) and isinstance(jobs, list) and 0 < len(jobs) <= 65536,
                         'invalid_terminal_policy')
            self.stop_ids = set(ids)
            self.expected = {}
            self.seen, self.stopped = set(), {}
            for job in jobs:
                wire.require(isinstance(job, dict) and set(job) == {'job_id', 'terminal_token'},
                             'invalid_terminal_policy')
                key, terminal = job['job_id'], job['terminal_token']
                wire.require(type(key) is int and 0 < key < 2**64 and key not in self.expected and
                             (terminal is None or (type(terminal) is int and terminal in self.stop_ids)),
                             'invalid_terminal_policy')
                self.expected[key] = terminal
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise wire.InvalidTrace('invalid_terminal_policy') from None

    def begin(self, job):
        wire.require(job in self.expected and job not in self.stopped, 'terminal_job_mismatch')

    def outcome(self, job, candidates, tokens, stopped):
        self.seen.add(job)
        if stopped:
            terminal = self.expected[job]
            # The selected Qwen controller checks target/verification EOS
            # before publication, including an EOS residual on rejection.
            matches = [row for row in candidates if row and row[:-1] == tokens and
                       row[-1] == terminal and row[-1] in self.stop_ids and
                       not any(token in self.stop_ids for token in row[:-1])]
            wire.require(bool(matches), 'selected_terminal_mismatch')
            self.stopped[job] = terminal
        else:
            wire.require(not any(token in self.stop_ids for row in candidates for token in row),
                         'selected_stop_not_reported')

    def complete(self):
        return (self.seen == set(self.expected) and
                self.stopped == {job: token for job, token in self.expected.items() if token is not None})


def replay(path, library, vocabulary, prompt_manifest=None, *, terminal_policy=None):
    wire.require(type(vocabulary) is int and 0 < vocabulary <= wire.MAX_ARRAY, 'vocabulary_limit')
    bridge = Bridge(library)
    prompts = initial_prompts(prompt_manifest, vocabulary) if prompt_manifest is not None else None
    terminal = TerminalPolicy(terminal_policy, vocabulary) if terminal_policy is not None else None
    used_prompts = set()
    opened, root_rng, pending, dry_states = {}, {}, {}, {}
    history_ids = 0
    count = {'target': 0, 'proposal': 0, 'verification': 0, 'deferred': 0,
             'deferred_associations': 0, 'scopes': 0, 'emitted_tokens': 0, 'coverage_gaps': 0,
             'draft_seed_transitions': 0, 'proposal_bindings': 0,
             'implicit_pointmass_verifications': 0, 'dry_history_checks': 0,
             'initial_histories_bootstrapped': 0}
    footer = None
    for event in wire.frames(path):
        kind = event['kind']
        if kind == 255:
            footer = event
            continue
        key = event['job_id'], bytes(event['identity'])
        if kind == 3:
            count['coverage_gaps'] += 1
            continue
        if kind == 1:
            wire.require(key[0] and key[1] and key not in opened and len(opened) < 8,
                         'invalid_scope_begin')
            wire.require(0 < event['reserved_tokens'] <= 32, 'scope_reservation_limit')
            wire.require(key in root_rng or len(root_rng) < 65536, 'job_limit')
            if terminal is not None:
                terminal.begin(key[0])
            opened[key] = {'before': event['position_before'], 'reserved': event['reserved_tokens'],
                           'flags': event['flags'], 'confirmed': [], 'correction': None,
                           'draft_rng': None, 'stochastic': True, 'proposals': [],
                           'verifications': 0, 'observed': 0, 'seeded': False, 'head': False}
            count['scopes'] += 1
            continue
        wire.require(key in opened, 'event_without_scope')
        scope = opened[key]
        wire.require((event['position_before'], event['reserved_tokens'], event['flags']) ==
                     (scope['before'], scope['reserved'], scope['flags']), 'scope_metadata_mismatch')
        if kind == 2:
            d = event['decision']
            status, result = bridge.replay(vocabulary, d)
            wire.require(status in (0, 8), STATUS[status])
            scope['observed'] += 1
            count[{1: 'target', 2: 'proposal', 3: 'verification'}[d['kind']]] += 1
            stochastic = ((d['policy']['temperature_bits'] & 0x7fffffff) != 0 and
                          (d['policy']['top_k_bits'] != 1 or d['policy']['min_keep'] > 1))
            scope['stochastic'] &= stochastic
            fingerprint = configuration(d)
            observed_history = words(d['dry_history'])
            dry_options = d['policy'].get('dry', [0, 0, 0, 0])
            limit = dry_options[3] if dry_options[0] & 0x7fffffff else 0
            if key not in dry_states:
                wire.require(d['kind'] == 1, 'history_without_anchor')
                if prompts is not None:
                    wire.require(key[0] in prompts, 'initial_prompt_missing')
                    tokens = prompts[key[0]]
                    wire.require(scope['before'] == len(tokens), 'initial_prompt_position_mismatch')
                    wire.require(observed_history == (tokens[-limit:] if limit else []),
                                 'initial_dry_history_mismatch')
                    used_prompts.add(key[0])
                history_ids += len(observed_history)
                wire.require(history_ids <= 4 * wire.MAX_ARRAY, 'history_budget')
                dry_states[key] = {'fingerprint': fingerprint, 'ids': observed_history, 'limit': limit}
                count['initial_histories_bootstrapped'] += 1
            state = dry_states[key]
            wire.require(state['fingerprint'] == fingerprint and state['limit'] == limit,
                         'sampler_configuration_changed')
            if 'root_before' not in scope:
                scope['root_before'] = state['ids']
            def tail(values):
                return values[-limit:] if limit else []
            if d['kind'] == 1:
                wire.require(not scope['head'], 'multiple_target_heads')
                scope['head'] = True
                expected_history = scope['root_before']
            elif d['kind'] == 2:
                wire.require(scope['confirmed'], 'proposal_without_anchor')
                prior = [row[2] for row in scope['proposals']]
                expected_history = tail(scope['root_before'] + [scope['confirmed'][0]] + prior)
            else:
                expected_history = tail(scope['root_before'] + scope['confirmed'])
            wire.require(observed_history == expected_history, 'dry_history_mismatch')
            count['dry_history_checks'] += 1
            if d['kind'] == 2:
                wire.require(len(scope['proposals']) < 32, 'proposal_count_limit')
                if not scope['seeded']:
                    wire.require(key in root_rng and stochastic, 'proposal_without_seed_source')
                    root_rng[key], draft_seed = next_random(root_rng[key])
                    wire.require(d['rng_before'] == draft_seed, 'draft_seed_mismatch')
                    scope['seeded'] = True
                    count['draft_seed_transitions'] += 1
                wire.require(scope['draft_rng'] in (None, d['rng_before']), 'draft_rng_discontinuity')
                scope['draft_rng'] = result.rng
                scope['proposals'].append(proposal_signature(d))
                continue
            if d['kind'] == 3:
                wire.require(scope['verifications'] < 32, 'verification_count_limit')
                if stochastic and not scope['seeded']:
                    # The selected sampled controller always draws a neural
                    # proposal first. Missing it is a coverage gap, never proof.
                    count['coverage_gaps'] += 1
                    if key in root_rng:
                        root_rng[key], _ = next_random(root_rng[key])
                    scope['seeded'] = True
                index = scope['verifications']
                if index < len(scope['proposals']):
                    wire.require(proposal_signature(d) == scope['proposals'][index],
                                 'verification_proposal_mismatch')
                    count['proposal_bindings'] += 1
                else:
                    wire.require(len(d['proposal_ids']) == 4 and
                                 words(d['proposal_ids']) == [d['proposal_token']] and
                                 words(d['proposal_probability_bits_array']) == [0x3f800000],
                                 'unobserved_nonpointmass_proposal')
                    count['implicit_pointmass_verifications'] += 1
                scope['verifications'] += 1
            wire.require(root_rng.get(key, d['rng_before']) == d['rng_before'], 'root_rng_discontinuity')
            root_rng[key] = result.rng
            if status == 8:
                count['deferred'] += 1
                if key not in pending:
                    count['coverage_gaps'] += 1
                else:
                    wire.require(pending[key] == d['token'], 'deferred_token_mismatch')
                    count['deferred_associations'] += 1
                    del pending[key]
                scope['confirmed'].append(d['token'])
            elif d['kind'] == 1:
                pending.pop(key, None)
                scope['confirmed'].append(result.token)
            elif result.accepted:
                scope['confirmed'].append(result.token)
            else:
                pending[key] = result.token
                scope['correction'] = result.token
        elif kind == 4:
            outcome = event['outcome']
            tokens = list(struct.unpack('<' + 'I' * outcome['emitted'], outcome['tokens']))
            wire.require(all(token < vocabulary for token in tokens), 'emitted_token_range')
            wire.require(outcome['position'] == scope['before'] + outcome['emitted'] and
                         outcome['emitted'] <= scope['reserved'], 'outcome_position_mismatch')
            wire.require(outcome['accepted'] <= outcome['drafted'], 'outcome_draft_count_mismatch')
            wire.require(outcome['stop'] in (0, 1), 'outcome_stop_flag')
            if event['status'] or outcome['status'] or not scope['observed'] or scope['flags'] & 2:
                count['coverage_gaps'] += 1
            else:
                expected = [scope['confirmed']]
                if scope['correction'] is not None:
                    expected.append(scope['confirmed'] + [scope['correction']])
                if terminal is not None:
                    terminal.outcome(key[0], expected, tokens, bool(outcome['stop']))
                if outcome['stop']:
                    expected += [row[:-1] for row in expected if row]
                    pending.pop(key, None)
                if tokens not in expected:
                    if scope['stochastic']:
                        raise wire.InvalidTrace('emitted_tokens_mismatch')
                    count['coverage_gaps'] += 1
            if key in dry_states:
                state = dry_states[key]
                history_ids -= len(state['ids'])
                state['ids'] = (state['ids'] + tokens)[-state['limit']:] if state['limit'] else []
                history_ids += len(state['ids'])
                wire.require(history_ids <= 4 * wire.MAX_ARRAY, 'history_budget')
            count['emitted_tokens'] += len(tokens)
            del opened[key]
    wire.require(footer is not None, 'missing_footer')
    complete = bool(footer['complete_claim']) and not opened and not count['coverage_gaps']
    initial_checked = prompts is not None and used_prompts == set(prompts)
    if prompts is not None and not initial_checked:
        complete = False
    return {'schema': 'synapse-lie.sampling-trace-conditional-replay.v1',
            'controller_contract': 'selected-C17-Qwen-cached-vector',
            'framing_valid': True, 'decision_replay_passed': True,
            'conditional_and_emission_coverage_complete': complete,
            'footer_complete_claim': bool(footer['complete_claim']), 'counts': count,
            'unclosed_scopes': len(opened), 'initial_prompt_history_checked': initial_checked,
            'ordinary_penalty_history_reconstructed': False, 'grammar_mask_reconstructed': False,
            'stop_token_semantics_checked': bool(complete and terminal is not None and terminal.complete()),
            'stop_predicate_provenance_verified': False,
            'final_io_receipt_checked': False,
            'qualified_inference': False, 'new_model_forward': False, 'GPU_used': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--library', required=True, type=Path)
    parser.add_argument('--vocab', required=True, type=int)
    parser.add_argument('--initial-prompts', type=Path,
                        help='Private hash-bound physical prompt manifest; required to verify initial DRY history')
    parser.add_argument('--terminal-policy', type=Path,
                        help='Private tokenizer stop IDs and retired terminal metadata; caller must verify provenance')
    args = parser.parse_args()
    try:
        result = replay(args.trace, args.library, args.vocab, args.initial_prompts,
                        terminal_policy=args.terminal_policy)
    except (wire.InvalidTrace, OSError, MemoryError, AttributeError) as error:
        category = str(error) if isinstance(error, wire.InvalidTrace) else (
            'resource_limit' if isinstance(error, MemoryError) else 'binding_or_io_error')
        print(json.dumps({'decision_replay_passed': False, 'error': category,
                          'qualified_inference': False}))
        return 1
    print(json.dumps(result))
    return 0 if (result['conditional_and_emission_coverage_complete'] and
                 (args.terminal_policy is None or result['stop_token_semantics_checked'])) else 2


if __name__ == '__main__':
    raise SystemExit(main())
