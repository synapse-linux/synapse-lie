#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic conditional-law transport and tampering checks; never inference."""
import json
import ctypes as C
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/qualification'))
import sampling_trace_reader as wire
import sampling_trace_replay as replay


def rewrite(source, target, kind, occurrence, mutate):
    data = bytearray(source.read_bytes())
    at, found = 48, 0
    while at < len(data):
        count = struct.unpack_from('<Q', data, at + 8)[0]
        body = bytearray(data[at + 24:at + 24 + count])
        event = wire.decode(body)
        if event['kind'] == kind:
            if found == occurrence:
                identity = struct.unpack_from('<I', body, 28)[0]
                mutate(body, 32 + identity)
                data[at + 24:at + 24 + count] = body
                prefix = data[at:at + 24]
                struct.pack_into('<Q', data, at + 24 + count, wire.fnv(body, wire.fnv(prefix)))
                target.write_bytes(data)
                target.chmod(0o600)
                return
            found += 1
        at += 32 + count
    raise AssertionError('synthetic mutation record missing')


def main():
    assert len(sys.argv) == 3
    factory, library = Path(sys.argv[1]), Path(sys.argv[2])
    with tempfile.TemporaryDirectory(prefix='lie-trace-law-') as folder:
        root = Path(folder)
        subprocess.run([str(factory), str(root)], check=True)
        results = {}
        for name in ('accepted', 'rejected-deferred', 'multiple-proposals', 'dry-timeline', 'cached-pointmass'):
            path = root / name / 'sampling.trace'
            before = path.read_bytes()
            result = replay.replay(path, library, 8)
            assert result['conditional_and_emission_coverage_complete']
            assert not result['qualified_inference'] and not result['GPU_used']
            assert not result['final_io_receipt_checked'] and not result['stop_token_semantics_checked']
            assert before == path.read_bytes()
            results[name] = result
        assert results['accepted']['counts']['proposal'] == 1
        assert results['multiple-proposals']['counts']['proposal'] == 2
        assert results['multiple-proposals']['counts']['verification'] == 2
        assert results['rejected-deferred']['counts']['deferred_associations'] == 1
        assert results['accepted']['counts']['draft_seed_transitions'] == 1
        assert results['dry-timeline']['counts']['dry_history_checks'] == 4
        assert results['dry-timeline']['counts']['proposal_bindings'] == 1
        assert results['cached-pointmass']['counts']['implicit_pointmass_verifications'] == 1
        assert results['cached-pointmass']['counts']['proposal_bindings'] == 1
        assert not results['dry-timeline']['initial_prompt_history_checked']
        def write_private(path, data):
            path.write_bytes(data)
            path.chmod(0o600)
        tokens = root/'prompt.json'
        write_private(tokens, b'[7,6,5]\n')
        manifest = root/'prompts.json'
        entry = {'job_id': 41, 'file': tokens.name,
                 'sha256': hashlib.sha256(tokens.read_bytes()).hexdigest()}
        def save_manifest(entries):
            write_private(manifest, json.dumps({'schema': 'synapse-lie.trace-initial-prompts.v1',
                                              'jobs': entries}).encode())
        save_manifest([entry])
        result = replay.replay(root/'dry-timeline/sampling.trace', library, 8, manifest)
        assert result['initial_prompt_history_checked'] and result['conditional_and_emission_coverage_complete']
        def prompt_refused(category):
            try:
                replay.replay(root/'dry-timeline/sampling.trace', library, 8, manifest)
            except wire.InvalidTrace as error:
                assert str(error) == category, (str(error), category)
            else:
                raise AssertionError('invalid initial prompt binding accepted')
        save_manifest([dict(entry, sha256='0' * 64)]);prompt_refused('prompt_sha256_mismatch')
        save_manifest([dict(entry, file='../prompt.json')]);prompt_refused('invalid_prompt_manifest')
        save_manifest([dict(entry, file='bad\0name')]);prompt_refused('invalid_prompt_manifest')
        save_manifest([entry, entry]);prompt_refused('invalid_prompt_manifest')
        save_manifest([dict(entry, job_id=42)]);prompt_refused('initial_prompt_missing')
        for content, category in [(b'[7,6,4]', 'initial_dry_history_mismatch'),
                                  (b'[0,7,6,5]', 'initial_prompt_position_mismatch'),
                                  (b'[true,6,5]', 'invalid_prompt_ids'),
                                  (b'[7,6,8]', 'invalid_prompt_ids'),
                                  (b'[]', 'invalid_prompt_ids')]:
            write_private(tokens, content)
            save_manifest([dict(entry, sha256=hashlib.sha256(content).hexdigest())])
            prompt_refused(category)
        save_manifest([entry]);manifest.chmod(0o644)
        prompt_refused('private_prompt_file_required');manifest.chmod(0o600)
        write_private(tokens, b'[7,6,5]\n')
        save_manifest([entry])
        for name in ('detached-deferred', 'capped'):
            result = replay.replay(root/name/'sampling.trace', library, 8)
            assert not result['conditional_and_emission_coverage_complete']
        missing = root/'missing-draft/sampling.trace'
        assert wire.summary(missing)['framing_valid']
        try:
            replay.replay(missing, library, 8)
        except wire.InvalidTrace as error:
            assert str(error) == 'unobserved_nonpointmass_proposal'
        else:
            raise AssertionError('missing sampled proposal accepted')
        ordinary = root/'accepted/sampling.trace'
        mutations = [
            ('draw', ordinary, 2, 0, lambda b, o: struct.pack_into('<I', b, o + 4, 2), 'draw_token_mismatch'),
            ('rng', ordinary, 2, 0, lambda b, o: struct.pack_into('<Q', b, o + 24, 7), 'rng_mismatch'),
            ('proposal', ordinary, 2, 1, lambda b, o: struct.pack_into('<I', b, o + 36, 0x3f000000), 'proposal_mismatch'),
            ('accepted', ordinary, 2, 2, lambda b, o: struct.pack_into('<I', b, o + 8, 0), 'acceptance_mismatch'),
            ('emission', ordinary, 4, 0, lambda b, o: struct.pack_into('<I', b, o + 36, 6), 'emitted_tokens_mismatch'),
            ('deferred', root/'rejected-deferred/sampling.trace', 2, 3,
             lambda b, o: struct.pack_into('<I', b, o + 4, 6), 'deferred_token_mismatch'),
        ]
        def reset_rng(body, offset):
            struct.pack_into('<Q', body, offset + 16, 1)
            struct.pack_into('<Q', body, offset + 24, 33554433)
        mutations.append(('root-chain', ordinary, 2, 2, reset_rng, 'root_rng_discontinuity'))
        def reset_draft_rng(body, offset):
            struct.pack_into('<Q', body, offset + 16, 12380297144915551517)
            struct.pack_into('<Q', body, offset + 24, 1067622037958815864)
        mutations.append(('draft-chain', root/'multiple-proposals/sampling.trace', 2, 2,
                          reset_draft_rng, 'draft_rng_discontinuity'))
        def bad_draft_seed(body, offset):
            struct.pack_into('<Q', body, offset + 16, 33554433)
            struct.pack_into('<Q', body, offset + 24, 1126174793148417)
            struct.pack_into('<I', body, offset + 4, 5)
            struct.pack_into('<I', body, offset + 32, 5)
        mutations.append(('draft-seed', ordinary, 2, 1, bad_draft_seed, 'draft_seed_mismatch'))
        def corrupt_history(body, offset):
            del offset
            view = wire.decode(body)['decision']['dry_history']
            at = C.addressof(C.c_uint8.from_buffer(view)) - C.addressof(C.c_uint8.from_buffer(body))
            struct.pack_into('<I', body, at, 4)
        mutations.append(('dry-history', root/'dry-timeline/sampling.trace', 2, 1,
                          corrupt_history, 'dry_history_mismatch'))
        def changed_config(body, offset):
            del offset
            # The seed config is not the live RNG word. Changing it can leave
            # this conditional draw unchanged but violates immutable job policy.
            policy = wire.decode(body)['decision']['policy']
            old = struct.pack('<Q', policy['seed_bits'])
            # Policy position is fixed after decision counts and four floats.
            identity = struct.unpack_from('<I', body, 28)[0]
            at = 32 + identity + 40 + 9 * 8 + 4 * 4 + 8
            assert body[at:at + 8] == old
            struct.pack_into('<Q', body, at, 2)
        mutations.append(('job-policy', ordinary, 2, 1, changed_config, 'sampler_configuration_changed'))
        for name, source, kind, occurrence, mutate, expected in mutations:
            target = root/(name+'.trace')
            rewrite(source, target, kind, occurrence, mutate)
            # Correctly reframed mutations pass the independent wire checker.
            assert wire.summary(target)['framing_valid']
            try:
                replay.replay(target, library, 8)
            except wire.InvalidTrace as error:
                assert str(error) == expected, (name, str(error), expected)
            else:
                raise AssertionError('altered synthetic decision accepted')
        command = [sys.executable, '-B', str(ROOT/'tools/qualification/sampling_trace_replay.py'),
                   str(ordinary), '--library', str(library), '--vocab', '8']
        q = subprocess.run(command, capture_output=True, check=True)
        assert json.loads(q.stdout)['conditional_and_emission_coverage_complete']
        bound = list(command)
        bound[3] = str(root/'dry-timeline/sampling.trace')
        bound += ['--initial-prompts', str(manifest)]
        q = subprocess.run(bound, capture_output=True, check=True)
        assert json.loads(q.stdout)['initial_prompt_history_checked']
        command[3] = str(root/'detached-deferred/sampling.trace')
        q = subprocess.run(command, capture_output=True)
        assert q.returncode == 2 and not json.loads(q.stdout)['conditional_and_emission_coverage_complete']
        command[3] = str(root/'draw.trace')
        q = subprocess.run(command, capture_output=True)
        assert q.returncode == 1 and json.loads(q.stdout)['error'] == 'draw_token_mismatch'
        for invalid_vocabulary in (0, True):
            try:
                replay.replay(ordinary, library, invalid_vocabulary)
            except wire.InvalidTrace as error:
                assert str(error) == 'vocabulary_limit'
            else:
                raise AssertionError('invalid vocabulary accepted')
        terminal_policy = root/'terminal-policy.json'
        def save_terminal(stop_ids, jobs):
            write_private(terminal_policy, json.dumps({
                'schema': 'synapse-lie.trace-terminal-policy.v1', 'vocabulary': 8,
                'stop_ids': stop_ids, 'jobs': jobs}).encode())
        def job(terminal):
            return {'job_id': 41, 'terminal_token': terminal}
        for name, token in [('terminal-head', 1), ('terminal-accepted', 3), ('terminal-residual', 5)]:
            path = root/name/'sampling.trace'
            # Without separately supplied stop metadata, matching omission
            # alone still does not claim EOS semantics.
            assert replay.replay(path, library, 8)['conditional_and_emission_coverage_complete']
            assert not replay.replay(path, library, 8)['stop_token_semantics_checked']
            save_terminal([token], [job(token)])
            result = replay.replay(path, library, 8, terminal_policy=terminal_policy)
            assert result['conditional_and_emission_coverage_complete'] and result['stop_token_semantics_checked']
            assert not result['stop_predicate_provenance_verified'] and not result['qualified_inference']
        save_terminal([7], [job(None)])
        result = replay.replay(ordinary, library, 8, terminal_policy=terminal_policy)
        assert result['stop_token_semantics_checked']
        def terminal_refused(path, category):
            try:
                replay.replay(path, library, 8, terminal_policy=terminal_policy)
            except wire.InvalidTrace as error:
                assert str(error) == category, (str(error), category)
            else:
                raise AssertionError('invalid terminal binding accepted')
        for ids, jobs in [([], [job(None)]), ([True], [job(None)]), ([8], [job(None)]),
                          ([7, 7], [job(None)]), ([7], []), ([7], [job(1)]),
                          ([7], [dict(job(None), job_id=True)]), ([7], [job(None), job(None)]),
                          ([1], [job(True)]), ([7], [dict(job(None), extra=0)])]:
            save_terminal(ids, jobs)
            terminal_refused(ordinary, 'invalid_terminal_policy')
        save_terminal([7], [{'job_id': 42, 'terminal_token': None}])
        terminal_refused(ordinary, 'terminal_job_mismatch')
        save_terminal([7], [job(None)])
        raw = terminal_policy.read_bytes()
        write_private(terminal_policy, raw.replace(b'"vocabulary": 8', b'"vocabulary": 8, "vocabulary": 8'))
        terminal_refused(ordinary, 'invalid_terminal_policy')
        save_terminal([7], [job(None)])
        terminal_policy.chmod(0o644)
        terminal_refused(ordinary, 'private_prompt_file_required')
        terminal_policy.chmod(0o600)
        save_terminal([7], [job(7)])
        # This ordinary conditional replay used to permit removing any last
        # selected token on STOP. The supplied EOS predicate now rejects it.
        terminal_refused(root/'terminal-head/sampling.trace', 'selected_terminal_mismatch')
        save_terminal([3, 5], [job(3)])
        terminal_refused(root/'terminal-residual/sampling.trace', 'selected_terminal_mismatch')
        save_terminal([1], [job(None)])
        terminal_refused(ordinary, 'selected_stop_not_reported')
        save_terminal([7], [job(7)])
        result = replay.replay(ordinary, library, 8, terminal_policy=terminal_policy)
        assert result['conditional_and_emission_coverage_complete'] and not result['stop_token_semantics_checked']
        command = [sys.executable, '-B', str(ROOT/'tools/qualification/sampling_trace_replay.py'),
                   str(ordinary), '--library', str(library), '--vocab', '8',
                   '--terminal-policy', str(terminal_policy)]
        q = subprocess.run(command, capture_output=True)
        assert q.returncode == 2 and not json.loads(q.stdout)['stop_token_semantics_checked']
        save_terminal([7], [job(None)])
        q = subprocess.run(command, capture_output=True)
        assert q.returncode == 0 and json.loads(q.stdout)['stop_token_semantics_checked']
    print('Trace conditional laws, RNG chains, deferred binding, terminal predicates and mutations: PASS (HOST-NOT-INFERENCE)')


if __name__ == '__main__':
    main()
