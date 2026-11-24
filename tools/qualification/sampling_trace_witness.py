#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bind private sampler scope outputs to retired physical HTTP witnesses.

This offline boundary check does not qualify conditional laws, model state,
HTTP policy, initial RNG, EOS semantics, provenance or task quality. Only closed
counts, hashes and error categories are printed. It never repairs a response.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct

import sampling_trace_reader as wire

MAX_FILE = 16 * 1024**2
MAX_IDS = 4 * wire.MAX_ARRAY
MAX_JOBS = 65536


def unique(pairs):
    result = {}
    for key, value in pairs:
        wire.require(key not in result, 'duplicate_binding_key')
        result[key] = value
    return result


def read_private(directory, name, limit=MAX_FILE):
    wire.require(isinstance(name, str) and name and '\0' not in name and
                 Path(name).name == name and name not in ('.', '..'), 'invalid_binding_path')
    fd = os.open(name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK,
                 dir_fd=directory)
    with os.fdopen(fd, 'rb') as source:
        info = os.fstat(source.fileno())
        wire.require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and
                     not info.st_mode & 0o077 and info.st_nlink == 1 and
                     0 < info.st_size <= limit, 'private_binding_file_required')
        data = source.read(limit + 1)
        wire.require(len(data) == info.st_size, 'binding_file_changed')
        return data


def document(raw):
    try:
        return json.loads(raw, object_pairs_hook=unique,
                          parse_constant=lambda _: (_ for _ in ()).throw(
                              wire.InvalidTrace('nonfinite_binding_json')))
    except (ValueError, UnicodeDecodeError, RecursionError) as error:
        if isinstance(error, wire.InvalidTrace):
            raise
        raise wire.InvalidTrace('invalid_binding_json') from None


def reference(value):
    wire.require(isinstance(value, dict) and set(value) == {'file', 'sha256'} and
                 isinstance(value['file'], str) and value['file'] and '\0' not in value['file'] and
                 Path(value['file']).name == value['file'] and value['file'] not in ('.', '..') and
                 isinstance(value['sha256'], str) and re.fullmatch('[0-9a-f]{64}', value['sha256']),
                 'invalid_binding_reference')
    return value


def bind(path, vocabulary):
    wire.require(type(vocabulary) is int and 0 < vocabulary <= wire.MAX_ARRAY, 'vocabulary_limit')
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory)
        wire.require(info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                     'private_binding_directory_required')
        raw_manifest = read_private(directory, path.name)
        manifest = document(raw_manifest)
        wire.require(isinstance(manifest, dict) and
                     set(manifest) == {'schema', 'trace', 'server_log', 'server_exit', 'jobs'} and
                     manifest['schema'] == 'synapse-lie.sampling-physical-binding.v1' and
                     isinstance(manifest['jobs'], list) and 0 < len(manifest['jobs']) <= MAX_JOBS,
                     'invalid_binding_manifest')
        seen_files = {path.name}
        inventory = {}
        input_bytes = 0
        def register(ref):
            reference(ref)
            wire.require(ref['file'] not in seen_files, 'duplicate_binding_file')
            seen_files.add(ref['file'])
            inventory[ref['file']] = ref['sha256']
        def load(ref, limit=MAX_FILE):
            nonlocal input_bytes
            register(ref)
            data = read_private(directory, ref['file'], limit)
            input_bytes += len(data)
            wire.require(input_bytes <= 256 * 1024**2, 'binding_byte_budget')
            wire.require(hashlib.sha256(data).hexdigest() == ref['sha256'], 'binding_sha256_mismatch')
            return data
        register(manifest['trace'])
        log = load(manifest['server_log'], 32 * 1024**2)
        exit_receipt = document(load(manifest['server_exit']))
        wire.require(isinstance(exit_receipt, dict) and
                     set(exit_receipt) == {'schema', 'actual_exit_code', 'server_sha256', 'trace_sha256'} and
                     exit_receipt['schema'] == 'synapse-lie.sampling-capture-server-exit.v1' and
                     type(exit_receipt['actual_exit_code']) is int and exit_receipt['actual_exit_code'] == 0 and
                     isinstance(exit_receipt['server_sha256'], str) and
                     re.fullmatch('[0-9a-f]{64}', exit_receipt['server_sha256']) and
                     exit_receipt['trace_sha256'] == manifest['trace']['sha256'], 'invalid_server_exit_receipt')
        jobs, total_ids = {}, 0
        for entry in manifest['jobs']:
            wire.require(isinstance(entry, dict) and
                         set(entry) == {'witness', 'prompt', 'output', 'request'}, 'invalid_job_binding')
            witness = document(load(entry['witness']))
            prompt = document(load(entry['prompt']))
            output = document(load(entry['output']))
            request = document(load(entry['request']))
            wire.require(isinstance(request, dict) and isinstance(request.get('messages'), list),
                         'invalid_bound_request')
            wire.require(isinstance(witness, dict) and
                         witness.get('schema') == 'synapse-lie.request-witness.v1' and
                         witness.get('retired') is True and witness.get('physical_ids_complete') is True,
                         'unretired_or_incomplete_witness')
            job = witness.get('job_id')
            wire.require(type(job) is int and 0 < job < 2**64 and job not in jobs, 'invalid_witness_job')
            for tokens, allow_empty in ((prompt, False), (output, True)):
                wire.require(isinstance(tokens, list) and (allow_empty or tokens) and
                             len(tokens) <= wire.MAX_ARRAY and
                             all(type(t) is int and 0 <= t < vocabulary for t in tokens),
                             'invalid_physical_ids')
            total_ids += len(prompt) + len(output)
            wire.require(total_ids <= MAX_IDS, 'binding_token_budget')
            for field in ('prompt_tokens', 'output_tokens', 'output_token_limit', 'reasoning_tokens',
                          'forced_reasoning_tokens', 'finish'):
                wire.require(type(witness.get(field)) is int, 'invalid_witness_counts')
            wire.require(witness['prompt_tokens'] == len(prompt) and witness['output_tokens'] == len(output) and
                         0 <= witness['reasoning_tokens'] <= len(output) <= witness['output_token_limit'] and
                         witness['output_token_limit'] > 0 and witness['forced_reasoning_tokens'] == 0,
                         'witness_count_mismatch')
            # Refuse interrupted/failed requests. Their selected burst can be
            # discarded before publication; that needs a separate contract.
            wire.require(witness['finish'] in (1, 2), 'unsupported_witness_finish')
            terminal = witness.get('terminal_token')
            wire.require(terminal is None or (type(terminal) is int and 0 <= terminal < vocabulary),
                         'invalid_terminal_metadata')
            if witness['finish'] == 2:
                wire.require(len(output) == witness['output_token_limit'] and terminal is None,
                             'length_witness_mismatch')
            jobs[job] = {'prompt': len(prompt), 'output': output, 'at': 0, 'identity': None,
                         'stopped': False, 'scopes': 0, 'finish': witness['finish'], 'terminal': terminal}
        opened, footer, scopes, decisions, missed = {}, None, 0, 0, 0
        trace_digest = hashlib.sha256()
        for event in wire.frames(manifest['trace']['file'], digest=trace_digest, dir_fd=directory):
            kind = event['kind']
            if kind == 255:
                footer = event
                continue
            job = event['job_id']
            wire.require(job in jobs, 'unbound_trace_job')
            state = jobs[job]
            identity = bytes(event['identity'])
            wire.require(identity and state['identity'] in (None, identity), 'trace_identity_changed')
            state['identity'] = identity
            if kind == 1:
                wire.require(job not in opened and not state['stopped'] and len(opened) < 8,
                             'invalid_bound_scope_begin')
                wire.require(event['position_before'] == state['prompt'] + state['at'] and
                             0 < event['reserved_tokens'] <= 32 and event['status'] == 0 and
                             not event['flags'] & 2, 'bound_scope_position_mismatch')
                opened[job] = (event['position_before'], event['reserved_tokens'], event['flags'])
                state['scopes'] += 1
                scopes += 1
            else:
                wire.require(job in opened and
                             (event['position_before'], event['reserved_tokens'], event['flags']) == opened[job],
                             'bound_scope_metadata_mismatch')
                if kind == 2:
                    decisions += 1
                elif kind == 3:
                    missed += 1
                elif kind == 4:
                    outcome = event['outcome']
                    wire.require(event['status'] == 0 and outcome['status'] == 0 and
                                 outcome['stop'] in (0, 1) and outcome['emitted'] <= event['reserved_tokens'] and
                                 outcome['position'] == event['position_before'] + outcome['emitted'],
                                 'invalid_bound_outcome')
                    tokens = list(struct.unpack('<' + 'I' * outcome['emitted'], outcome['tokens']))
                    end = state['at'] + len(tokens)
                    wire.require(end <= len(state['output']) and tokens == state['output'][state['at']:end],
                                 'physical_output_mismatch')
                    state['at'] = end
                    state['stopped'] = bool(outcome['stop'])
                    del opened[job]
        wire.require(trace_digest.hexdigest() == manifest['trace']['sha256'], 'trace_sha256_mismatch')
        wire.require(footer is not None, 'missing_footer')
        # This exact line is emitted only after lie_sampling_trace_close has
        # returned. Footer complete_claim alone precedes final fsync/close.
        lines = [line for line in log.splitlines() if line.startswith(b'Sampling trace:')]
        expected = (f"Sampling trace: events={footer['events_written']} "
                    f"decisions={footer['decisions_written']} complete=yes final_io=ok").encode('ascii')
        wire.require(lines == [expected], 'final_io_report_mismatch')
        complete = bool(footer['complete_claim']) and not opened and not missed
        for state in jobs.values():
            complete &= state['scopes'] > 0 and state['at'] == len(state['output'])
            if state['scopes'] and state['at'] == len(state['output']):
                # No claim about EOS IDs: STOP without an executor stop may be
                # a core string stop. Leave that explicitly unqualified.
                if state['finish'] == 2:
                    wire.require(not state['stopped'], 'finish_outcome_mismatch')
                elif state['terminal'] is not None:
                    wire.require(state['stopped'], 'finish_outcome_mismatch')
                else:
                    complete = False
        return {'schema': 'synapse-lie.sampling-physical-binding-result.v1',
                'framing_and_hash_binding_passed': True,
                'physical_output_coverage_complete': bool(complete),
                'jobs': len(jobs), 'scopes': scopes, 'decisions': decisions,
                'physical_output_tokens': sum(len(s['output']) for s in jobs.values()),
                'matched_output_tokens': sum(s['at'] for s in jobs.values()),
                'natural_stop_metadata_jobs': sum(s['terminal'] is not None for s in jobs.values()),
                'server_success_and_final_io_report_checked': True,
                'manifest_sha256': hashlib.sha256(raw_manifest).hexdigest(),
                'trace_sha256': trace_digest.hexdigest(),
                'server_sha256_as_recorded': exit_receipt['server_sha256'],
                'inventory_files': len(inventory),
                'conditional_laws_checked': False, 'HTTP_tokenization_checked': False,
                'stop_token_semantics_checked': False, 'inventory_provenance_verified': False,
                'qualified_inference': False, 'new_model_forward': False, 'GPU_used': False}
    finally:
        os.close(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--vocab', required=True, type=int)
    args = parser.parse_args()
    try:
        result = bind(args.manifest, args.vocab)
    except (wire.InvalidTrace, OSError, MemoryError, OverflowError) as error:
        category = str(error) if isinstance(error, wire.InvalidTrace) else (
            'resource_limit' if isinstance(error, (MemoryError, OverflowError)) else 'io_error')
        print(json.dumps({'framing_and_hash_binding_passed': False, 'error': category,
                          'qualified_inference': False}))
        return 1
    print(json.dumps(result))
    return 0 if result['physical_output_coverage_complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
