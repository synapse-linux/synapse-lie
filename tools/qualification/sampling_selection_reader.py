#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read explicitly partial private decisions; never claim whole inference.

Selection policy and trace must be bound by the qualification inventory. Source
coverage is not final I/O. A successful server exit plus its exact close log can
separately qualify diagnostic closure, never terminal semantics or model quality.
No token IDs, rows, histories or replies are printed by this CLI.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat

import sampling_trace_reader as wire


def private_bytes(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as source:
        info = os.fstat(source.fileno())
        wire.require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                     and not info.st_mode & 0o077 and info.st_nlink == 1,
                     'private_file_required')
        wire.require(info.st_size <= limit, 'sidecar_byte_limit')
        data = source.read(limit + 1)
        wire.require(len(data) <= limit, 'sidecar_byte_limit')
        return data


def document(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            wire.require(key not in result, 'duplicate_json_key')
            result[key] = value
        return result
    try:
        return json.loads(data, object_pairs_hook=unique)
    except (ValueError, UnicodeError, RecursionError) as error:
        if isinstance(error, wire.InvalidTrace):
            raise
        raise wire.InvalidTrace('invalid_json') from None


def policy(path):
    data = private_bytes(path, 4096)
    p = document(data)
    wire.require(isinstance(p, dict) and set(p) == {
        'schema', 'mode', 'full_inference_coverage', 'source_max_events',
        'max_events', 'max_bytes', 'max_record_bytes', 'tokens'}, 'invalid_selection')
    wire.require(p['schema'] == 'synapse-lie.sampling-selection.v1' and
                 p['mode'] == 'selected-decisions' and
                 p['full_inference_coverage'] is False, 'invalid_selection_mode')
    for key, lo, hi in [('source_max_events', wire.MAX_EVENTS, wire.MAX_EVENTS),
                         ('max_events', 1, wire.MAX_EVENTS),
                         ('max_bytes', 1024, wire.MAX_BYTES),
                         ('max_record_bytes', 512, wire.MAX_RECORD)]:
        wire.require(type(p[key]) is int and lo <= p[key] <= hi, 'invalid_selection_limit')
    tokens = p['tokens']
    wire.require(isinstance(tokens, list) and 1 <= len(tokens) <= 16 and
                 all(type(t) is int and 0 <= t < 2**32 for t in tokens) and
                 len(set(tokens)) == len(tokens), 'invalid_selection_tokens')
    return p, hashlib.sha256(data).hexdigest()


def _frames(path, p, *, digest=None):
    def limits(max_bytes, max_events, max_record):
        wire.require((max_bytes, max_events, max_record) == (
            p['max_bytes'], p['max_events'], p['max_record_bytes']), 'selection_header_mismatch')
    for event in wire.frames(path, digest=digest, header_callback=limits):
        if event['kind'] == 255:
            wire.require(event['complete_claim'] == 0, 'false_full_coverage_claim')
            wire.require(event['events_written'] == event['decisions_written'] <=
                         event['events_seen'] and event['events_written'] <= p['max_events'],
                         'invalid_selection_counts')
            # Failed streams may exceed the source bound and remain failures;
            # they must never become a successful selection-completeness claim.
        else:
            wire.require(event['kind'] == 2 and event['decision']['token'] in p['tokens'],
                         'unselected_record')
        yield event


def frames(path, selection, *, digest=None):
    p, _ = policy(selection)
    yield from _frames(path, p, digest=digest)


def summary(path, selection, *, server_log=None, server_exit=None):
    p, policy_hash = policy(selection)
    digest = hashlib.sha256()
    footer = None
    for event in _frames(path, p, digest=digest):
        if event['kind'] == 255:
            footer = event
    wire.require(footer is not None, 'missing_footer')
    core = footer['core']
    source_valid = bool(not footer['failed'] and not footer['limit_reached'] and
        not footer['system_error'] and not footer['dropped'] and core['revision'] and
        core['scopes'] and not core['capture_failed'] and not core['missed_events'] and
        not core['incomplete_scopes'] and
        core['delivered_events'] == footer['events_seen'] <= wire.MAX_EVENTS)
    final_io = False
    wire.require((server_log is None) == (server_exit is None), 'missing_close_binding')
    if server_log is not None:
        log = private_bytes(server_log, 32 * 1024**2)
        receipt = document(private_bytes(server_exit, 4096))
        wire.require(isinstance(receipt, dict) and set(receipt) == {
            'schema', 'actual_exit_code', 'server_sha256', 'trace_sha256',
            'selection_sha256', 'server_log_sha256'} and
            receipt['schema'] == 'synapse-lie.sampling-selection-server-exit.v1' and
            type(receipt['actual_exit_code']) is int and receipt['actual_exit_code'] == 0 and
            isinstance(receipt['server_sha256'], str) and
            re.fullmatch('[0-9a-f]{64}', receipt['server_sha256']) and
            receipt['trace_sha256'] == digest.hexdigest() and
            receipt['selection_sha256'] == policy_hash and
            receipt['server_log_sha256'] == hashlib.sha256(log).hexdigest(),
            'invalid_selection_close_binding')
        trace_lines = [s for s in log.splitlines() if s.startswith(b'Sampling trace:')]
        selection_lines = [s for s in log.splitlines() if s.startswith(b'Sampling selection:')]
        expected = (f"Sampling trace: events={footer['events_written']} "
                    f"decisions={footer['decisions_written']} complete=no final_io=ok").encode('ascii')
        wire.require(source_valid and trace_lines == [expected] and selection_lines == [
            b'Sampling selection: complete=yes full_inference_coverage=no'], 'selection_final_io_mismatch')
        final_io = True
    return {'schema': 'synapse-lie.sampling-selection-counts.v1', 'framing_valid': True,
            'source_events': footer['events_seen'], 'selected_decisions': footer['decisions_written'],
            'dropped': footer['dropped'], 'source_coverage_valid': source_valid,
            'full_inference_coverage': False, 'terminal_semantics_checked': False,
            'selection_complete': source_valid and final_io,
            'final_io_receipt_checked': final_io, 'qualified_inference': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('selection', type=Path)
    parser.add_argument('--server-log', type=Path)
    parser.add_argument('--server-exit', type=Path)
    args = parser.parse_args()
    try:
        result = summary(args.trace, args.selection,
                         server_log=args.server_log, server_exit=args.server_exit)
    except (wire.InvalidTrace, OSError, MemoryError) as error:
        category = str(error) if isinstance(error, wire.InvalidTrace) else (
            'resource_limit' if isinstance(error, MemoryError) else 'io_error')
        print(json.dumps({'framing_valid': False, 'error': category}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
