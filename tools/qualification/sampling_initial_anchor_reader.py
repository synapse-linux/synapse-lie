#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Count private first-target anchors; never print IDs, seeds or sampler rows.

Header/footer structure and source counts do not prove final fsync/close or
producer exit, physical prompt binding, numerical state or task quality.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from sampling_trace_reader import InvalidTrace, MAX_SOURCE_EVENTS, require

MAX_JOBS = 65536
MAX_BYTES = 64 * 1024**2
U64 = 2**64 - 1


def document(data):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, 'duplicate_anchor_key')
            value[key] = item
        return value
    try:
        return json.loads(data, object_pairs_hook=unique)
    except (ValueError, UnicodeError, RecursionError) as error:
        if isinstance(error, InvalidTrace):
            raise
        raise InvalidTrace('invalid_anchor_json') from None


def integer(value, minimum, maximum):
    return type(value) is int and minimum <= value <= maximum


def read(path):
    """Private records for an offline consumer. The CLI exports counts only."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and
                not info.st_mode & 0o077 and info.st_nlink == 1,
                'private_anchor_file_required')
        require(0 < info.st_size <= MAX_BYTES, 'anchor_file_byte_limit')
        digest = hashlib.sha256()
        total = 0
        def line():
            nonlocal total
            data = source.readline(1025)
            require(0 < len(data) <= 1024 and data.endswith(b'\n'), 'anchor_line_limit_or_truncation')
            digest.update(data);total += len(data)
            return document(data)
        header = line()
        require(isinstance(header, dict) and set(header) == {
            'schema', 'mode', 'max_jobs', 'max_bytes', 'max_source_events'}, 'invalid_anchor_header')
        require(header['schema'] == 'synapse-lie.sampling-initial-targets.v1' and
                header['mode'] == 'initial-targets-only' and
                integer(header['max_jobs'], 1, MAX_JOBS) and
                integer(header['max_bytes'], 1024, MAX_BYTES) and
                integer(header['max_source_events'], 1, MAX_SOURCE_EVENTS) and
                info.st_size <= header['max_bytes'], 'invalid_anchor_limits')
        anchors = {}
        footer = None
        while total < info.st_size:
            before = total
            row = line()
            require(isinstance(row, dict), 'invalid_anchor_record')
            if row.get('kind') == 'footer':
                require(set(row) == {'kind', 'bytes_before_footer', 'source_events', 'jobs',
                    'anchors', 'missing_targets', 'late_targets', 'deferred_targets', 'forced_targets',
                    'source_coverage', 'failed', 'limit_reached'}, 'invalid_anchor_footer')
                require(all(integer(row[k], 0, U64) for k in row if k != 'kind'), 'invalid_anchor_footer_count')
                require(row['bytes_before_footer'] == before and total == info.st_size,
                        'anchor_footer_position_mismatch')
                require(row['anchors'] == len(anchors) <= row['jobs'] <= header['max_jobs'] and
                        row['missing_targets'] == row['jobs'] - row['anchors'] and
                        all(row[k] <= len(anchors) for k in ('late_targets', 'deferred_targets', 'forced_targets')),
                        'anchor_footer_count_mismatch')
                require(all(row[k] <= 1 for k in ('source_coverage', 'failed', 'limit_reached')),
                        'invalid_anchor_footer_flag')
                require(row['late_targets'] == sum(r['first_kind'] != 1 for r in anchors.values()) and
                        row['deferred_targets'] == sum(bool(r['deferred']) for r in anchors.values()) and
                        row['forced_targets'] == sum(bool(r['flags'] & 2) for r in anchors.values()),
                        'anchor_footer_condition_mismatch')
                if row['source_coverage']:
                    require(not any(row[k] for k in ('failed', 'limit_reached', 'missing_targets',
                        'late_targets', 'deferred_targets', 'forced_targets')) and
                        row['source_events'] <= header['max_source_events'], 'false_anchor_source_coverage')
                footer = row
                break
            require(set(row) == {'kind', 'job', 'position', 'reserved', 'flags', 'first_kind',
                'deferred', 'token', 'rng_before', 'rng_after', 'configured_seed', 'logit_count',
                'logits_fnv64', 'history_count', 'history_fnv64', 'dry_history_count', 'dry_history_fnv64',
                'identity_fnv64'} and row['kind'] == 'initial_target', 'invalid_anchor_record')
            require(integer(row['job'], 1, U64) and row['job'] not in anchors and
                    len(anchors) < header['max_jobs'], 'duplicate_or_excess_anchor_job')
            for name, lo, hi in [('position', 0, 2**32-1), ('reserved', 0, 2**32-1),
                    ('flags', 0, 3), ('first_kind', 1, 3), ('deferred', 0, 1), ('token', 0, 2**32-1),
                    ('rng_before', 0, U64), ('rng_after', 0, U64), ('configured_seed', -2**63, 2**63-1),
                    ('logit_count', 1, 1048576), ('history_count', 0, 1048576), ('dry_history_count', 0, 1048576)]:
                require(integer(row[name], lo, hi), 'invalid_anchor_scalar')
            require(all(isinstance(row[k], str) and re.fullmatch('[0-9a-f]{16}', row[k])
                        for k in ('logits_fnv64', 'history_fnv64', 'dry_history_fnv64', 'identity_fnv64')),
                    'invalid_anchor_fingerprint')
            anchors[row['job']] = row
        require(footer is not None and not source.read(1), 'missing_anchor_footer_or_trailing_data')
        require(os.fstat(source.fileno()).st_size == info.st_size, 'anchor_file_changed')
    return header, anchors, footer, digest.hexdigest()


def summary(path):
    header, anchors, footer, digest = read(path)
    return dict(schema='synapse-lie.sampling-initial-anchor-counts.v1', framing_valid=True,
        observed_jobs=footer['jobs'], captured_first_targets=len(anchors),
        missing_targets=footer['missing_targets'], late_targets=footer['late_targets'],
        deferred_targets=footer['deferred_targets'], forced_targets=footer['forced_targets'],
        source_events=footer['source_events'], source_coverage_valid=bool(footer['source_coverage']),
        diagnostic_failed=bool(footer['failed']), limit_reached=bool(footer['limit_reached']),
        file_sha256=digest, actual_producer_exit_checked=False, final_io_receipt_checked=False,
        physical_initial_prompt_binding_checked=False, qualified_inference=False,
        full_entropy_or_neural_trace=False, raw_ID_seed_history_or_logit_exported=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('anchors', type=Path)
    args = parser.parse_args()
    try:
        value = summary(args.anchors)
    except (InvalidTrace, OSError, MemoryError) as error:
        category = str(error) if isinstance(error, InvalidTrace) else 'anchor_io_or_resource_error'
        print(json.dumps(dict(framing_valid=False, error=category, qualified_inference=False)))
        return 1
    print(json.dumps(value))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
