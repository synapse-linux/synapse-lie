#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stream private sampler frames; stdout contains only closed numeric counts.

Framing and a footer claim alone never qualify model inference or final I/O.
The caller must also bind the successful writer/server exit, source, physical
request/output and artifact inventory. No record content is printed by this CLI.
"""
import argparse
import os
from pathlib import Path
import stat
import struct

MAX_ARRAY = 1048576
MAX_BREAKERS = 65536
MAX_BYTES = 64 * 1024**3
MAX_RECORD = 64 * 1024**2
MAX_EVENTS = 4 * 1024**2
MAX_SOURCE_EVENTS = 16 * 1024**2
FNV_OFFSET = 14695981039346656037


class InvalidTrace(ValueError):
    """Closed failure category; no private bytes in the message."""


def require(test, category):
    if not test:
        raise InvalidTrace(category)


def fnv(data, value=FNV_OFFSET):
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return value


class Cursor:
    def __init__(self, body):
        self.body = memoryview(body)
        self.at = 0

    def take(self, count):
        require(0 <= count <= len(self.body) - self.at, 'invalid_length')
        result = self.body[self.at:self.at + count]
        self.at += count
        return result

    def u32(self):
        return struct.unpack('<I', self.take(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.take(8))[0]

    def words(self, count):
        require(count <= MAX_ARRAY, 'array_limit')
        return self.take(count * 4)

    def end(self):
        require(self.at == len(self.body), 'trailing_payload')


def decode(body):
    """Private borrowed views for offline replay. Callers must not publish them."""
    c = Cursor(body)
    result = {'kind': c.u32()}
    if result['kind'] == 255:
        result['complete_claim'] = c.u32()
        for key in ('bytes_before_footer', 'events_seen', 'events_written',
                    'decisions_written', 'dropped'):
            result[key] = c.u64()
        for key in ('failed', 'limit_reached', 'system_error'):
            result[key] = c.u32()
        core = {}
        for key in ('revision', 'delivered_events', 'missed_events', 'scopes', 'incomplete_scopes'):
            core[key] = c.u64()
        for key in ('enabled', 'capture_failed', 'last_scope_status', 'last_operation_status'):
            core[key] = c.u32()
        result['core'] = core
        require(result['complete_claim'] in (0, 1) and result['failed'] in (0, 1)
                and result['limit_reached'] in (0, 1), 'invalid_flag')
    else:
        require(result['kind'] in (1, 2, 3, 4), 'invalid_kind')
        result['flags'] = c.u32()
        require(result['flags'] <= 3, 'invalid_flag')
        result['job_id'] = c.u64()
        for key in ('position_before', 'reserved_tokens', 'status'):
            result[key] = c.u32()
        size = c.u32()
        require(size < 64, 'identity_limit')
        result['identity'] = c.take(size)
        if result['kind'] == 2:
            d = {}
            for key in ('kind', 'token', 'accepted', 'deferred'):
                d[key] = c.u32()
            require(d['kind'] in (1, 2, 3) and d['accepted'] <= 1 and d['deferred'] <= 1,
                    'invalid_decision')
            d['rng_before'], d['rng_after'] = c.u64(), c.u64()
            d['proposal_token'], d['proposal_probability_bits'] = c.u32(), c.u32()
            counts = [c.u64() for _ in range(9)]
            logits, mapping, mask, history, penalties, proposal, bias, breakers, dry_history = counts
            require(0 < logits <= MAX_ARRAY and mapping in (0, logits) and
                    all(x <= MAX_ARRAY for x in counts[:7]+counts[8:]) and breakers <= MAX_BREAKERS,
                    'array_limit')
            p = {}
            for key in ('temperature_bits', 'top_k_bits', 'top_p_bits', 'min_p_bits'):
                p[key] = c.u32()
            p['min_keep'], p['seed_bits'] = c.u64(), c.u64()
            p['repeat_penalty_bits'], p['repeat_last_n'] = c.u32(), c.u64()
            p['frequency_penalty_bits'], p['presence_penalty_bits'] = c.u32(), c.u32()
            dry = c.u32()
            require(dry <= 1 and (dry or not (breakers or dry_history)), 'invalid_dry')
            if dry:
                p['dry'] = [c.u32() for _ in range(4)]
            d['policy'] = p
            d['logits_bits'], d['logit_ids'] = c.words(logits), c.words(mapping)
            d['allowed'], d['history'] = c.take(mask), c.words(history)
            d['penalties'] = c.take(penalties * 12)
            d['proposal_ids'], d['proposal_probability_bits_array'] = c.words(proposal), c.words(proposal)
            d['bias_bits'] = c.words(bias)
            d['dry_history'] = c.words(dry_history)
            d['breakers'] = []
            for _ in range(breakers):
                head, tail_count = c.u32(), c.u32()
                require(tail_count <= 20, 'invalid_breaker')
                d['breakers'].append((head, c.words(tail_count)))
            result['decision'] = d
        elif result['kind'] == 4:
            outcome = {key: c.u32() for key in ('status', 'emitted', 'stop', 'position')}
            require(outcome['emitted'] <= 32, 'outcome_limit')
            outcome['drafted'], outcome['accepted'] = c.u64(), c.u64()
            outcome['tokens'] = c.words(outcome['emitted'])
            result['outcome'] = outcome
    c.end()
    return result


def frames(path, *, digest=None, dir_fd=None, header_callback=None):
    """Yield framed private records; no GPU, tokenizer, model or mutation."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK,
                 dir_fd=dir_fd)
    with os.fdopen(fd, 'rb') as source:
        def read(count):
            data = source.read(count)
            if digest is not None:
                digest.update(data)
            return data
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and not info.st_mode & 0o077 and info.st_nlink == 1, 'private_file_required')
        header = read(48)
        require(len(header) == 48, 'truncated_header')
        magic, version, size, max_bytes, max_events, max_record, scope_abi, observation_abi = struct.unpack('<8sIIQQQII', header)
        require(magic == b'LIESMP1\0' and version == 1 and size == 48 and scope_abi == 2
                and observation_abi == 1,
                'invalid_header')
        require(1024 <= max_bytes <= MAX_BYTES and 0 < max_events <= MAX_EVENTS
                and 512 <= max_record <= MAX_RECORD and info.st_size <= max_bytes, 'file_limit')
        if header_callback is not None:
            header_callback(max_bytes, max_events, max_record)
        ordinal, position, decisions = 0, 48, 0
        while True:
            raw = read(24)
            require(len(raw) == 24, 'truncated_record')
            marker, count, number = struct.unpack('<8sQQ', raw)
            require(marker == b'LSREC1\0\0' and number == ordinal + 1 and
                    4 <= count <= max_record and count + 8 <= info.st_size - position - 24,
                    'invalid_frame')
            body, tail = read(count), read(8)
            require(len(body) == count and len(tail) == 8, 'truncated_record')
            require(struct.unpack('<Q', tail)[0] == fnv(body, fnv(raw)), 'checksum_mismatch')
            result = decode(body)
            if result['kind'] == 255:
                require(result['bytes_before_footer'] == position and
                        result['events_written'] == ordinal and
                        result['decisions_written'] == decisions, 'footer_count_mismatch')
                require(not read(1), 'trailing_file')
                core = result['core']
                if result['complete_claim']:
                    require(decisions and not result['failed'] and not result['limit_reached']
                            and not result['system_error'] and not result['dropped']
                            and result['events_seen'] == ordinal == core['delivered_events']
                            and core['revision'] and core['scopes'] and not core['missed_events']
                            and not core['capture_failed'] and not core['incomplete_scopes'],
                            'false_complete_claim')
                yield result
                return
            require(ordinal < max_events, 'event_limit')
            ordinal += 1
            decisions += result['kind'] == 2
            position += 32 + count
            yield result


def summary(path):
    counts = {str(k): 0 for k in (1, 2, 3, 4)}
    footer = None
    for event in frames(path):
        if event['kind'] == 255:
            footer = event
        else:
            counts[str(event['kind'])] += 1
    require(footer is not None, 'missing_footer')
    return {'schema': 'synapse-lie.sampling-trace-counts.v1', 'framing_valid': True,
            'events': counts, 'decisions': footer['decisions_written'],
            'dropped': footer['dropped'], 'footer_complete_claim': bool(footer['complete_claim']),
            'final_io_receipt_checked': False, 'qualified_inference': False}


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    try:
        result = summary(args.trace)
    except (InvalidTrace, OSError, MemoryError) as error:
        category = str(error) if isinstance(error, InvalidTrace) else (
            'resource_limit' if isinstance(error, MemoryError) else 'io_error')
        print(json.dumps({'framing_valid': False, 'error': category}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
