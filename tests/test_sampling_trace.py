#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent wire/bits and fail-closed private trace controls, HOST only."""
import importlib.util
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sampling_trace_reader',
    ROOT / 'tools/qualification/sampling_trace_reader.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def words(value):
    return list(struct.unpack('<' + 'I' * (len(value) // 4), value))


def rejected(path, category=None):
    try:
        list(reader.frames(path))
    except reader.InvalidTrace as error:
        if category:
            assert str(error) == category
    except OSError:
        assert category in (None, 'io_error')
    else:
        raise AssertionError('invalid trace accepted')


def main():
    assert len(sys.argv) == 2
    assert reader.fnv(b'') == 0xcbf29ce484222325
    assert reader.fnv(b'hello') == 0xa430d84680aabd0b
    with tempfile.TemporaryDirectory(prefix='lie-sampling-trace-') as folder:
        root = Path(folder)
        subprocess.run([sys.argv[1], str(root)], check=True)
        original = root / 'roundtrip/sampling.trace'
        frames = list(reader.frames(original))
        assert [x['kind'] for x in frames] == [1, 2, 2, 2, 2, 4, 255]
        assert frames[0]['job_id'] == 57 and frames[0]['flags'] == 1
        assert bytes(frames[0]['identity']) == b'fixture-output'
        assert frames[0]['position_before'] == 19 and frames[0]['reserved_tokens'] == 3
        for index, entry in enumerate(frames[1:5]):
            d = entry['decision']
            assert d['kind'] == (1, 2, 3, 1)[index]
            assert d['accepted'] == (index >= 2) and d['deferred'] == (index == 3)
            assert d['rng_before'] == 2**64 - 3 and d['rng_after'] == 17
            assert words(d['logits_bits']) == [0x7fc01234, 0x7f800000, 0x80000000, 0x3f800000]
            assert words(d['logit_ids']) == [2, 0, 3, 1]
            assert bytes(d['allowed']) == b'\1\0\1\1'
            assert words(d['history']) == [11, 12, 3, 11]
            assert words(d['dry_history']) == [11, 12, 3, 11]
            assert words(d['penalties']) == [11, 3, 1, 2, 0, 1]
            assert words(d['proposal_ids']) == [2, 0, 3, 1]
            assert words(d['proposal_probability_bits_array']) == [0, 0x3f000000, 0x3e800000, 0x3e800000]
            assert words(d['bias_bits']) == [0x3e000000, 0x80000000, 0x3f800000, 0xbf800000]
            assert [(head, words(tail)) for head, tail in d['breakers']] == [(12, [7, 9]), (11, [])]
            p = d['policy']
            assert p['seed_bits'] == 2**64 - 1 and p['min_keep'] == 1 and p['top_k_bits'] == 20
            assert p['repeat_last_n'] == 64 and p['temperature_bits'] == 0x3f333333
            assert p['dry'] == [0x3f800000, 0x3fe00000, 2, 64]
        outcome = frames[5]['outcome']
        assert words(outcome['tokens']) == [3, 1, 2] and outcome['position'] == 22
        assert outcome['drafted'] == outcome['accepted'] == 2 and outcome['emitted'] == 3
        assert frames[6]['complete_claim'] == 1 and frames[6]['events_written'] == 6
        assert original.read_bytes() == (root / 'short-writes/sampling.trace').read_bytes()
        assert original.read_bytes() == (root / 'restrictive-umask/sampling.trace').read_bytes()
        for name in ('event-cap', 'byte-cap', 'record-cap', 'core-incomplete',
                     'invalid-event', 'empty', 'count-mismatch', 'oversized-row', 'bad-tail'):
            result = list(reader.frames(root / name / 'sampling.trace'))[-1]
            assert result['complete_claim'] == 0
        missing = list(reader.frames(root / 'core-incomplete/sampling.trace'))[-2]
        assert missing['kind'] == 3 and missing['job_id'] == 0 and not missing['identity']
        for name in ('io-header', 'io-record'):
            rejected(root / name / 'sampling.trace')
        # The C fixture proves close/fsync fail while a well-framed footer may
        # already exist. Final successful I/O needs its independent receipt.
        for name in ('sync-fault', 'close-fault'):
            result = reader.summary(root / name / 'sampling.trace')
            assert result['footer_complete_claim'] and not result['final_io_receipt_checked']
            assert not result['qualified_inference']
        data = original.read_bytes()
        first_end = 48 + 32 + struct.unpack_from('<Q', data, 56)[0]
        second_end = first_end + 32 + struct.unpack_from('<Q', data, first_end + 8)[0]
        reordered = data[:48] + data[first_end:second_end] + data[48:first_end] + data[second_end:]
        corruptions = [data[:5], data[:-1], data + b'\0', data[:48],
                       data[:48] + b'BADFRAME' + data[56:],
                       data[:120] + bytes([data[120] ^ 1]) + data[121:], reordered]
        for i, content in enumerate(corruptions):
            path = root / ('corrupt-' + str(i))
            path.write_bytes(content);path.chmod(0o600);rejected(path)
        readable = root / 'world-readable'
        readable.write_bytes(data);readable.chmod(0o644);rejected(readable, 'private_file_required')
        alias = root / 'alias';alias.symlink_to(original);rejected(alias, 'io_error')
        linked = root / 'hardlink';os.link(original, linked)
        rejected(linked, 'private_file_required');linked.unlink()
        fifo = root / 'fifo';os.mkfifo(fifo, 0o600);rejected(fifo, 'private_file_required')
        assert reader.summary(original)['decisions'] == 4
    print('Sampling trace independent bits/framing/privacy/corruption controls: PASS (HOST-NOT-INFERENCE)')


if __name__ == '__main__':
    main()
