# SPDX-License-Identifier: MIT
"""Complete real-mask archive oracle; GPU/model provenance is a separate gate."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

helper = Path(__file__).with_name('review-attention-mask-union.py')
spec = importlib.util.spec_from_file_location('lie_attention_union_oracle', helper)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
PRODUCTION = dict(rows=2048, mask_words=2050, layers=12,
                  depths=[8192, 32768, 131072, 262144])
GUARD = 0x5CA17EED


def check_archive(path, metadata, expected=None):
    if not __debug__:
        raise RuntimeError('Qualification requires Python assertions enabled')
    expected = PRODUCTION if expected is None else expected
    assert set(expected) == {'rows', 'mask_words', 'layers', 'depths'}
    rows, pitch, layers = (expected[k] for k in ('rows', 'mask_words', 'layers'))
    depths = expected['depths']
    assert all(type(v) is int for v in (rows, pitch, layers))
    assert 0 < rows <= 2048 and 0 < pitch <= 2050 and 0 < layers <= 48
    assert type(depths) is list and 0 < len(depths) <= 4
    assert all(type(d) is int and rows <= d <= 262144 and (d+127)//128 <= pitch for d in depths)
    assert depths == sorted(set(depths))
    count = layers * len(depths)
    groups = (rows+3)//4
    mask_bytes = rows*pitch*4
    count_bytes = (groups*7+2)*4
    size = 48 + count*(148 + 2*mask_bytes + count_bytes) + 16
    path = Path(path)
    assert not path.is_symlink() and path.is_file() and path.stat().st_size == size
    meta = json.loads(Path(metadata).read_text())
    assert set(meta) == {'complete', 'records', 'expected_records', 'actual_client_exit',
                         'first_error', 'diagnostic_only', 'model_timing_usable'}
    assert meta['complete'] is True and meta['diagnostic_only'] is True
    assert meta['model_timing_usable'] is False
    for key, value in [('records', count), ('expected_records', count),
                       ('actual_client_exit', 0), ('first_error', 0)]:
        assert type(meta[key]) is int and meta[key] == value, key
    records = []
    original_functions, counter_functions, streams = {}, set(), set()
    with path.open('rb') as stream:
        def take(n):
            assert 0 <= n <= 2048*2050*4
            raw = stream.read(n)
            assert len(raw) == n, 'Truncated model-mask archive'
            return raw
        assert take(8) == b'LIEAMO1\0'
        header = struct.unpack('<10I', take(40))
        assert header == (1, rows, pitch, layers, len(depths),
                          *(depths+[0]*(4-len(depths))), count)
        for index in range(count):
            assert take(4) == b'ROW1'
            fields = struct.unpack('<16I', take(64))
            depth_index, ordinal = divmod(index, layers)
            start = depths[depth_index]-rows
            late = int(start >= 65536)
            assert fields == (index, depth_index, ordinal, rows, start, pitch,
                              24, 2, 256, 4, 2048, late, 0, groups, 1, 1)
            addresses = struct.unpack('<10Q', take(80))
            q, gate, k, v, mask, out, ordered_stream, original, counter, device = addresses
            assert all(addresses[i] for i in (0, 1, 2, 3, 4, 5, 7, 8, 9))
            assert not any(x % 4 for x in (q, gate, mask, out, device))
            assert not k % 2 and not v % 2
            assert mask <= (1 << 64)-1-mask_bytes
            assert device <= (1 << 64)-1-(count_bytes-8)
            assert device+count_bytes-8 <= mask or mask+mask_bytes <= device
            assert original != counter
            if late in original_functions:
                assert original_functions[late] == original
            original_functions[late] = original
            counter_functions.add(counter)
            streams.add(ordered_stream)
            before, after = take(mask_bytes), take(mask_bytes)
            assert before == after, 'Original model mask changed'
            values = struct.unpack('<'+'I'*(groups*7+2), take(count_bytes))
            assert values[0] == values[-1] == GUARD, 'Counter guard changed'
            shape = dict(rows=rows, start_pos=start, mask_words=pitch)
            truth = module.oracle(before, shape)
            assert list(values[1:-1]) == truth, 'Incorrect complete GPU counter output'
            records.append(dict(index=index, depth=depths[depth_index],
                call_ordinal=ordinal, groups=groups, full_counts_checked=groups*7,
                mask_sha256=hashlib.sha256(before).hexdigest(),
                single_block_visits=sum(truth[i] for i in range(len(truth)) if i % 7 < 4),
                pair_block_visits=sum(truth[i] for i in range(len(truth)) if 4 <= i % 7 < 6),
                quad_block_visits=sum(truth[6::7])))
        assert take(16) == b'END1'+struct.pack('<3I', count, 0, 1)
        assert not stream.read(1), 'Trailing model-mask archive bytes'
    assert len(counter_functions) == len(streams) == 1
    assert len(set(original_functions.values())) == len(original_functions)
    return dict(passed=True, records=records, complete_array_records=count,
                complete_counts_checked=count*groups*7,
                raw_masks_immutable=True, guards=True, independent_big_integer_oracle=True,
                actual_GPU_launch_proven=False, model_provenance_proven=False,
                performance_assessed=False, model_timing_usable=False)
