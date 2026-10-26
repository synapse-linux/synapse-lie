# SPDX-License-Identifier: MIT
"""Independent complete-array integer oracle; does not prove a GPU launch."""
import array
import hashlib
from pathlib import Path
import struct
import sys

MAGIC = b'LIEAUN1\0'
TRAILER = b'END1'
MAX_ARCHIVE_BYTES = 192 * 1024**2


def cases():
    result = []
    for rows in (1, 2, 3, 4, 5, 7, 8, 9, 17, 33):
        for context in (8192, 32768, 262144):
            i = len(result)
            result.append(dict(index=i, rows=rows, start_pos=context-rows,
                               mask_words=2050, pattern=i % 4,
                               seed=(0x9E3779B9 ^ i)))
    for context in (8192, 262144):
        i = len(result)
        result.append(dict(index=i, rows=2048, start_pos=context-2048,
                           mask_words=2050, pattern=i % 4, seed=(0x9E3779B9 ^ i)))
    for _ in range(3):
        i = len(result)
        result.append(dict(index=i, rows=9, start_pos=32768-9,
                           mask_words=2050, pattern=2, seed=(0x9E3779B9 ^ i)))
    assert len(result) == 35
    return result


def input_bytes(spec):
    """Public deterministic synthetic recipe; never a model tensor."""
    rows, pitch, mode, seed = (spec[k] for k in ('rows','mask_words','pattern','seed'))
    assert mode in (0,1,2,3) and type(seed) is int and 0 < seed <= 0xffffffff
    values = array.array('I')
    assert values.itemsize == 4
    for row in range(rows):
        for word in range(pitch):
            if mode == 2:
                seed ^= (seed << 13) & 0xffffffff
                seed ^= seed >> 17
                seed ^= (seed << 5) & 0xffffffff
                bits = seed
            else:
                bits = (0xffffffff if mode == 1 or (mode == 3 and word < 16)
                        else 1 << (row % 32) if mode == 3 and word == 16 + row % 5 else 0)
            values.append(bits)
    if sys.byteorder != 'little':
        values.byteswap()
    return values.tobytes()


def oracle(raw, spec):
    """Whole-row arbitrary-precision bitsets; independent of the GPU word loop."""
    rows, start, pitch = (spec[k] for k in ('rows','start_pos','mask_words'))
    assert 0 < rows <= 2048 and 0 <= start and start + rows <= 262144
    assert (start + rows + 127)//128 <= pitch <= 2050
    assert len(raw) == rows * pitch * 4
    masks = [int.from_bytes(raw[i*pitch*4:(i+1)*pitch*4], 'little') for i in range(rows)]
    counts = []
    for first in range(0, rows, 4):
        ranges = [(first+i,1)for i in range(4)] + [(first,2),(first+2,2),(first,4)]
        for begin, width in ranges:
            end = min(begin + width, rows)
            if begin >= rows:
                counts.append(0)
                continue
            n_blocks = (start + end + 3)//4
            tail = (start + begin + 1)//4
            full = (1 << n_blocks)-1
            selected = full ^ ((1 << tail)-1)
            for row in range(begin,end):
                selected |= masks[row]
            counts.append((selected & full).bit_count())
    assert len(counts) == ((rows+3)//4)*7
    return counts


def read_exact(stream, size):
    assert type(size) is int and 0 <= size <= 2048*2050*4
    value = stream.read(size)
    assert len(value) == size, 'Truncated counter archive'
    return value


def check_archive(path, expected=None):
    path = Path(path)
    assert path.is_file() and path.stat().st_size <= MAX_ARCHIVE_BYTES
    specs = cases() if expected is None else expected
    assert specs and len(specs) <= 35
    records, input_hashes, nonzero = [], [], 0
    with path.open('rb') as stream:
        assert read_exact(stream,8) == MAGIC
        assert struct.unpack('<I',read_exact(stream,4))[0] == len(specs)
        for spec in specs:
            header = struct.unpack('<8I', read_exact(stream,32))
            i,rows,start,pitch,groups,n_mask,n_output,reserved = header
            assert (i,rows,start,pitch) == tuple(spec[k]for k in ('index','rows','start_pos','mask_words'))
            assert 0 < rows <= 2048 and start + rows <= 262144
            assert (start+rows+127)//128 <= pitch <= 2050
            assert groups == (rows+3)//4 and n_mask == rows*pitch and n_output == groups*7
            assert reserved == 0
            before = read_exact(stream,n_mask*4)
            after = read_exact(stream,n_mask*4)
            assert before == after, 'Mask changed'
            assert before == input_bytes(spec), 'Input recipe differs'
            actual = [x[0]for x in struct.iter_unpack('<I',read_exact(stream,n_output*4))]
            saved_expected = [x[0]for x in struct.iter_unpack('<I',read_exact(stream,n_output*4))]
            guard_before,guard_after = struct.unpack('<2I',read_exact(stream,8))
            assert guard_before == guard_after == 0x5ca17eed
            truth = oracle(before,spec)
            assert actual == truth, 'Incorrect device counter output'
            assert saved_expected == truth, 'Incorrect saved CPU witness'
            nonzero += sum(v != 0 for v in actual)
            digest = hashlib.sha256(before).hexdigest()
            input_hashes.append(digest)
            records.append(dict(index=i,rows=rows,groups=groups,full_counts_checked=n_output,
                                mask_sha256=digest,guards=True,immutable=True))
        assert read_exact(stream,4) == TRAILER
        assert struct.unpack('<I',read_exact(stream,4))[0] == len(specs)
        assert not stream.read(1), 'Trailing counter archive bytes'
    assert nonzero, 'Empty diagnostic evidence'
    if expected is None:
        assert len(set(input_hashes[-3:])) == 3, 'Graph replay inputs unchanged'
    return dict(passed=True,records=records,complete_array_records=len(records),
                complete_counts_checked=sum(r['full_counts_checked']for r in records),
                raw_masks_immutable=True,guards=True,independent_big_integer_oracle=True,
                actual_GPU_launch_proven=False,model_inference=False,performance_assessed=False)
