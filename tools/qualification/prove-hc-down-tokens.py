#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""HC fragment/load ownership and K-chain proof; no device arithmetic or timing."""
import argparse
import json
from pathlib import Path

ROWS = (96, 97, 127, 128, 1023, 1024, 2047, 2048, 2049, 8192)


def tile(bm, bn, wtm, wtn, bk):
    k, features, threads = 10240, 320, 256
    assert all(v > 0 for v in (bm, bn, wtm, wtn, bk))
    assert bm % wtm == wtm % 16 == wtn % 16 == bk % 32 == k % bk == 0
    waves_m = bm // wtm
    assert 8 % waves_m == 0 and (8 // waves_m) * wtn == bn
    assert features % bm == 0
    stride, chunks_per_row = bk + 8, bk // 8
    operands = []
    for count, feature_operand in ((bm, True), (bn, False)):
        iterations = (count * chunks_per_row + threads - 1) // threads
        written = [t + i * threads for t in range(threads)
                   for i in range(iterations) if t + i * threads < count * chunks_per_row]
        assert len(written) == len(set(written)) == count * chunks_per_row
        read = set()
        for tid in range(threads):
            wave, lane = divmod(tid, 32)
            base = (wave % waves_m) * wtm if feature_operand else (wave // waves_m) * wtn
            for fragment in range((wtm if feature_operand else wtn) // 16):
                row = base + fragment * 16 + lane % 16
                for kk in range(0, bk, 16):
                    read.update((row * chunks_per_row + kk // 8,
                                 row * chunks_per_row + kk // 8 + 1))
        assert read == set(written), 'An operand chunk is omitted or uninitialized'
        for chunk in written:
            row, column = divmod(chunk, chunks_per_row)
            offset = row * stride + column * 8
            assert offset % 8 == 0 and offset + 8 <= count * stride
        operands.append(dict(rows=count, chunks=len(written), vectors_per_thread=iterations))
    outputs = set()
    for tid in range(threads):
        wave, lane = divmod(tid, 32)
        for i in range(wtm // 16):
            for j in range(wtn // 16):
                for e in range(8):
                    pos = ((wave // waves_m) * wtn + j * 16 + 2 * e + lane // 16,
                           (wave % waves_m) * wtm + i * 16 + lane % 16)
                    assert pos not in outputs, 'Duplicate output owner'
                    outputs.add(pos)
    assert outputs == {(t, f) for t in range(bn) for f in range(bm)}
    chains = [[ks + kk for ks in range(0, k, bk)
               for kk in range(chain * 16, bk, 32)] for chain in range(2)]
    assert chains == [list(range(0, k, 32)), list(range(16, k, 32))]
    tails = []
    for rows in ROWS:
        grid = (features // bm, (rows + bn - 1) // bn)
        last = (grid[1] - 1) * bn
        live = {(last + t, f) for t, f in outputs if last + t < rows}
        assert len(live) == (rows - last) * bm
        assert (grid[1] - 1) * bn * features + len(live) * grid[0] == rows * features
        for row_base, count, total in (((grid[0] - 1) * bm, bm, features),
                                        (0, bn, rows), (last, bn, rows)):
            for row in range(count):
                clamped = min(row_base + row, total - 1)
                for ks in (0, k - bk):
                    start = clamped * k + ks
                    assert start % 8 == 0 and 0 <= start < start + bk <= total * k
        tails.append(dict(rows=rows, grid=list(grid), unique_outputs=rows * features))
    return dict(BM=bm, BN=bn, WTM=wtm, WTN=wtn, BK=bk, threads=threads,
                waves=8, NBUF=1, source_LDS_bytes=(bm + bn) * stride * 2,
                outputs_per_CTA=len(outputs), operands=operands,
                ordered_K16_chains=chains, stages=k // bk,
                dynamic_barriers_per_CTA=1 + 2 * (k // bk), tails=tails)


def prove():
    native = tile(64, 32, 16, 16, 256)
    matched = tile(64, 32, 16, 16, 128)
    candidate = tile(64, 64, 16, 32, 128)
    assert native['ordered_K16_chains'] == matched['ordered_K16_chains'] == candidate['ordered_K16_chains']
    assert [v['source_LDS_bytes'] for v in (native, matched, candidate)] == [50688, 26112, 34816]
    assert candidate['outputs_per_CTA'] == 2 * native['outputs_per_CTA']
    rejected = []
    for label, geometry in [('missing token fragment', (64, 64, 16, 16, 128)),
                            ('unsupported tile coverage', (64, 48, 16, 32, 128)),
                            ('incomplete K stage', (64, 64, 16, 32, 192)),
                            ('invalid feature partition', (48, 64, 16, 32, 128))]:
        try:
            tile(*geometry)
        except AssertionError:
            rejected.append(label)
        else:
            raise AssertionError('Invalid geometry accepted: ' + label)
    return dict(passed=True, CPU_only=True, GPU_used=False,
                numerical_qualified=False, performance_assessed=False,
                native=native, matched=matched, candidate=candidate,
                invalid_geometries_rejected=rejected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = prove()
    if args.output:
        with args.output.open('x') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('native', 'matched', 'candidate')}))
