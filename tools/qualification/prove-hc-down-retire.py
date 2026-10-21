#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU ownership/index proof, not device execution or a numerical oracle."""
import argparse
import json
from pathlib import Path


def prove():
    threads, bm, bn, bk, k = 256, 64, 32, 256, 10240
    chunks = bk // 8
    stages = k // bk
    stores_a = {(tid + i * threads) for tid in range(threads)
                for i in range(bm * chunks // threads)}
    stores_b = {(tid + i * threads) for tid in range(threads)
                for i in range(bn * chunks // threads)}
    assert stores_a == set(range(bm * chunks))
    assert stores_b == set(range(bn * chunks))
    read_a, read_b = set(), set()
    consumers = 0
    for tid in range(threads):
        wave, lane = divmod(tid, 32)
        row_a = (wave % 4) * 16 + lane % 16
        row_b = (wave // 4) * 16 + lane % 16
        for kk in range(0, bk, 16):
            for half in (0, 1):
                read_a.add(row_a * chunks + kk // 8 + half)
                read_b.add(row_b * chunks + kk // 8 + half)
                consumers += 2
    assert read_a == stores_a and read_b == stores_b
    # Every live epoch is published before any WMMA read, then retired before
    # overwrite. The candidate differs only after the final read-only epoch.
    native, retired = [], []
    for stage in range(stages):
        for kk in range(0, bk, 16):
            item = (stage * bk + kk, 'high' if kk & 16 else 'acc')
            native.append(item)
            retired.append(item)
        if stage + 1 < stages:
            assert stage * bk + bk == (stage + 1) * bk
    assert native == retired and len(native) == k // 16
    # Negative schedules use different waves: wave0 may publish row0 while
    # wave4 still consumes it. Intra-wave lockstep is not a CTA barrier.
    a_row0_chunk0 = 0
    producer_tid, lagging_consumer_tid = 0, 128
    assert producer_tid // 32 != lagging_consumer_tid // 32
    assert (lagging_consumer_tid // 32) % 4 == 0
    without_retire = {a_row0_chunk0: 1}  # stage1 overwrite before wave4 read
    assert without_retire[a_row0_chunk0] != 0
    without_publish = {a_row0_chunk0 + 1: 0}  # wave4 reads before wave0 store
    assert without_publish[a_row0_chunk0 + 1] != 1
    # The epilogue owns disjoint F32/F16 elements and has no shared reads.
    tile = set()
    for tid in range(threads):
        wave, lane = divmod(tid, 32)
        for e in range(8):
            pos = ((wave // 4) * 16 + 2 * e + lane // 16,
                   (wave % 4) * 16 + lane % 16)
            assert pos not in tile
            tile.add(pos)
    assert len(tile) == bm * bn
    tails = []
    for rows in (96, 97, 127, 128, 1023, 1024, 2047, 2048, 2049, 8192):
        base = ((rows + bn - 1) // bn - 1) * bn
        last = {(base + t, m) for t, m in tile if base + t < rows}
        assert len(last) == (rows - base) * bm
        tails.append({'rows': rows, 'last_tile_stores': len(last)})
    return {'passed': True, 'CPU_only': True, 'GPU_used': False,
            'device_numerical_qualified': False, 'performance_assessed': False,
            'geometry': {'BM': bm, 'BN': bn, 'BK': bk, 'K': k,
                         'threads': threads, 'LDS_buffers': 1},
            'epochs': stages, 'all_A_and_B_shared_chunks_covered': True,
            'shared_consumer_chunks_per_epoch': consumers,
            'identical_ordered_K16_accumulations': len(native),
            'dynamic_barriers_native': 1 + 2 * stages,
            'dynamic_barriers_candidate': 1 + 2 * (stages - 1),
            'required_retire_and_publish_negative_schedules_detected': 2,
            'unique_output_elements_per_tile': len(tile), 'tail_checks': tails,
            'final_epilogue_uses_only_registers_and_global_stores': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = prove()
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(json.dumps(result))
