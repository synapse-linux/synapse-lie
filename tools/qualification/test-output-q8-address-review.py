# SPDX-License-Identifier: MIT
"""Reject wrong arrays/oracles/ABI/graph/timing before any GPU qualification."""
import copy
import importlib.util
import io
import json
import struct
from pathlib import Path

import numpy as np

path = Path(__file__).with_name('review-output-q8-address.py')
spec = importlib.util.spec_from_file_location('output_review', path)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
refused = 0


def reject(function, *args):
    global refused
    try:
        function(*args)
    except (AssertionError, ValueError, KeyError, TypeError, StopIteration):
        refused += 1
    else:
        raise AssertionError('Reader accepted deliberately invalid evidence')


def main():
    n, count = 1024, 1024 * r.M + 2 * r.G
    first = r.CANARY * r.G + struct.pack('<f', 1.) * (4096 - r.G)
    r.check_chunk(first, first, 0, n, count)
    wrong = bytearray(first); wrong[-1] ^= 1
    reject(r.check_chunk, first, bytes(wrong), 0, n, count)
    wrong = bytearray(first); wrong[0] ^= 1
    reject(r.check_chunk, bytes(wrong), bytes(wrong), 0, n, count)
    wrong = bytearray(first); wrong[4 * r.G:4 * r.G + 4] = r.CANARY
    reject(r.check_chunk, bytes(wrong), bytes(wrong), 0, n, count)
    reject(r.check_chunk, first[:-1], first[:-1], 0, n, count)
    reject(r.arrays_check, io.BytesIO())
    reject(r.oracle_check, io.BytesIO(), {})
    weights = np.zeros((4, r.K // 32, 34), dtype='u1')
    for row in range(4):
        weights[row, :, 0] = 0; weights[row, :, 1] = 0x3c
        weights[row, :, 2:] = row + 1
    x = np.repeat(np.arange(1, 5, dtype='<f2')[:, None], r.K, axis=1)
    out = np.empty((2, 4, 4), dtype='<f4')
    for t in range(4):
        for row in range(4):
            out[:, t, row] = r.K * (t + 1) * (row + 1)
    assert r.witness_check(weights.tobytes(), x.tobytes(), out.tobytes()) == 0
    corrupt = out.copy(); corrupt[:, 0, 0] += 100
    reject(r.witness_check, weights.tobytes(), x.tobytes(), corrupt.tobytes())
    corrupt = out[:, :, ::-1].copy()
    reject(r.witness_check, weights.tobytes(), x.tobytes(), corrupt.tobytes())
    badw = weights.copy(); badw[0, 0, 1] = 0x40
    reject(r.witness_check, badw.tobytes(), x.tobytes(), out.tobytes())
    badw = weights.copy(); badw[0, 0, :2] = [0xff, 0x7f]
    reject(r.witness_check, badw.tobytes(), x.tobytes(), out.tobytes())
    reject(r.witness_check, weights.tobytes()[:-1], x.tobytes(), out.tobytes())
    symbols = dict(parent='_Znative', candidate='_Zbuffer')
    bindings = [[0x100000000, 0x200000000, 0x300000000, 2048],
                [0x100000000, 0x200000000, 0x400000000, 2048]]
    nodes = []
    for i, b in enumerate(bindings):
        values = b[:3] + [2048, r.M, r.K, 0, 0, 0, 0, 0]
        nodes.append(dict(id=i, name=symbols['candidate' if i else 'parent'], grid=[16, 10, 1],
                          block=[256, 1, 1], dynamic_lds=0,
                          argument_hex=[struct.pack('<Q', v).hex() for v in values] + [bytes(72).hex()]))
    graph = dict(output_graph=True, timing_arm=-1, bindings=bindings, nodes=nodes, edges=[[0, 1]])
    assert r.graph_check(graph, symbols, -1) == dict(nodes=2, argument_values=24, edges=1)
    for key, value in [('name', '_Zwrong'), ('grid', [16, 11, 1]), ('block', [128, 1, 1]),
                       ('dynamic_lds', 4), ('id', 1)]:
        bad = copy.deepcopy(graph); bad['nodes'][0][key] = value
        reject(r.graph_check, bad, symbols, -1)
    for slot in range(12):
        bad = copy.deepcopy(graph); bad['nodes'][0]['argument_hex'][slot] = '00'
        reject(r.graph_check, bad, symbols, -1)
    bad = copy.deepcopy(graph); bad['edges'] = [[1, 0]]
    reject(r.graph_check, bad, symbols, -1)
    bad = copy.deepcopy(graph); bad['bindings'][1][2] = bindings[0][2]
    reject(r.graph_check, bad, symbols, -1)
    times = [dict(timing_round=i, warmup=i < 2, first=i % 2, calls=48, conditioning_calls=24,
                  native_ms=144., candidate_ms=140.) for i in range(14)]
    assert r.timing_check(times)['faster_pairs'] == 12
    for key, value in [('native_ms', 0.), ('candidate_ms', -1.), ('native_ms', float('nan')),
                       ('calls', 47), ('conditioning_calls', 23), ('first', 1), ('warmup', True)]:
        bad = copy.deepcopy(times); bad[2][key] = value
        reject(r.timing_check, bad)
    reject(r.timing_check, times[:-1])
    payload = bytes(range(34))
    data = bytearray()
    for phase in (0, 2):
        for arm in range(2):
            observed = bytes([0xa5]) * 64 + payload + bytes([0xa5]) * 64
            data += struct.pack('<8I', 0x51524238, 1, phase, arm, len(payload), 64, len(observed), 0) + observed
    raw = r.sibling('review-ssm-q8-byte-transport')
    assert len(raw.check_archive(io.BytesIO(data), payload, phases=(0, 2))) == 4
    bad = data.copy(); bad[32 + 64] ^= 1
    reject(raw.check_archive, io.BytesIO(bad), payload, (0, 2))
    reject(raw.check_archive, io.BytesIO(data[:-1]), payload, (0, 2))
    reject(raw.check_archive, io.BytesIO(data + b'!'), payload, (0, 2))
    assert refused >= 40
    print(json.dumps(dict(passed=True, GPU_used=False, rejecting_controls=refused,
                          full_array_required_store_guard=True, encoded_FP64_oracle=True,
                          actual_graph_argument_reader=True, timing_and_transport_reader=True)))


if __name__ == '__main__':
    main()
