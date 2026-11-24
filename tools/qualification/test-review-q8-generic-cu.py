# SPDX-License-Identifier: MIT
"""Adversarial CPU-only transcript fixtures, not a GPU acceptance report."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location('review', Path(__file__).with_name('review-q8-generic-cu.py'))
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def fixture():
    logs = []
    shapes = ((2560, 6144), (2560, 640), (2560, 2560), (10240, 2560),
              (512, 2560), (128, 2560), (13, 96), (1, 32), (17, 544))
    next_address = 0x100000000
    banks = {}
    def allocation(size, guard):
        nonlocal next_address
        base = next_address
        next_address += ((size + guard * 2 + 4095) // 4096 + 1) * 4096
        return base + guard
    def graph(ident, shape, numerical):
        m, k = shapes[shape]
        for slot in range(2 if numerical else 3):
            arm = slot if numerical else (ident - 9) % 2
            bank = 0 if numerical else slot + 1
            key = (numerical, shape, bank)
            wb, xb, ob, stride = m * (k // 32) * 34, (k + 511) // 512 * 16 * 36, m * 4, (k + 511) // 512 * 16
            if key not in banks:
                banks[key] = [allocation(wb, 544), allocation(xb, 576), allocation(ob, 64), allocation(ob, 64)]
            w, x, *y = banks[key]
            logs.append(dict(graph_bank=ident, slot=slot, arm=arm, m=m, k=k, bank=bank,
                             weights=w, input=x, output=y[arm], weight_bytes=wb, input_bytes=xb,
                             output_bytes=ob, input_stride=stride))
        saved = logs[-(2 if numerical else 3):]
        for slot, b in enumerate(saved):
            logs.append(dict(graph_node=ident, slot=slot, arm=b['arm'], m=m, k=k, bank=b['bank'],
                             grid=[m, 1, 1], block=[32, 1, 1], dynamic_lds=0,
                             symbol=review.CANDIDATE if b['arm'] else review.NATIVE,
                             arguments=[b['weights'], 0, b['input'], b['output'], k, m, stride, 1]))
        for slot in range(1 if numerical else 2):
            logs.append(dict(graph_edge=ident, **{'from': slot, 'to': slot + 1}))
    for shape, (m, k) in enumerate(shapes):
        for step in range(5):
            logs.append(dict(numerical_record=shape * 8 + step, m=m, k=k, rows_checked=m, changed_graph=False))
        graph(shape, shape, True)
        for step in range(5, 8):
            logs.append(dict(numerical_record=shape * 8 + step, m=m, k=k, rows_checked=m, changed_graph=True))
    for shape, (m, k) in enumerate(shapes[:6]):
        for bank in range(3):
            logs.append(dict(numerical_record=72 + shape * 87 + bank, m=m, k=k, rows_checked=m, changed_graph=False))
        for arm in range(2):
            graph(9 + shape * 2 + arm, shape, False)
        for captured in (False, True):
            for i in range(14):
                logs.append(dict(timing_round=i, m=m, k=k, graph=captured, warmup=i < 2, first=i % 2,
                                 calls_per_arm=96, conditioning_calls_per_arm=24,
                                 native_ms=1.0 + i / 100, candidate_ms=1.1 + i / 100))
    logs.append(dict(complete=True, numerical_pairs=90, full_FP64_rows=204408, graphs=21,
                     changed_input_graph_replays=27, timing_rows=168, array_records=594,
                     archive_closed=True, model_inference=False))
    return logs


def main():
    original = fixture()
    result = review.transcript(original)
    assert result['nodes'] == 54 and len(result['timing']) == 12
    assert all(x['latency_delta_percent'] > 0 for x in result['timing'])  # Retain slower cells.
    refused = 0
    def rejection(change):
        nonlocal refused
        values = copy.deepcopy(original)
        change(values)
        try:
            review.transcript(values)
        except (ValueError, KeyError):
            refused += 1
        else:
            raise AssertionError('Corrupted transcript accepted')
    def edit(tag, field, value):
        return lambda values: next(x for x in values if tag in x).__setitem__(field, value)
    for field, value in (('numerical_record', 1), ('rows_checked', 4), ('changed_graph', 0), ('m', True), ('k', 640)):
        rejection(edit('numerical_record', field, value))
    for field, value in (('weights', 0), ('input_stride', 1), ('weight_bytes', 0), ('bank', 3), ('arm', False)):
        rejection(edit('graph_bank', field, value))
    for field, value in (('symbol', review.NATIVE + 'wrong'), ('grid', [1, 1, 1]), ('block', [64, 1, 1]),
                         ('dynamic_lds', 32), ('arguments', [1] * 8), ('slot', 1), ('bank', 1)):
        rejection(edit('graph_node', field, value))
    for field, value in (('from', 1), ('to', 0), ('graph_edge', 90)):
        rejection(edit('graph_edge', field, value))
    for field, value in (('native_ms', 0), ('candidate_ms', -1), ('candidate_ms', float('nan')),
                         ('native_ms', float('inf')), ('first', 1), ('warmup', False), ('graph', 0),
                         ('calls_per_arm', 1), ('conditioning_calls_per_arm', 0), ('timing_round', 1)):
        rejection(edit('timing_round', field, value))
    rejection(lambda values: values.pop())
    rejection(lambda values: values.append(values[-1]))
    rejection(lambda values: values[-1].__setitem__('complete', 1))
    rejection(lambda values: values[-1].__setitem__('archive_closed', False))
    rejection(lambda values: values[-1].__setitem__('full_FP64_rows', 4))
    def alias(values):
        bank = next(x for x in values if x.get('graph_bank') == 10 and x['slot'] == 1)
        first = next(x for x in values if x.get('graph_bank') == 10 and x['slot'] == 0)
        old = bank['weights']; new = first['weights']
        for row in values:
            if row.get('weights') == old:
                row['weights'] = new
            if 'arguments' in row and row['arguments'][0] == old:
                row['arguments'][0] = new
    rejection(alias)
    for native, candidate in ((1e308, 1.0), (1e-300, 1e300), (5e-324, 5e-324)):
        def extreme(values):
            for row in values:
                if 'timing_round' in row:
                    row['native_ms'] = native
                    row['candidate_ms'] = candidate
        rejection(extreme)
    for raw in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
        try:
            review.load_json(raw)
        except ValueError:
            refused += 1
        else:
            raise AssertionError('Invalid JSON accepted')
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open('x') as stream:
            for row in original:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=True, positive_transcript_rows=len(original), mutants_rejected=refused,
                         slow_cells_retained=12, GPU_used=False)))


if __name__ == '__main__':
    main()
