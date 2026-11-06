# SPDX-License-Identifier: MIT
"""Bounded generic-Q8 archive/transcript review; not proof of GPU provenance.

The independent C17 reader checks every encoded operand and output. This layer
checks recorded eight-argument graph bindings and all timing rounds. A later
window reviewer must also verify build/loaded-image/exit/inventory custody.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

SHAPES = ((2560, 6144), (2560, 640), (2560, 2560), (10240, 2560),
          (512, 2560), (128, 2560), (13, 96), (1, 32), (17, 544))
NATIVE = ('_ZN3lie8qwen_hip6vectorL14mul_mat_vec_q8'
          'ILi1ELb0ELi1ELb0ELb0ELb1ELi1ELb0EEEvPKvS4_PKNS_11hip_formats10block_q8_1EPfjjjj')
CANDIDATE = NATIVE.replace('L14mul_mat_vec_q8',
                           f'L{len("mul_mat_vec_q8_generic_cu")}mul_mat_vec_q8_generic_cu')


def require(value, message):
    if not value:
        raise ValueError(message)


def integer(value, minimum=0, maximum=2**64 - 1):
    return type(value) is int and minimum <= value <= maximum


def pairs(values):
    out = {}
    for key, value in values:
        require(key not in out, 'Duplicate JSON field')
        out[key] = value
    return out


def load_json(raw):
    def invalid(_):
        raise ValueError('Nonfinite JSON constant')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def read_logs(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 2 * 1024**2,
            'Missing or excessive transcript')
    lines = path.read_bytes().splitlines()
    require(len(lines) == 400, 'Transcript must contain exactly 400 records')
    return [load_json(line) for line in lines]


def record_expected(ident):
    if ident < 72:
        shape, step = divmod(ident, 8)
        kind = 0 if step < 5 else 1
    else:
        shape, step = divmod(ident - 72, 87)
        kind = 2 if step < 3 else 3 if step < 45 else 4
    return SHAPES[shape], kind


def transcript(logs):
    require(type(logs) is list and len(logs) == 400 and all(type(x) is dict for x in logs),
            'Incomplete transcript')
    tags = ('numerical_record', 'graph_bank', 'graph_node', 'graph_edge', 'timing_round', 'complete')
    require(all(sum(tag in x for tag in tags) == 1 for x in logs), 'Unknown or ambiguous record')
    require(logs[-1] == dict(complete=True, numerical_pairs=90, full_FP64_rows=204408,
                            graphs=21, changed_input_graph_replays=27, timing_rows=168,
                            array_records=594, archive_closed=True, model_inference=False),
            'Incomplete final device record')
    require(type(logs[-1]['complete']) is bool and type(logs[-1]['archive_closed']) is bool and
            type(logs[-1]['model_inference']) is bool and
            all(type(v) is int for k, v in logs[-1].items()
                if k not in ('complete', 'archive_closed', 'model_inference')),
            'Invalid final field types')
    numerical = [x for x in logs if 'numerical_record' in x]
    expected_ids = list(range(72)) + [72 + s * 87 + b for s in range(6) for b in range(3)]
    require(len(numerical) == 90, 'Numerical coverage differs')
    for row, ident in zip(numerical, expected_ids):
        require(set(row) == {'numerical_record', 'm', 'k', 'rows_checked', 'changed_graph'},
                'Unknown numerical field')
        require(all(integer(row[k]) for k in row if k != 'changed_graph') and
                type(row['changed_graph']) is bool, 'Invalid numerical types')
        (m, k), kind = record_expected(ident)
        require(row == dict(numerical_record=ident, m=m, k=k, rows_checked=m,
                            changed_graph=kind == 1), 'Wrong numerical record or coverage')

    # All Banks/Buffer objects remain allocated for the client's entire qualify()
    # scope. Repeated arm views must share operands, with disjoint full arenas.
    buffers = {}
    for graph in range(21):
        numerical_graph = graph < 9
        shape = graph if numerical_graph else (graph - 9) // 2
        m, k = SHAPES[shape]
        count = 2 if numerical_graph else 3
        banks = [x for x in logs if x.get('graph_bank') == graph]
        nodes = [x for x in logs if x.get('graph_node') == graph]
        edges = [x for x in logs if x.get('graph_edge') == graph]
        require(len(banks) == len(nodes) == count and len(edges) == count - 1,
                'Wrong graph node/bank/edge coverage')
        require(all(integer(x.get('slot')) for x in banks + nodes), 'Invalid graph slot type')
        require({b.get('slot') for b in banks} == {n.get('slot') for n in nodes} == set(range(count)),
                'Duplicate or missing graph slot')
        by_slot = {}
        for b in banks:
            require(set(b) == {'graph_bank', 'slot', 'arm', 'm', 'k', 'bank', 'weights',
                              'input', 'output', 'weight_bytes', 'input_bytes', 'output_bytes',
                              'input_stride'} and all(integer(v) for v in b.values()),
                    'Invalid bank fields or types')
            slot = b['slot']
            arm = slot if numerical_graph else (graph - 9) % 2
            bank = 0 if numerical_graph else slot + 1
            stride = (k + 511) // 512 * 16
            require((b['m'], b['k'], b['arm'], b['bank'], b['input_stride']) == (m, k, arm, bank, stride)
                    and b['weight_bytes'] == m * (k // 32) * 34
                    and b['input_bytes'] == stride * 36 and b['output_bytes'] == m * 4,
                    'Wrong bank shape/arm/stride/span')
            by_slot[slot] = b
            group = ('numerical' if numerical_graph else 'timing', shape, bank)
            for role, guard, alignment in (('weights', 16 * 34, 2), ('input', 16 * 36, 4), ('output', 64, 4)):
                size = b[{'weights': 'weight_bytes', 'input': 'input_bytes', 'output': 'output_bytes'}[role]]
                pointer = b[role]
                require(pointer >= guard and pointer % alignment == 0 and pointer + size + guard < 2**64,
                        'Invalid device address/span')
                key = group + (role, arm if role == 'output' else -1)
                span = (pointer - guard, size + 2 * guard)
                require(key not in buffers or buffers[key] == span, 'Graph rebound a retained bank')
                buffers[key] = span
        for node in nodes:
            require(set(node) == {'graph_node', 'slot', 'arm', 'm', 'k', 'bank', 'grid', 'block',
                                 'dynamic_lds', 'symbol', 'arguments'}, 'Unknown node field')
            require(all(integer(node[k]) for k in ('graph_node', 'slot', 'arm', 'm', 'k', 'bank', 'dynamic_lds')),
                    'Invalid node field type')
            b = by_slot[node['slot']]
            require(all(node[k] == b[k] for k in ('slot', 'arm', 'm', 'k', 'bank')),
                    'Wrong node bank binding')
            require(type(node['grid']) is list and type(node['block']) is list and
                    all(integer(v) for v in node['grid'] + node['block']) and
                    node['grid'] == [m, 1, 1] and node['block'] == [32, 1, 1] and node['dynamic_lds'] == 0,
                    'Wrong native geometry or LDS')
            require(node['symbol'] == (CANDIDATE if b['arm'] else NATIVE), 'Wrong graph kernel symbol')
            args = node['arguments']
            require(type(args) is list and len(args) == 8 and all(integer(v) for v in args) and
                    args == [b['weights'], 0, b['input'], b['output'], k, m, b['input_stride'], 1],
                    'Wrong eight-argument binding')
        require(all(set(e) == {'graph_edge', 'from', 'to'} and all(integer(v) for v in e.values()) for e in edges),
                'Invalid edge field/type')
        require({(e['from'], e['to']) for e in edges} == {(i, i + 1) for i in range(count - 1)},
                'Missing, duplicate or reversed graph dependency')
    for tag in ('graph_bank', 'graph_node', 'graph_edge'):
        require({x[tag] for x in logs if tag in x} == set(range(21)), 'Unknown graph ID')
    spans = list(buffers.values())
    for i, (pointer, size) in enumerate(spans):
        require(all(pointer + size <= other or other + length <= pointer for other, length in spans[:i]),
                'Retained device arenas alias across banks/arms/shapes')

    rounds = [x for x in logs if 'timing_round' in x]
    require(len(rounds) == 168, 'Missing timing round')
    summaries = []
    for shape, (m, k) in enumerate(SHAPES[:6]):
        for graph in (False, True):
            rows = rounds[(shape * 2 + int(graph)) * 14:(shape * 2 + int(graph) + 1) * 14]
            for i, row in enumerate(rows):
                require(set(row) == {'timing_round', 'm', 'k', 'graph', 'warmup', 'first', 'calls_per_arm',
                                     'conditioning_calls_per_arm', 'native_ms', 'candidate_ms'},
                        'Unknown timing field')
                require(all(integer(row[key]) for key in ('timing_round', 'm', 'k', 'first', 'calls_per_arm',
                                                         'conditioning_calls_per_arm')) and
                        type(row['graph']) is bool and type(row['warmup']) is bool, 'Invalid timing types')
                require((row['timing_round'], row['m'], row['k'], row['graph'], row['warmup'], row['first'],
                         row['calls_per_arm'], row['conditioning_calls_per_arm']) ==
                        (i, m, k, graph, i < 2, i % 2, 96, 24), 'Wrong timing protocol/order')
                require(all(type(row[name]) in (int, float) and math.isfinite(row[name]) and row[name] > 0
                            for name in ('native_ms', 'candidate_ms')), 'Invalid timing duration')
            measured = rows[2:]
            require(all(math.isfinite(sum(v[name] for v in measured)) for name in ('native_ms', 'candidate_ms')),
                    'Nonfinite aggregate duration')
            native_per_call = sum(v['native_ms'] for v in measured) / (12 * 96)
            candidate_per_call = sum(v['candidate_ms'] for v in measured) / (12 * 96)
            require(native_per_call > 0 and candidate_per_call > 0, 'Underflowed per-call duration')
            def delta(values):
                value = (sum(v['candidate_ms'] for v in values) / sum(v['native_ms'] for v in values) - 1) * 100
                require(math.isfinite(value), 'Nonfinite latency delta')
                return value
            summaries.append(dict(m=m, k=k, graph=graph, measured_pairs=12,
                                  native_ms_per_call=native_per_call,
                                  candidate_ms_per_call=candidate_per_call,
                                  latency_delta_percent=delta(measured),
                                  improving_pairs=sum(v['candidate_ms'] < v['native_ms'] for v in measured),
                                  order_strata=[dict(first_arm=a, pairs=6,
                                                     latency_delta_percent=delta([v for v in measured if v['first'] == a]))
                                                for a in (0, 1)], all_rounds=rows))
    return dict(numerical_pairs=90, full_FP64_rows=204408, graphs=21, nodes=54, edges=33,
                array_records=594, timing_rows=168, timing=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--transcript', required=True, type=Path)
    parser.add_argument('--checker', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = dict(passed=False, GPU_origin_verified=False, model_inference=False,
               model_qualification_passed=False, future_grant=False)
    try:
        out.update(transcript(read_logs(args.transcript)))
        require(not args.checker.is_symlink() and args.checker.is_file(), 'Missing standalone checker')
        result = subprocess.run([str(args.checker.resolve()), str(args.archive)], capture_output=True,
                                text=True, timeout=600, check=False)
        out['checker_exit_code'] = result.returncode
        out['checker_stdout'] = result.stdout
        out['checker_stderr'] = result.stderr
        expected = dict(passed=True, records=594, numerical_pairs=90, full_FP64_rows=204408,
                        timed_pairs=504, GPU_origin_verified=False, model_inference=False)
        require(result.returncode == 0 and load_json(result.stdout) == expected, 'Full archive check failed')
        out['input_sha256'] = {}
        for name, path in (('checker', args.checker), ('archive', args.archive), ('transcript', args.transcript)):
            with path.open('rb') as stream:
                out['input_sha256'][name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        out['passed'] = True
    except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired) as error:
        out['error'] = repr(error)
    with args.output.open('x') as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(passed=out['passed'], GPU_origin_verified=False, output=str(args.output))))
    return 0 if out['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
