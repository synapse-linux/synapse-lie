# SPDX-License-Identifier: MIT
"""Run the real complete-array reader and deliberately corrupt paired evidence."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def run(reader):
    tested = module('hc_panel_reader_tested', reader)
    shared = module('hc_panel_saved_fixture', HERE/'test-hc-down-fixed-surface-review.py')
    legacy = module('hc_panel_original_numeric', HERE/'review-hc-down-chain.py')
    names = ('_ZN3lie8qwen_hip7hc_downparent', '_ZN3lie8qwen_hip7hc_downpanel')
    logs = shared.logs_fixture()
    for row in logs:
        if 'graph_node' in row:
            row['symbol'] = names[row['arm']]
            if row['arm'] == 0:
                row['arguments'] = row['arguments'][:3] + [row['arguments'][8]]
            else:
                row['grid'] = [3, 64, 1]
    logs.insert(-1, dict(conditioning=True, idle_ms_per_arm=500,
        graph_replays_per_arm=64, complete_calls_per_arm=192, excluded_from_events=True))
    refused = 0

    def reject(call):
        nonlocal refused
        try:
            call()
        except (AssertionError, KeyError, ValueError, TypeError, OSError, EOFError):
            refused += 1
        else:
            raise AssertionError('Invalid paired-panel evidence accepted')

    assert tested.graph_check(logs, names)['explicit_arguments'] == 32
    for i, row in enumerate(logs):
        if 'graph_node' in row:
            for arg in range(4):
                bad = copy.deepcopy(logs)
                bad[i]['arguments'][arg] ^= 1
                reject(lambda: tested.graph_check(bad, names))
            for key, value in [('symbol', 'wrong'), ('arm', 2), ('grid', [5, 63, 1]),
                               ('block', [128, 1, 1]), ('dynamic_lds', 4),
                               ('arguments', row['arguments']+[0])]:
                bad = copy.deepcopy(logs)
                bad[i][key] = value
                reject(lambda: tested.graph_check(bad, names))
            bad = copy.deepcopy(logs)
            bad[i]['grid'] = [5 if row['arm'] else 3, 64, 1]
            reject(lambda: tested.graph_check(bad, names))
        if 'graph_edge' in row:
            bad = copy.deepcopy(logs)
            bad[i]['to'] = bad[i]['from']
            reject(lambda: tested.graph_check(bad, names))
    for key in ['graph_node', 'graph_bank', 'graph_edge']:
        bad = copy.deepcopy(logs)
        bad.pop(next(i for i, row in enumerate(bad) if key in row))
        reject(lambda: tested.graph_check(bad, names))
    with tempfile.TemporaryDirectory(prefix='lie-hc-panel-reader-') as temporary:
        root = Path(temporary)
        shared.shared.write_full_fixture(root, tested.ROWS)
        plan = dict(schema=tested.SCHEMA, cases=['fixture'], performance_assessed=True,
            array_encoding='hc-chain-typed-v1', axis='original-F16-B-tile-two-feature-panels',
            variant_pair=[0, 1], function_symbols=dict(parent=names[0], candidate=names[1]))
        raw = json.dumps(plan).encode()
        (root/'plan.json').write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')

        def save(rows):
            (root/'fixture.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))

        save(logs)
        result = tested.check(root, digest)
        assert result['private_candidate_array_pairs'] == 104
        assert result['native_fallback_array_pairs'] == 16
        assert result['fp64_witnesses'] == 216 and result['negative_controls'] == 36
        reject(lambda: legacy.check(root, digest, schema=tested.SCHEMA, parent_kernels=1,
            graph_validator=lambda rows: tested.graph_check(rows, names)))
        reject(lambda: tested.check(root, '0'*64))
        for key, value in [('idle_ms_per_arm', 0), ('graph_replays_per_arm', 63),
                           ('complete_calls_per_arm', 191), ('excluded_from_events', False)]:
            bad = copy.deepcopy(logs)
            next(row for row in bad if 'conditioning' in row)[key] = value
            save(bad)
            reject(lambda: tested.check(root, digest))
        save([row for row in logs if 'conditioning' not in row])
        reject(lambda: tested.check(root, digest))
        save(logs)
        (root/'fixture-exit.json').write_text('{"actual_exit_code":1}')
        reject(lambda: tested.check(root, digest))
        (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
        with (root/'arrays.bin.gz').open('ab') as stream:
            stream.write(b'invalid-tail')
        reject(lambda: tested.check(root, digest))
    return dict(passed=True, CPU_only=True, GPU_used=False, real_inner_reader_exercised=True,
        full_CPU_reader_array_pairs=120, FP64_witnesses=216, deliberate_array_faults=36,
        invalid_graph_or_protocol_controls=refused, numerical_GPU_parity_claimed=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reader', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.reader)))
