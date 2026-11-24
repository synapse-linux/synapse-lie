#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reject wrong HC graphs and consume both complete typed CPU reader fixtures."""
import copy
import gzip
import hashlib
import importlib.util
import json
import struct
import tempfile
from pathlib import Path


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


r = module('tokens_review', 'review-hc-down-tokens.py')
legacy = module('half_test', 'test-hc-down-half-only-review.py')


def logs_fixture(reference):
    logs = legacy.logs_fixture()
    for row in logs:
        if 'graph_node' in row:
            arm = row['arm']
            row['symbol'] = r.CANDIDATE if arm else (r.NATIVE if reference == 'native' else r.MATCHED)
            row['grid'] = [5, 32 if arm else 64, 1]
    return logs


def write_full_fixture(root, case_rows=None):
    case_rows = legacy.ROWS if case_rows is None else case_rows
    assert len(case_rows) == 15
    with gzip.open(root/'arrays.bin.gz', 'wb', compresslevel=1) as f:
        f.write(b'LIEHCX01')
        for ident in range(60):
            kind = 0 if ident < 15 else (1 if ident < 18 else 2)
            n = case_rows[ident] if kind == 0 else 2048
            ref = 0 if kind == 0 else (ident - 15 if kind == 1 else 15 + (ident - 18) % 3)
            nw = 0 if kind == 2 else r.base.M*r.base.K + 2*r.base.G
            nx = 0 if kind == 2 else n*r.base.K + 2*r.base.G
            f.write(struct.pack('<8Q', ident, n, kind, ref, nw, nx, r.base.COUNT, 1))
            if ident in (12, 13, 14):
                ww, xx = 1., 2.**(ident - 14)
            elif ident >= 15:
                bank = ident - 15 if kind == 1 else (ident - 18) % 3
                ww, xx = 2.**bank, 1.
            else:
                ww = xx = 0.
            if kind != 2:
                f.write(struct.pack('<e', ww)*nw)
                f.write(struct.pack('<e', xx)*nx)
            a, _, h, hb = legacy.arrays(n, 2560.*ww*xx)
            for data in (a, a, h, hb):
                f.write(data)


def run():
    rejected = []
    def reject(label, fn):
        try:
            fn()
        except (AssertionError, KeyError, ValueError, TypeError, OSError, EOFError):
            rejected.append(label)
        else:
            raise AssertionError('Accepted defect: ' + label)
    for reference in ('native', 'matched'):
        logs = logs_fixture(reference)
        graph = r.graph_check(logs, reference)
        for i, v in enumerate(logs):
            changes = []
            if 'graph_node' in v:
                for j in range(10):
                    bad = copy.deepcopy(logs)
                    bad[i]['arguments'][j] ^= 1
                    reject(f'{reference}/node{i}/arg{j}', lambda: r.graph_check(bad, reference))
                changes = [('symbol', 'wrong'), ('arm', 2), ('grid', [5, 63, 1]),
                           ('block', [128, 1, 1]), ('dynamic_lds', 4), ('bank', 9)]
            if 'graph_bank' in v:
                changes = [(k, v[k] + 1) for k in ('rows', 'weight_bytes', 'input_bytes',
                           'activated_bytes', 'half_bytes', 'weights', 'input', 'activated', 'half')]
            if 'graph_edge' in v:
                changes = [('to', v['from'])]
            for key, value in changes:
                bad = copy.deepcopy(logs)
                bad[i][key] = value
                reject(f'{reference}/row{i}/{key}', lambda: r.graph_check(bad, reference))
        for key in ('graph_node', 'graph_bank', 'graph_edge'):
            i = next(i for i, v in enumerate(logs) if key in v)
            reject(reference + '/missing ' + key, lambda: r.graph_check(logs[:i] + logs[i+1:], reference))
        reject(reference + '/wrong parent', lambda: r.graph_check(logs, 'matched' if reference == 'native' else 'native'))
        reject(reference + '/unknown graph', lambda: r.graph_check(logs + [dict(graph_edge='extra', **{'from': 0, 'to': 1})], reference))

    # A complete independently constructed zero/constant-input protocol. This
    # validates the CPU reader only; it cannot establish GPU correctness/speed.
    with tempfile.TemporaryDirectory(prefix='lie-hc-tokens-reader-', dir=Path(__file__).resolve().parents[2]/'build') as tmp:
        root = Path(tmp)
        write_full_fixture(root)
        for reference in ('native', 'matched'):
            plan = json.dumps(dict(schema='synapse-lie.hc-down-tokens-' + reference + '-component.v1',
                                   cases=['fixture'], performance_assessed=True, array_encoding='hc-chain-typed-v1')).encode()
            (root/'plan.json').write_bytes(plan)
            digest = hashlib.sha256(plan).hexdigest()
            (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
            (root/'fixture.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in logs_fixture(reference)))
            result = r.check(root, digest, reference)
            assert result['full_array_pairs'] == 120 and result['fp64_witnesses'] == 216
            assert result['timed_complete_arrays'] == 168 and result['changed_graph_inputs_checked']
            reject(reference + '/wrong plan hash', lambda: r.check(root, '0'*64, reference))
            (root/'fixture-exit.json').write_text('{"actual_exit_code":1}')
            reject(reference + '/failed fixture', lambda: r.check(root, digest, reference))
            (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
        with (root/'arrays.bin.gz').open('ab') as f:
            f.write(b'invalid-tail')
        reject('trailing archive', lambda: r.check(root, digest, 'matched'))
    return dict(passed=True, CPU_reader_only=True, GPU_used=False,
                references=['native-BK256', 'matched-BK128'], records_per_reference=60,
                invalid_cases_rejected=len(rejected), graph=graph)


if __name__ == '__main__':
    print(json.dumps(run()))
