# SPDX-License-Identifier: MIT
"""Compare production C scheduling against unchanged frozen upstream bodies.

Only integer/time scheduling metadata is used. No Torch import, model load,
numerical CPU forward or GPU qualification is supplied by this test.
"""
import ast
import __future__
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def function(path, name, namespace):
    tree = ast.parse(path.read_text())
    body = next(node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == name)
    assert not body.decorator_list
    module = ast.Module(body=[body], type_ignores=[])
    exec(compile(module, str(path), 'exec', flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


root = Path(sys.argv[2])
upstream = root/'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda'
namespace = {'PREFILL_ROWS': 2048, 'PASS_MIN': 128, 'ENDS': 16, 'FILL_GUARD': 8}
function(upstream/'prompt_plan.py', 'pass_limit', namespace)
for name in ['_pass_rows', '_order', '_pieces', '_timed']:
    function(upstream/'multi.py', name, namespace)
records = [json.loads(line) for line in subprocess.check_output(
    [sys.argv[1], '--observations'], text=True).splitlines()]
timing_owner = SimpleNamespace(round_s=None, row_s=None)
selected = timed = 0
for record in records:
    if 'timed' in record:
        namespace['_timed'](timing_owner, record['seconds'], record['rows'])
        assert timing_owner.round_s == record['round_seconds']
        assert (timing_owner.row_s or 0) == record['row_seconds']
        timed += 1
        continue
    o, t = record['options'], record['timing']
    assert (o['live_rows'], o['minimum'], o['ends'], o['guard']) == (2048, 128, 16, 8)
    requests = sorted(record['requests'], key=lambda r: r['arrival'])
    streams = [SimpleNamespace(sid=r['arrival'], prompt=range(r['length']),
                               background=bool(r['background'])) for r in requests]
    by_id = {r['arrival']: r for r in requests}
    owner = SimpleNamespace(prefill_rows=o['rows'], share=o['share'],
        round_s=t['round_seconds'] if t['has_round'] else None,
        row_s=t['row_seconds'] if t['has_row'] else None,
        streams={0: SimpleNamespace(done=False)} if record['live'] else {},
        filling=streams, passed={r['arrival']: r['passed'] for r in requests},
        fills={r['arrival']: [SimpleNamespace(stops=[r['next_stop']] if r['next_stop'] else []),
                              False, r['start'], None] for r in requests})
    owner._order = lambda: namespace['_order'](owner)
    owner._pass_rows = lambda: namespace['_pass_rows'](owner)
    assert owner._pass_rows() == record['limit'], record['case']
    expected = [[by_id[s.sid]['slot'], start, rows, int(start+rows == len(s.prompt))]
                for s, start, rows in namespace['_pieces'](owner)]
    assert expected == record['pieces'], (record['case'], expected, record['pieces'])
    selected += 1
assert selected == 16 and timed == 6
print(f'{selected} original pass selections and {timed} original EWMA observations match')
