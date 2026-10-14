# SPDX-License-Identifier: MIT
"""Compare actual C17 acceptance with unchanged original metadata methods.

No CPU neural forward, DEVICE arithmetic emulation or GPU performance test.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--accept-binary', type=Path, required=True)
parser.add_argument('--collective-binary', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
original = root / 'third_party/tensorfold-v061-path/src/tensorfold'
streams = original / 'cuda/streams.py'
forward = original / 'families/qwen4_exp/cuda/forward.py'
gdn = original / 'families/qwen4_exp/cuda/gdn_multi.py'


def load_function(path, name, namespace):
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace[name]


accept = load_function(streams, 'accept', {})
keep = load_function(gdn, 'keep', {})
shifts = []


class Matrix:
    def __init__(self, name):
        self.name = name

    def __getitem__(self, key):
        piece = key[1]
        return self.name, piece.start, piece.stop


class Window:
    shape = (3, 10240)

    def __getitem__(self, key):
        assert key is None
        return self


def shift(window, rows, kept, channels):
    shifts.append([rows[0], rows[1], rows[2], kept])


commit = load_function(forward, 'commit', {'np': np, 'shift_windows': shift,
                                        'torch': SimpleNamespace(no_grad=lambda: lambda fn: fn)})
cases = []
rng = random.Random(1729)
for i in range(1800):
    rows = 1 + i % 64
    tokens = [rng.randrange(12) for _ in range(rows)]
    parents = [rng.randrange(-2, rows + 3) for _ in range(rows)]
    sampled = [rng.randrange(12) for _ in range(rows)]
    if i % 3 == 0:
        parents = list(range(-1, rows - 1))
        sampled = tokens[1:] + [rng.randrange(12)]
        if i % 2:
            sampled[rng.randrange(rows)] = 99
    elif i % 3 == 1:
        # Non-monotonic parent keys and a complete root-connected tree path.
        order = list(range(1, rows))
        rng.shuffle(order)
        previous = 0
        for child in order:
            parents[child] = previous
            sampled[previous] = tokens[child]
            previous = child
    room = rng.randrange(129)
    eos = rng.sample(list(range(12)), i % 4)
    cases.append((tokens, parents, sampled, room, eos))
data = []
expected = []
for tokens, parents, sampled, room, eos in cases:
    data.append(' '.join(map(str, [len(tokens), room, len(eos)] + tokens + parents + sampled + eos)))
    path, terminal = accept(tokens, parents, sampled, room, eos)
    expected.append({'path': path, 'terminal': terminal})
command = [str(args.accept_binary.resolve()), '--oracle']
completed = subprocess.run(command, input='\n'.join(data) + '\n', text=True, capture_output=True)
assert completed.returncode == 0, (completed.returncode, completed.stderr)
observed = [json.loads(line) for line in completed.stdout.splitlines()]
assert observed == expected

completed = subprocess.run([str(args.collective_binary.resolve()), '--verification-traces'],
                           text=True, capture_output=True)
assert completed.returncode == 0, (completed.returncode, completed.stderr)
traces = [json.loads(line) for line in completed.stdout.splitlines()]
assert len(traces) == 38
for trace in traces:
    rows, at = trace['rows'], trace['at']
    path, terminal = accept(trace['tokens'], list(range(-1, rows - 1)),
                            trace['sampled'], trace['room'], trace['eos'])
    assert path == list(range(trace['kept']))
    assert trace['new'] == [trace['tokens'][row] for row in path[1:]] + [terminal]
    state = SimpleNamespace(cur=[0, 1, 0], conv=Window(), ple_tail=Window(),
                            ple_last=(np.asarray(trace['prior_history'], dtype=np.int64),
                                      np.asarray(trace['tokens'], dtype=np.int64)),
                            pos=trace['prior_position'])
    state.set_pos = lambda position: setattr(state, 'pos', position)
    original_cur = state.cur.copy()
    shifts.clear()
    buffers = SimpleNamespace(prefill=False, proj=Matrix('conv'), ple_nrow=Matrix('ple'))
    weights = SimpleNamespace(cfg=SimpleNamespace(conv_dim=1536, ngram_size=3))
    commit(weights, state, buffers, rows, len(path), at=at, states=False)
    assert state.cur == original_cur
    assert state.pos == trace['position']
    assert state.ple_history.tolist() == trace['history']
    assert shifts == [['conv', at, at + rows, len(path)], ['ple', at, at + rows, len(path)]]
    tables = SimpleNamespace(scratch=SimpleNamespace(parity=7), cur=trace['case'] % 2,
                             segs=[(None, at, at + rows)])
    assert keep(tables, [len(path)]) == [list(range(at, at + len(path)))]
    assert tables.scratch.parity == 1 - tables.cur

report = {
    'schema': 'synapse-lie-original-accept-host/1',
    'qualification': 'HOST token/row metadata and original unchanged AST methods only',
    'original_pin': '17c73e189f5e6a5304cda7ea37f086f9c49b4788',
    'tree_cases': len(cases), 'collective_segments': len(traces),
    'collective_cohorts': 20, 'mixed_prompt_cohorts': 2,
    'paths_terminals_new_tokens_history_positions_keep_rows_equal': True,
    'cuda_arithmetic_qualified': False, 'gpu_model_state_qualified': False,
    'main_gpu_sampling_qualified': False, 'performance_qualified': False,
    'original_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (streams, forward, gdn)},
    'binaries_sha256': {str(p.resolve().relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (args.accept_binary, args.collective_binary)},
    'traces': traces,
}
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('x') as output:
    json.dump(report, output, indent=2)
    output.write('\n')
print('Original accept/keep/commit: 1800 trees, 38 segments, 20 cohorts match (HOST metadata only)')
