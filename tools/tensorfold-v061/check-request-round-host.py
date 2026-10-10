# SPDX-License-Identifier: MIT
"""Unchanged original Stream/round methods over explicit inert GPU endpoints.

Checks request bookkeeping, chosen-prefix capture/commit/advance/draft/take
order and actual sampled-token draft operands. No neural arithmetic, xgrammar
provider, prompt join, original clock rounding, GPU or performance acceptance.
"""
import argparse
import ast
import dataclasses
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
import typing

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--collective', type=Path, required=True)
parser.add_argument('--stream', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
original = root / 'third_party/tensorfold-v061-path/src/tensorfold'
streams_source = original / 'cuda/streams.py'
multi_source = original / 'families/qwen4_exp/cuda/multi.py'
clock = types.SimpleNamespace(now=0.0)
namespace = types.ModuleType('lie_original_request_stream')
sys.modules[namespace.__name__] = namespace
namespace.__dict__.update(dataclass=dataclasses.dataclass, field=dataclasses.field,
                         Any=typing.Any, Callable=typing.Callable, Sequence=typing.Sequence,
                         time=types.SimpleNamespace(perf_counter=lambda: clock.now))
tree = ast.parse(streams_source.read_text())
nodes = [n for n in tree.body if getattr(n, 'name', None) in ['Stream', 'accept']]
future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
exec(compile(ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[])), str(streams_source), 'exec'), namespace.__dict__)
Stream, accept = namespace.Stream, namespace.accept

def native(binary, option, name):
    command = [str(binary.resolve()), option]
    (args.output / (name + '.command.json')).write_text(json.dumps(command) + '\n')
    result = subprocess.run(command, text=True, capture_output=True)
    (args.output / (name + '.log')).write_text(result.stdout + result.stderr)
    (args.output / (name + '.exit')).write_text(str(result.returncode) + '\n')
    assert result.returncode == 0, (command, result.stderr)
    return [json.loads(line) for line in result.stdout.splitlines()]

stream_frames = native(args.stream, '--traces', 'stream')
references = []
record_at = 0

def stream_check(s, case, stage, emitted):
    global record_at
    actual = stream_frames[record_at]
    expected = {'case': case, 'stage': stage, 'out': list(s.out), 'context': list(s.context),
                'committed': list(s.committed), 'owed': len(s.owed), 'done': int(s.done),
                'error': int(s.error is not None), 'emitted': list(emitted)}
    expected.update({key: s.stats()[key] for key in ['rounds', 'min_rows', 'drafted', 'accepted']})
    references.append(expected)
    (args.output / 'references.json').write_text(json.dumps(references, indent=2) + '\n')
    assert all(actual[key] == value for key, value in expected.items()), (actual, expected)
    record_at += 1

for case in range(8):
    emitted = []
    stop = types.SimpleNamespace(value=False)
    def send(new):
        emitted.extend(new)
        return stop.value
    s = Stream([10, 11, 12], 1 if case == 0 else 4 if case == 1 else 8,
               draft=case != 4, stop_eos=case != 5, emit=send)
    s.started, s.context = 100e-9, list(s.prompt)
    clock.now = 200e-9
    s.take([21], [24] if s.stop_eos else [])
    stream_check(s, case, 0, emitted)
    if case == 0:
        continue
    s.counted(3)
    s.committed.extend([21])
    s.drafts = [22, 23]
    if case == 2:
        stop.value = True
    if case == 3:
        s.error, s.done = RuntimeError('Synthetic grammar failure'), True
    else:
        clock.now = 600e-9
        s.take([22, 23, 24], [24] if s.stop_eos else [])
    stream_check(s, case, 1, emitted)
    if case in [6, 7]:
        replay = s.continued()
        replay.started, replay.context = 1000e-9, list(replay.prompt)
        emitted.clear()
        stop.value = False
        clock.now = 1100e-9
        replay.take([21], [24])
        replay.counted(4)
        clock.now = 1600e-9
        replay.take([22, 99 if case == 7 else 23, 24, 25], [24])
        stream_check(replay, case, 2, emitted)
assert record_at == len(stream_frames)

class GrammarError(Exception):
    pass

class Logits:
    def __init__(self, rows):
        self.rows = rows
    def __getitem__(self, item):
        assert isinstance(item, slice)
        return Logits((item.stop or self.rows) - (item.start or 0))

round_frames = native(args.collective, '--request-traces', 'collective')
round_references = []
for frame in round_frames:
    case, width = frame['case'], frame['vocabulary']
    trace, inputs, captures = [], [], []
    all_streams = []
    eos = [width - 1] if case == 3 else []
    for i in range(2):
        s = Stream([10, 11, 12] if i == 0 else [20, 21], 9 if i == 0 else 5,
                   draft=case != 4, stop_eos=i == 0, sid=1-i)
        s.st = types.SimpleNamespace(pos=len(s.prompt))
        s.context, s.out, s.started = list(s.prompt) + [width - 1], [width - 1], 10e-9
        s.drafts = [] if case == 4 else [width - 1] * (2 if i == 0 else 1)
        s.emit_count = 1
        def send(new, stream=s, index=i):
            stream.emit_count += 1
            trace.append(300 + stream.sid)
            return case == 2 and index == 0
        s.emit = send
        class Constraint:
            def __init__(self, stream, index):
                self.stream, self.index = stream, index
            def window(self, tokens, parents):
                return types.SimpleNamespace(tokens=tokens, parents=parents)
            def mask(self, logits, window):
                return logits
            def advance(self, new):
                trace.append(200 + self.stream.sid)
                if case == 1 and self.index == 0:
                    raise GrammarError('Synthetic grammar failure')
        s.constraint = Constraint(s, i)
        s.probabilities = s
        all_streams.append(s)
    class Tables:
        def __init__(self, w, scratch, segments, held):
            self.segments = segments
    def stage(w, buffers, windows):
        segments, at = [], 0
        for state, tokens in windows:
            segments.append((state, at, at + len(tokens)))
            at += len(tokens)
        return segments
    def compute(w, segments, buffers):
        return Logits(segments[-1][2])
    def sample_streams(logits, starts, positions, samplings):
        return [[width - 1] * (b - a) for a, b in zip(starts, starts[1:])]
    def capture(logits, chosen, positions, owner, rows):
        trace.append(100 + owner.sid)
        captures.append({'slot': owner.sid, 'tokens': list(chosen), 'positions': list(positions)})
        if case == 5 and owner is all_streams[0]:
            raise RuntimeError('Synthetic capture failure')
    def commit(w, state, buffers, rows, kept, at, states):
        assert states is False
        state.pos += kept
    def draft_all(streams, new):
        for stream, at, keep in streams:
            # This endpoint checks round's operands/order; draft's internal
            # chain algorithm is independently checked against original AST.
            assert stream.out == [width-1]
            inputs.append({'slot': stream.sid, 'tokens': list(keep)})
    owner = types.SimpleNamespace(_make_room=lambda: [], streams={s.sid: s for s in all_streams},
        filling=[], held={}, buf=types.SimpleNamespace(), gdn=object(), w=object(),
        _ends=lambda s: eos if s.stop_eos else (), _draft_all=draft_all, _timed=lambda *x: None)
    ns = {'torch': types.SimpleNamespace(no_grad=lambda: lambda fn: fn), 'time': namespace.time,
          'GrammarError': GrammarError, 'stage': stage, 'compute': compute, 'sample_streams': sample_streams,
          'accept': accept, 'capture': capture, 'commit': commit,
          'gdn_multi': types.SimpleNamespace(Tables=Tables, keep=lambda tables, counts: [list(range(a, a+n)) for (_, a, _), n in zip(tables.segments, counts)]),
          'attn_multi': types.SimpleNamespace(Step=lambda *x, **kw: object())}
    cls = next(n for n in ast.parse(multi_source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'MultiDecoder')
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'round')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])), str(multi_source), 'exec'), ns)
    clock.now = 500e-9
    try:
        ns['round'](owner)
        assert case != 5
    except RuntimeError:
        assert case == 5
    expected_streams = []
    for stream in all_streams:
        expected_streams.append({'slot': stream.sid, 'window': [width-1] * (1 + len(stream.drafts)),
            'out': list(stream.out), 'committed': list(stream.committed), 'position': stream.st.pos,
            'done': int(stream.done), 'error': int(stream.error is not None), 'rounds': stream.rounds,
            'drafted': stream.drafted, 'accepted': stream.accepted, 'min_rows': stream.min_rows,
            'emits': stream.emit_count})
    expected = {'case': case, 'trace': trace, 'draft_inputs': inputs, 'streams': expected_streams}
    round_references.append(dict(expected, captures=captures))
    (args.output / 'round-references.json').write_text(json.dumps(round_references, indent=2) + '\n')
    assert frame['trace'] == trace, (case, frame['trace'], trace)
    assert frame['draft_inputs'] == inputs, (case, frame['draft_inputs'], inputs)
    assert frame['streams'] == expected_streams, (case, frame['streams'], expected_streams)

report = {'schema': 'synapse.lie.original-request-round-host.v1',
          'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [streams_source, multi_source]},
          'native_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.stream, args.collective]},
          'stream_cases': 8, 'stream_snapshots': len(stream_frames), 'round_cases': len(round_frames),
          'host_only': True, 'synthetic_readbacks': True, 'gpu_math_tested': False,
          'real_model_inference': False, 'whole_algorithm_parity': False, 'performance_evidence': False,
          'scope': 'Unchanged Stream and MultiDecoder.round AST; actual sampled-token draft absorption and capture/commit/advance/draft/take order. Numerical/grammar providers, prompt joins, draft internal draws and original rounded clock presentation remain separate.'}
(args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
