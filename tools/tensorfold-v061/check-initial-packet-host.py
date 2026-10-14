# SPDX-License-Identifier: MIT
"""Unchanged Engine.sample_draft with explicit completed GPU packet endpoints.

Checks branch/operation/packet/physical token/confidence order only. Does not
calculate model logits, CUDA reductions/top-k, nor qualify SDK or performance.
"""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import numpy as np

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--binary', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
original = root / 'third_party/tensorfold-v061-path/src/tensorfold'
decode = original / 'families/qwen4_exp/cuda/decode.py'
sampling = original / 'engine/exact_sampling.py'
reference = ModuleType('lie_original_initial_sampling')
sys.modules[reference.__name__] = reference
reference.__dict__.update(np=np, math=math, dataclass=dataclass)
future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
nodes = [n for n in ast.parse(sampling.read_text()).body
         if getattr(n, 'name', None) in ['Sampling', '_mix', 'uniform_rows', 'choose_rows']]
exec(compile(ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[])), str(sampling), 'exec'), reference.__dict__)
method = next(n for c in ast.parse(decode.read_text()).body
              if isinstance(c, ast.ClassDef) and c.name == 'Engine'
              for n in c.body if isinstance(n, ast.FunctionDef) and n.name == 'sample_draft')
command = [str(args.binary.resolve()), '--initial-packet-traces']
(args.output / 'native.command.json').write_text(json.dumps(command) + '\n')
result = subprocess.run(command, text=True, capture_output=True)
(args.output / 'native.log').write_text(result.stdout + result.stderr)
(args.output / 'native.exit').write_text(str(result.returncode) + '\n')
assert result.returncode == 0, result.stderr
frames = [json.loads(line) for line in result.stdout.splitlines()]
assert len(frames) == 8
references = []

for frame in frames:
    events = []
    greedy = not frame['present'] or frame['temperature'] <= 0
    packet = np.asarray(frame['packet'], dtype=np.float32)
    width, k = frame['vocabulary'], frame['k']
    mapping = (2 * (width - 1 - np.arange(width, dtype=np.int64)) + 1) if frame['mapped'] else None
    class Tensor:
        def __init__(self, data):
            self.data = np.asarray(data)
        def float(self):
            return Tensor(self.data.astype(np.float32))
        def cpu(self):
            events.append('readback')
            return self
        def numpy(self):
            return self.data
    class Logits:
        shape = (1, width)
        def __getitem__(self, item):
            assert isinstance(item, slice) and item.start is None and item.stop == 1
            return self
        def float(self):
            events.append('f32')
            return self
        def max(self, *, dim, keepdim):
            assert greedy and dim == -1 and keepdim
            events.append('max_index')
            return Tensor([[packet[0]]]), Tensor([[int(packet[2])]])
    def logsumexp(row, *, dim, keepdim):
        assert dim == -1 and keepdim and events[-1:] == ['f32']
        events.append('lse')
        return Tensor([[packet[1 if greedy else k]]])
    def topk(row, count, *, dim, sorted):
        assert not greedy and count == k and dim == -1 and not sorted
        assert events[-2:] == ['f32', 'lse']
        events.append('topk')
        return Tensor(packet[None, :k]), Tensor(packet[None, k + 1:].astype(np.int64))
    def cat(parts, *, dim):
        assert dim == 1
        events.append('cat')
        joined = np.concatenate([p.data for p in parts], axis=1).astype(np.float32)
        assert np.array_equal(joined[0].view(np.uint32), packet.view(np.uint32))
        return Tensor(joined)
    namespace = dict(np=np, MARGIN=8, choose_rows=reference.choose_rows,
                     torch=SimpleNamespace(logsumexp=logsumexp, topk=topk, cat=cat))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[])), str(decode), 'exec'), namespace)
    engine = SimpleNamespace(w=SimpleNamespace(comm=None, draft_ids=None if mapping is None else Tensor(mapping)))
    policy = reference.Sampling(frame['seed'], frame['temperature'], frame['top_k'], frame['top_p'], frame['min_p']) if frame['present'] else None
    token, probability = namespace['sample_draft'](engine, Logits(), frame['position'], policy)
    # Original mapped HOST lookup initialization precedes F32; the map's own
    # readback is a frozen startup boundary, separate from candidate transfer.
    mapped_read = ['readback'] if mapping is not None else []
    expected_events = mapped_read + ['f32', 'lse', 'max_index' if greedy else 'topk', 'cat', 'readback']
    assert events == expected_events, (frame['case'], events, expected_events)
    expected_ops = [1, 9, 10 if greedy else 6, 3 if greedy else 2, 11, 5, 8]
    assert frame['operations'] == expected_ops
    assert token == frame['token']
    assert float(probability).hex() == float(frame['probability']).hex(), (frame['case'], probability, frame['probability'])
    references.append(dict(case=frame['case'], token=token, probability=probability, k=k,
                           events=events, operations=expected_ops))
    (args.output / 'references.json').write_text(json.dumps(references, indent=2) + '\n')
receipt = dict(schema='synapse.lie.original-initial-packet-host.v1',
               source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [decode, sampling]},
               binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(), numpy_version=np.__version__,
               matching_cases=len(references), bit_exact_physical_tokens=True, bit_exact_confidences=True,
               full_vocabulary_cases=[f['case'] for f in frames if f['present'] and f['temperature'] > 0 and f['top_k'] == 0],
               controls=references, scope='Unchanged Engine.sample_draft over explicit completed numerical endpoints',
               original_candidate_order=True, gpu_arithmetic=False, real_model_inference=False,
               initial_draft_chain_integrated=False, performance_evidence=False, whole_algorithm_parity=False)
(args.output / 'report.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
