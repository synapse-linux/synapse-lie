# SPDX-License-Identifier: MIT
"""Real upstream CUDA byte-storage/allocator witness, without model forward."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root', required=True, type=Path)
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.source_root/'third_party/tensorfold-v061-path/src'))
import numpy as np
import torch
from tensorfold.families.qwen4_exp.cuda.state import State
from tensorfold.families.qwen4_exp.cuda.multi import MultiDecoder
from tensorfold.cuda.memory_gate import MemoryGate

if not torch.cuda.is_available() or sys.version_info[:2] != (3, 12):
    raise RuntimeError('Expected frozen Python3.12 CUDA SDK')
output = args.output
output.mkdir(exist_ok=False)
record = dict(scope=__doc__, model_forward=False, synthetic_storage=True,
              algorithmic_parity_accepted=False, performance_accepted=False,
              python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
              allocator_backend=torch.cuda.memory.get_allocator_backend(), cases=[],
              memory_history_signature=str(inspect.signature(torch.cuda.memory._record_memory_history)))


class Recorder:
    def __init__(self):
        self.enabled = False
        self.operations = []
        self.identities = {}
        self.serial = 0

    def allocated(self, tensor):
        self.serial += 1
        token = self.serial
        self.identities[id(tensor)] = token
        size, pointer = tensor.nbytes, tensor.data_ptr()
        if self.enabled:
            self.operations.extend([dict(kind='allocate', token=token, bytes=size, pointer=pointer),
                                    dict(kind='zero', token=token, bytes=size, pointer=pointer)])
        # Integer metadata only; never retain any old tensor/cache/view.
        weakref.finalize(tensor, self.retired, token, size, pointer)
        return tensor

    def retired(self, token, size, pointer):
        if self.enabled:
            self.operations.append(dict(kind='release_host', token=token, bytes=size, pointer=pointer))


recorder = Recorder()
original_zeros, original_like = torch.zeros, torch.zeros_like
original_setitem, original_empty = torch.Tensor.__setitem__, torch.cuda.empty_cache


def zeros(*items, **options):
    return recorder.allocated(original_zeros(*items, **options))


def zeros_like(*items, **options):
    return recorder.allocated(original_like(*items, **options))


def setitem(tensor, key, value):
    if recorder.enabled:
        target = tensor[key]
        recorder.operations.append(dict(kind='copy', token=recorder.identities[id(tensor)],
                                        bytes=target.nbytes, pointer=target.data_ptr(),
                                        source_pointer=value.data_ptr()))
        del target
    return original_setitem(tensor, key, value)


def empty_cache():
    if recorder.enabled:
        recorder.operations.append(dict(kind='empty_cache_begin'))
    result = original_empty()
    if recorder.enabled:
        recorder.operations.append(dict(kind='empty_cache_end'))
    return result


def fields(state):
    for layer, cache in enumerate(state.kc):
        for name, tensor in (('k', cache.k), ('v', cache.v), ('ks', cache.ks), ('vs', cache.vs),
                             ('index', state.ikc[layer]), ('pool', state.pooled[layer])):
            yield layer, name, tensor


def prefix_rows(name, dtype, keep):
    return 0 if dtype == 'bf16' and name in ('ks', 'vs') else ((keep+3)//4 if name == 'pool' else keep)


def seed(state, dtype, keep):
    for layer, name, tensor in fields(state):
        count = prefix_rows(name, dtype, keep)
        if count:
            tensor[:count].view(torch.uint8).fill_(1+layer*6+('k', 'v', 'ks', 'vs', 'index', 'pool').index(name))


def verify(state, dtype, keep):
    result = []
    for layer, name, tensor in fields(state):
        value = tensor.view(torch.uint8).reshape(-1).cpu().numpy()
        rows = prefix_rows(name, dtype, keep)
        prefix = rows*(tensor.nbytes//tensor.shape[0])
        byte = 1+layer*6+('k', 'v', 'ks', 'vs', 'index', 'pool').index(name)
        if np.any(value[:prefix] != byte) or np.any(value[prefix:] != 0):
            raise RuntimeError('Complete CUDA cache bytes differ: '+str((layer, name)))
        result.append(dict(layer=layer, plane=name, bytes=tensor.nbytes,
                           prefix_bytes=prefix, sha256=hashlib.sha256(value).hexdigest(),
                           token=recorder.identities[id(tensor)], pointer=tensor.data_ptr()))
    return result


def allocator_snapshot():
    snapshot = torch.cuda.memory._snapshot()
    traces = [[{k: v for k, v in entry.items() if k != 'frames'} for entry in values]
              for values in snapshot['device_traces']]
    segments = [{k: v for k, v in segment.items() if k not in ('frames', 'blocks')}
                | {'blocks': [{k: v for k, v in block.items() if k != 'frames'}
                              for block in segment['blocks']]}
                for segment in snapshot['segments']]
    return dict(device_traces=traces, segments=segments,
                allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved())


def save():
    (output/'storage.json').write_text(json.dumps(record, indent=2)+'\n')


torch.zeros, torch.zeros_like = zeros, zeros_like
torch.Tensor.__setitem__, torch.cuda.empty_cache = setitem, empty_cache
try:
    cfg = SimpleNamespace(conv_kernel=4, conv_dim=0, nv=1, dv=1, dk=1,
                          index_ratio=4, index_dim=128, kv_heads=2, head_dim=256,
                          streams=1, hidden=1, ple_kernel=1, ngram_size=1, ple_layers=[])
    weights = SimpleNamespace(cfg=cfg, device='cuda', mtp=None,
                              layers=[SimpleNamespace(linear=False, index=4*i+3) for i in range(12)])
    for dtype in ('int8', 'bf16'):
        recorder.enabled = True
        recorder.operations = []
        state = State(weights, 256, 1, dtype, limit=262151)
        recorder.enabled = False
        initial = verify(state, dtype, 0)
        initial_tokens = {v['token'] for v in initial}
        initial_ops = [v for v in recorder.operations if v.get('token') in initial_tokens]
        gate = MemoryGate(32*1024**3, 2*1024**3)
        gate.take(state.cache_bytes())
        multi = object.__new__(MultiDecoder)
        multi.memory_gate = gate
        # Successful admitted growth never invokes this absent-kept branch.
        multi._evict_kept = lambda *items, **options: False
        record['cases'].append(dict(dtype=dtype, initialization=initial,
                                    initialization_operations=initial_ops, phases=[]))
        phases = [('ensure', 257, 251, 8192), ('grow', 8193, 8189, 16384),
                  ('grow', 131079, 16379, 139264), ('grow', 262151, 131071, 262151),
                  ('resize', 8192, 257, 8192), ('resize', 8192, 257, 8192),
                  ('ensure', 8192, 257, 8192)]
        for mode, needed, keep, capacity in phases:
            seed(state, dtype, keep)
            state.pos = keep
            torch.cuda.synchronize()  # Diagnostic input boundary, outside original operation.
            before_bytes, before_version = state.cache_bytes(), state.version
            torch.cuda.memory._record_memory_history(enabled=None)
            torch.cuda.memory._record_memory_history(enabled='all', context=None, stacks='python', max_entries=4096)
            recorder.operations = []
            recorder.enabled = True
            if mode == 'ensure':
                added = state.ensure(needed)
            elif mode == 'grow':
                if not multi._grow(state, needed):
                    raise RuntimeError('Synthetic admitted original growth refused')
                added = state.cache_bytes()-before_bytes
            else:
                added = state.resize(needed)
            recorder.enabled = False
            source_ops = list(recorder.operations)
            submitted = allocator_snapshot()
            if state.capacity != capacity or added != state.cache_bytes()-before_bytes:
                raise RuntimeError('Original cache growth geometry differs')
            expected_version = before_version+(0 if mode == 'ensure' and needed <= capacity and not source_ops else 1)
            if state.version != expected_version:
                raise RuntimeError('Original cache version differs')
            torch.cuda.synchronize()  # No wait added inside original resize/_grow.
            values = verify(state, dtype, keep)
            phase = dict(mode=mode, needed=needed, kept=keep, capacity=capacity,
                         version=state.version, added_accounted_bytes=added,
                         cache_accounted_bytes=state.cache_bytes(), physical_payload_bytes=sum(v['bytes'] for v in values),
                         operations=source_ops, submitted_allocator=submitted, complete_fields=values,
                         source_stream=torch.cuda.current_stream().cuda_stream,
                         diagnostic_wait_inside_source=False)
            record['cases'][-1]['phases'].append(phase)
            save()
            print(json.dumps({k: phase[k] for k in ('mode', 'needed', 'kept', 'capacity', 'version', 'added_accounted_bytes')}), flush=True)
        del multi, state
        torch.cuda.synchronize()
        original_empty()
    record['exit_code'] = 0
finally:
    recorder.enabled = False
    torch.cuda.memory._record_memory_history(enabled=None)
    torch.zeros, torch.zeros_like = original_zeros, original_like
    torch.Tensor.__setitem__, torch.cuda.empty_cache = original_setitem, original_empty
    save()

