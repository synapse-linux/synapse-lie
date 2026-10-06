# SPDX-License-Identifier: MIT
"""Observe unchanged original auxiliary byte storage, round admission and actual model launches."""
import argparse
import ctypes as c
import importlib.util
import json
from pathlib import Path
import runpy
import sys

p = argparse.ArgumentParser(description=__doc__)
for key in ('adapter-root', 'source-root', 'model', 'output', 'trace-library'):
    p.add_argument('--'+key, type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.source_root/'third_party/tensorfold-v061-path/src'))
import torch
from tensorfold.families.qwen4_exp.cuda import attn_multi, multi, forward

spec = importlib.util.spec_from_file_location('model_trace_abi', Path(__file__).with_name('attn-multi-ctypes.py'))
abi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(abi)
lib = c.CDLL(str(a.trace_library))
lib.lie_test_qwen_multi_trace_size.restype = c.c_uint64
assert lib.lie_test_qwen_multi_trace_size() == c.sizeof(abi.Trace)
lib.lie_test_qwen_multi_trace_begin.argtypes = [c.c_void_p]
lib.lie_test_qwen_multi_trace_begin.restype = c.c_int
lib.lie_test_qwen_multi_trace_end.argtypes = [c.c_void_p, c.POINTER(abi.Trace), c.c_void_p]
lib.lie_test_qwen_multi_trace_end.restype = c.c_int
original_layer = attn_multi.layer
plain_select = attn_multi.attn_mod._launch_select
calls = 0
traces = []
DEST = a.output/'original-activations'

original_grow = multi.MultiDecoder._grow
growth = []
auxiliary_state = None
auxiliary_captures = []
def observed_grow(owner, state, needed, **kwargs):
    global auxiliary_state
    selected = needed >= 131080
    before = state.capacity
    position = state.pos
    before_version = state.version
    result = original_grow(owner, state, needed, **kwargs)
    if selected:
        assert result and state.capacity == 139264 and state.limit == 262151
        assert state.pos == position
        if auxiliary_state is None:
            assert position == 0 and before == 256
            auxiliary_state = state
            capture_auxiliary(state, 'initial')
        else:
            assert state is auxiliary_state
        growth.append(dict(needed=needed, position=position, before_capacity=before,
            capacity=state.capacity, before_version=before_version, version=state.version, accounted_bytes=state.cache_bytes()))
    return result
multi.MultiDecoder._grow = observed_grow



def snapshot(name, tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    with (DEST/(name+'.bin')).open('xb') as handle:
        handle.write(raw)


def capture_auxiliary(state, kind):
    assert state.capacity == 139264 and state.limit == 262151 and state.version >= 1
    assert state.mtp_len == state.mtp_drafted == 0 and state.layers == 13
    assert state.pos == (0 if kind == 'initial' else 131327)
    names = ('k', 'v', 'ks', 'vs', 'ikc', 'pooled')
    planes = (state.mtp_kc.k, state.mtp_kc.v, state.mtp_kc.ks, state.mtp_kc.vs,
              state.mtp_ikc, state.mtp_pooled)
    sizes = (71303168, 71303168, 4456448, 4456448, 35651584, 8912896)
    bases = [(t.data_ptr(), t.numel()*t.element_size())
             for i, cache in enumerate(state.kc)
             for t in (cache.k, cache.v, cache.ks, cache.vs, state.ikc[i], state.pooled[i])]
    observed = []
    for name, tensor, size in zip(names, planes, sizes):
        assert tensor.numel()*tensor.element_size() == size
        address = tensor.data_ptr()
        assert all(address+size <= start or start+length <= address for start, length in bases)
        bases.append((address, size))
        raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
        assert not raw.any(), (kind, name, 'Nonzero inactive auxiliary storage')
        with (DEST/f'auxiliary-{kind}-{name}.bin').open('xb') as handle:
            assert handle.write(raw.tobytes()) == size
        observed.append(dict(name=name, bytes=size, zero=True))
        del raw
    auxiliary_captures.append(dict(phase=kind, position=state.pos, capacity=state.capacity,
        version=state.version, accepted_frontier=state.mtp_len, fields=observed))


original_commit = forward.commit
def observed_commit(w, state, buffers, rows, keep, at=0, states=True):
    result = original_commit(w, state, buffers, rows, keep, at=at, states=states)
    if state is auxiliary_state and state.pos == 131327:
        assert not buffers.prefill and not states and len(auxiliary_captures) == 1
        capture_auxiliary(state, 'final')
    return result
forward.commit = observed_commit


def layer(model_layer, w, b, step, mtp, scale):
    global calls
    # Preserve original warmup and physical bank labels. This diagnostic
    # activates only for the actual physical 128K request's base decode rows.
    if mtp or step.segs[0][0].pos < 131072:
        return original_layer(model_layer, w, b, step, mtp, scale)
    ordinal = calls
    round, ai = divmod(ordinal, 12)
    assert ordinal < 3060 and model_layer.index == 3+4*ai
    assert step.n == step.rows == step.most == 1 and step.index[model_layer.index] == ai and not step.vision
    assert list(step.index) == list(range(3, 48, 4))
    state, first, end = step.segs[0]
    assert (first, end, state.pos) == (0, 1, 131072+round)
    ints = step.posr.as_strided((4,), (1,))
    assert ints.cpu().tolist() == [state.pos, 0, state.pos, 1]
    ptrs = step.ptrs.cpu().tolist()
    for index, model_index in enumerate(range(3, 48, 4)):
        cache_index = state.att_index[model_index]
        cache = state.kc[cache_index]
        expected = [cache.k, cache.v, cache.ks, cache.vs, state.ikc[cache_index], state.pooled[cache_index]]
        assert ptrs[index] == [tensor.data_ptr() for tensor in expected]
    selected = round in (0, 254)
    if selected and not ai:
        snapshot(f'multi-{round:03d}-row-tables', ints)
    if selected:
        hook = attn_multi.attn_mod._launch_select
        counts = hook.__globals__['qsa_counts']
        assert counts['decode'] == ordinal
        attn_multi.attn_mod._launch_select = plain_select
        stream = torch.cuda.current_stream().cuda_stream
        trace = abi.Trace()
        error = c.create_string_buffer(256)
        code = lib.lie_test_qwen_multi_trace_begin(stream)
        if code:
            attn_multi.attn_mod._launch_select = hook
            raise RuntimeError(f'CUPTI trace begin failed: {code}')
        try:
            result = original_layer(model_layer, w, b, step, mtp, scale)
        finally:
            code = lib.lie_test_qwen_multi_trace_end(stream, c.byref(trace), error)
            attn_multi.attn_mod._launch_select = hook
        assert code == 0, (code, error.value.decode())
        counts['decode'] += 1
        nodes = [dict(kind=int(node.kind), name=bytes(node.name).decode(),
                      grid=[node.grid_x, node.grid_y, node.grid_z],
                      block=[node.block_x, node.block_y, node.block_z],
                      dynamic_shared_bytes=node.dynamic_shared_bytes)
                 for node in list(trace.nodes)[:trace.count]]
        traces.append(dict(round=round, layer=model_layer.index, nodes=nodes))
    else:
        result = original_layer(model_layer, w, b, step, mtp, scale)
    if selected:
        sc = b.attn
        base_engine = hook.__globals__['engine'].engine
        assert base_engine.context_window == 262144 and base_engine.depth == 6
        assert base_engine.capacity_plan['requested_context'] == base_engine.capacity_plan['context_window'] == 262144
        assert base_engine.max_len == base_engine.capacity_plan['cache_slots'] == 262151
        assert sc.nch == 5 and sc.nb == 65538 and sc.budget == 2048 and sc.ratio == 4
        if not ordinal:
            # Preserve the original seven reserved physical slots. At live row0
            # NB padding changes no score address; never claim memory/stride
            # parity or alter the original allocation to make it match native.
            (DEST/'multi-layout.json').write_text(json.dumps(dict(requested_context=262144,
                physical_cache_slots=262151,score_stride=65538,chunk_capacity=5,
                budget=2048,ratio=4,live_rows=1,buffer_rows=b.rows,
                original_allocation_preserved=True,memory_parity_accepted=False),indent=2)+'\n')
        fields = dict(q=b.q[:1], iq=b.iq[:1], out=b.attn_o[:1],
                      po=sc.po[:1], pm=sc.pm[:1], pl=sc.pl[:1])
        for field, tensor in fields.items():
            snapshot(f'multi-{round:03d}-layer-{model_layer.index:02d}-{field}', tensor)
        complete = (state.pos+1)//4
        count = 2048+(state.pos+1)%4
        for field, tensor in dict(scores=sc.scores[0, :complete], ids=sc.ids[0, :count],
                                  count=sc.nk[:1], sparse=sc.sparse[:1]).items():
            snapshot(f'qsa-{round:03d}-layer-{model_layer.index:02d}-{field}', tensor)
    calls += 1
    return result


attn_multi.layer = layer
base = Path(__file__).with_name('capture-original-qsa-pool-model.py')
sys.argv = [str(base)]
for key in ('adapter-root', 'source-root', 'model', 'output'):
    sys.argv += ['--'+key, str(getattr(a, key.replace('-', '_')))]
try:
    runpy.run_path(str(base), run_name='__main__')
    assert calls == 3060 and len(traces) == 24
    assert auxiliary_state is not None and len(auxiliary_captures) == 2
    # This actual post-request observation is separate from the final committed
    # byte frontier: finish() may reset/shrink the original reusable slot.
    (DEST/'post-request-slot.json').write_text(json.dumps(dict(
        position=auxiliary_state.pos, capacity=auxiliary_state.capacity,
        limit=auxiliary_state.limit, version=auxiliary_state.version,
        head_frontier=auxiliary_state.mtp_len, accounted_bytes=auxiliary_state.cache_bytes(),
        captured_after_original_finish=True, native_lifecycle_parity_accepted=False),indent=2)+'\n')
    (DEST/'auxiliary-cache.json').write_text(json.dumps(auxiliary_captures,indent=2)+'\n')
    assert len(growth)==255 and growth[0]['position']==0 and growth[0]['needed']==131080 and growth[0]['before_capacity']==256
    (DEST/'cache-admission.json').write_text(json.dumps(growth,indent=2)+'\n')

    import os
    memory_snapshot = torch.cuda.memory._snapshot()
    allocator = dict(backend=torch.cuda.memory.get_allocator_backend(),
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        snapshot_keys=sorted(memory_snapshot),
        allocator_settings=memory_snapshot.get('allocator_settings'),
        environment={k:os.environ.get(k) for k in ('PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF')},
        scope='Read-only installed allocator configuration after the unchanged original request; no setting mutation')
    (DEST/'allocator-settings.json').write_text(json.dumps(allocator,indent=2,allow_nan=False)+'\n')

    (DEST/'multi-dispatch.json').write_text(json.dumps(traces, separators=(',', ':'))+'\n')
    (DEST/'multi-coverage.json').write_text(json.dumps(dict(decode_calls=3060,
        sealed_device_tables_checked=3060, captured_rounds=[0, 254], captured_layers=12,
        numerical_fields=144, row_table_fields=2, actual_launch_traces=24,
        executions_per_trace=1, cuda_graph_replay=False, stream_reassigned=False, timings_usable=False), indent=2)+'\n')
finally:
    forward.commit = original_commit
    attn_multi.layer = original_layer
    multi.MultiDecoder._grow = original_grow
