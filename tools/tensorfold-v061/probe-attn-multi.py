# SPDX-License-Identifier: MIT
"""Equal-input unchanged-original multi attention witness; synthetic GPU operators, no model/timing claim."""
import argparse
import ctypes as c
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

p = argparse.ArgumentParser(description=__doc__)
for name in ('source', 'library', 'output'):
    p.add_argument('--'+name, required=True, type=Path)
p.add_argument('--matrix', choices=('ordinary', 'fault', 'compiler'), default='ordinary')
a = p.parse_args()
a.output.mkdir(exist_ok=False)
original_root = (a.source/'third_party/tensorfold-v061-path/src').resolve()
sys.path.insert(0, str(original_root))
import torch
import tensorfold
from tensorfold.families.qwen4_exp.cuda import attn_multi, attention
if not Path(tensorfold.__file__).resolve().is_relative_to(original_root):
    raise RuntimeError('Original module came from an unexpected source')
original_file = Path(attn_multi.__file__)
original_sha = hashlib.sha256(original_file.read_bytes()).hexdigest()
if original_sha != 'c075cf5e9c3dbf80a7ae2eaf3a6af4105d4efb23d78dc58721bb73636406cac7':
    raise RuntimeError('Original multi source differs')
spec = importlib.util.spec_from_file_location('multi_diagnostic_abi', Path(__file__).with_name('attn-multi-ctypes.py'))
abi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(abi)
lib = abi.bind(a.library)
stream = torch.cuda.Stream()
controls = []
report = dict(scope=__doc__, exit_code=125, controls=controls, original_file=str(original_file),
              original_sha256=original_sha, matrix=a.matrix, errors=[],
              whole_algorithm_qualified=False, whole_model_qualified=False, timings_usable=False,
              abi_sizes_and_all_offsets_verified=True, numerical_recompilation=False)


def save():
    (a.output/'controls.json').write_text(json.dumps(report, indent=2)+'\n')


def span(t):
    return abi.Span(t.data_ptr(), t.numel()*t.element_size())


def host(t):
    return abi.Span(c.addressof(t), c.sizeof(t))


def raw(t):
    return t.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def sha(t):
    return hashlib.sha256(raw(t)).hexdigest()


def call(name, *args):
    error = c.create_string_buffer(256)
    code = getattr(lib, name)(*args, error)
    if code:
        raise RuntimeError(name+' returned '+str(code)+': '+error.value.decode(errors='replace'))


def clone_state(st):
    kc = st.kc[0]
    return NS(pos=st.pos, pos_dev=st.pos_dev.clone(), image_positions=None, att_index={3: 0},
              kc=[NS(quantized=kc.quantized, bits=kc.bits, **{k: getattr(kc, k).clone() for k in ('k', 'v', 'ks', 'vs')})],
              ikc=[st.ikc[0].clone()], pooled=[st.pooled[0].clone()])


def cache_fields(st):
    kc = st.kc[0]
    return [kc.k, kc.v, kc.ks, kc.vs, st.ikc[0], st.pooled[0]]


def init_buffers(rows, capacity, projected):
    sc = attention.AttnScratch(rows, 24, 256, capacity, torch.device('cuda'), budget=2048, ratio=4)
    sc.ids.fill_(-19)
    sc.nk.fill_(-23)
    sc.sparse.fill_(17)
    if sc.scores is not None:
        sc.scores.fill_(float('nan'))
    sc.po.fill_(-3.25)
    sc.pm.fill_(-4.5)
    sc.pl.fill_(-5.75)
    return NS(pa=projected, attn=sc,
              q=torch.full((rows, 24, 256), -2.25, dtype=torch.bfloat16, device='cuda'),
              iq=torch.full((rows, 4, 128), -1.75, dtype=torch.bfloat16, device='cuda'),
              attn_o=torch.full((rows, 24, 256), -6.5, dtype=torch.bfloat16, device='cuda'))


def description(w, states, segments, buffers, capacity, bits):
    n, rows = len(states), buffers.q.shape[0]
    loans = [(abi.Loan*6)(*[abi.Loan(t.data_ptr(), t.numel()*t.element_size()) for t in cache_fields(st)]) for st in states]
    seg = (abi.Segment*n)(*[abi.Segment(st.pos, count, host(loan), abi.Span())
                           for st, count, loan in zip(states, segments, loans)])
    pos = (abi.Span*n)(*[span(st.pos_dev) for st in states])
    tables = abi.Tables(1, c.sizeof(abi.Tables), n, 1, 6, 0, 16, host(seg))
    info = abi.Info()
    call('lie_row_tables_layout', c.byref(tables), c.byref(info))
    ints = (c.c_int32*(info.i32_bytes//4))()
    ptrs = (c.c_int64*(info.i64_bytes//8))()
    call('lie_row_tables_pack', c.byref(tables), host(ints), host(ptrs), abi.Span(), c.byref(info))
    di = torch.tensor(list(ints), device='cuda', dtype=torch.int32)
    dp = torch.tensor(list(ptrs), device='cuda', dtype=torch.int64)
    # Oracle metadata uses the same native cache addresses, without replacing C packing.
    offsets = []
    at = 0
    for st, count in zip(states, segments):
        offsets.append((st, at, at+count))
        at += count
    step = attn_multi.Step(w, offsets, False)
    oracle_ints = torch.cat((step.posr, step.sid, step.first, step.counts))
    if not torch.equal(di, oracle_ints) or not torch.equal(dp, step.ptrs.ravel()):
        raise RuntimeError('C row/pointer packing differs from unchanged Step')
    sc = buffers.attn
    # Retain the preceding conservative five-chunk reservation; compare its
    # complete original-stride used prefix and preserve its unused suffix.
    po = torch.full((rows*5*24*256,), -3.25, dtype=torch.float32, device='cuda')
    pm = torch.full((rows*5*24,), -4.5, dtype=torch.float32, device='cuda')
    pl = torch.full((rows*5*24,), -5.75, dtype=torch.float32, device='cuda')
    score = sc.scores if sc.scores is not None else torch.full((rows, (capacity+3)//4), float('nan'), device='cuda')
    status = {k: torch.full((size,), 0x45454545, dtype=torch.int32, device='cuda') for k, size in (
        ('prep', 1), ('pool', n), ('row', rows), ('selection', rows), ('plan', rows), ('chunk', rows), ('attention', 1))}
    values = cache_fields(states[0])
    layer = w.layers[0]
    prep = abi.Prep(abi_version=1, struct_bytes=c.sizeof(abi.Prep), rows=rows, capacity=capacity, context=capacity,
        bits=bits, epsilon=w.cfg.eps, stream=stream.cuda_stream, section_h=11, section_w=10,
        position=span(states[0].pos_dev), projected=span(buffers.pa), q_scale=span(layer.attn.q_scale),
        k_scale=span(layer.attn.k_scale), i_scale=span(layer.attn.iq_scale), inv_freq=span(w.inv_freq),
        q=span(buffers.q), k=span(values[0]), v=span(values[1]), k_scales=span(values[2]), v_scales=span(values[3]),
        iq=span(buffers.iq), index_keys=span(values[4]), status=span(status['prep']))
    index = abi.Score(abi_version=1, struct_bytes=c.sizeof(abi.Score), rows=rows, capacity=capacity, context=capacity,
        budget=2048, epsilon=w.cfg.eps, stream=stream.cuda_stream, section_h=11, section_w=10,
        position=prep.position, keys=prep.index_keys, pooled=span(values[5]), queries=prep.iq,
        scale=span(layer.attn.ik_scale), inv_freq=prep.inv_freq, scores=span(score),
        pool_status=span(status['pool']), row_status=span(status['row']))
    selection = abi.Select(abi_version=1, struct_bytes=c.sizeof(abi.Select), rows=rows, capacity=capacity,
        context=capacity, budget=2048, ratio=4, stream=stream.cuda_stream, position=prep.position,
        scores=index.scores, ids=span(sc.ids), counts=span(sc.nk), sparse=span(sc.sparse), status=span(status['selection']))
    attn = abi.Attention(abi_version=1, struct_bytes=c.sizeof(abi.Attention), rows=rows, capacity=capacity,
        context=capacity, bits=bits, stream=stream.cuda_stream, position=prep.position, q=prep.q,
        k=prep.k, v=prep.v, k_scales=prep.k_scales, v_scales=prep.v_scales, ids=selection.ids,
        counts=selection.counts, sparse=selection.sparse, prep_status=prep.status, selection_status=selection.status,
        partial_o=span(po), partial_m=span(pm), partial_l=span(pl), out=span(buffers.attn_o),
        plan_status=span(status['plan']), chunk_status=span(status['chunk']), status=span(status['attention']))
    args = abi.Multi(1, c.sizeof(abi.Multi), 0, tables, span(di), span(dp), host(pos), prep, index, selection, attn)
    call('lie_cuda_attn_multi_validate', c.byref(args))
    return NS(args=args, keep=(loans, seg, pos, tables, info, ints, ptrs, di, dp, step, oracle_ints),
              po=po, pm=pm, pl=pl, score=score, status=status,
              table_bytes=info.i32_bytes+info.i64_bytes, ints_sha256=sha(di), pointer_sha256=sha(dp))


def fields(b, states, native=None):
    result = {k: getattr(b, k) for k in ('q', 'iq', 'attn_o')}
    for name in ('ids', 'nk', 'sparse'):
        result[name] = getattr(b.attn, name)
    if b.attn.scores is not None:
        result['scores'] = b.attn.scores
    for name in ('po', 'pm', 'pl'):
        original = getattr(b.attn, name)
        result[name] = original if native is None else getattr(native, name)[:original.numel()].view(original.shape)
    for i, st in enumerate(states):
        for name, tensor in zip(('k', 'v', 'ks', 'vs', 'index_keys', 'pooled'), cache_fields(st)):
            result[str(i)+'.'+name] = tensor
    return result


def compare(case, phase, original, native):
    records = []
    mismatches = []
    for name in original:
        ob, nb = raw(original[name]), raw(native[name])
        same = ob == nb
        item = dict(name=name, bytes=len(ob), shape=list(original[name].shape), dtype=str(original[name].dtype),
                    original_sha256=hashlib.sha256(ob).hexdigest(), native_sha256=hashlib.sha256(nb).hexdigest(), exact=same)
        records.append(item)
        if not same:
            prefix = a.output/(case+'-'+phase+'-'+name.replace('.', '-'))
            prefix.with_suffix('.original.bin').write_bytes(ob)
            prefix.with_suffix('.native.bin').write_bytes(nb)
            import numpy as np
            width = original[name].element_size()
            x, y = np.frombuffer(ob, dtype='uint'+str(width*8)), np.frombuffer(nb, dtype='uint'+str(width*8))
            indexes = np.flatnonzero(x != y)
            item['different_elements'] = len(indexes)
            item['first_differences'] = [dict(index=int(i), original_bits=int(x[i]), native_bits=int(y[i])) for i in indexes[:16]]
            mismatches.append(name)
    (a.output/(case+'-'+phase+'-fields.json')).write_text(json.dumps(dict(case=case, phase=phase, fields=records), indent=2)+'\n')
    if mismatches:
        raise RuntimeError('Exact field mismatches: '+case+'/'+phase+'/'+','.join(mismatches))
    return records


def traced(run):
    code = lib.lie_test_multi_capture_begin(stream.cuda_stream)
    if code:
        raise RuntimeError('Capture begin returned '+str(code))
    # An enqueue exception still drains/destroys the exclusively owned capture.
    trace = abi.Trace()
    try:
        run()
    finally:
        call('lie_test_multi_capture_end', stream.cuda_stream, c.byref(trace))
    return [dict(kind=int(n.kind), name=bytes(n.name).decode(), grid=[n.grid_x, n.grid_y, n.grid_z],
                 block=[n.block_x, n.block_y, n.block_z], dynamic_shared_bytes=n.dynamic_shared_bytes)
            for n in list(trace.nodes)[:trace.count]]


def numerical_trace(nodes, native):
    result = []
    for node in nodes:
        if node['kind'] != 0:
            continue  # All non-kernel nodes remain explicitly in the retained full trace.
        name = node['name']
        if native and 'plan_multi' in name:
            continue  # Explicit LIE fault/selection bookkeeping, separately retained.
        kinds = [k for k in ('prep_multi', 'pool_multi', 'scores', 'select', 'chunks_multi', 'merge_multi') if k in name]
        if len(kinds) != 1:
            raise RuntimeError('Unclassified actual GPU kernel: '+name)
        result.append(dict(stage=kinds[0], grid=node['grid'], block=node['block']))
    return result


def run_case(number, capacity, segments, bits):
    case = 'case'+str(number)+'-kv'+str(bits)
    torch.manual_seed(7119+number)
    rows = sum(count for _, count in segments)
    cfg = NS(heads=24, kv_heads=2, head_dim=256, index_heads=4, index_dim=128,
             eps=1e-6, mrope_section=(11, 11, 10))
    scales = {k: .75+torch.rand((size,), device='cuda')*.5 for k, size in (
        ('q_scale', 256), ('k_scale', 256), ('iq_scale', 128), ('ik_scale', 128))}
    layer = NS(index=3, linear=False, attn=NS(**scales))
    inv = torch.exp(-torch.arange(32, device='cuda', dtype=torch.float32)*.1)
    w = NS(cfg=cfg, layers=[layer], device=torch.device('cuda'), inv_freq=inv)
    projected = torch.randn((rows, 13952), dtype=torch.bfloat16, device='cuda')*.25
    originals = []
    for first, count in segments:
        if bits:
            k = torch.randint(-95, 96, (capacity, 2, 256), dtype=torch.int8, device='cuda')
            v = torch.randint(-95, 96, k.shape, dtype=torch.int8, device='cuda')
            ks = (.004+torch.rand((capacity, 2, 8), device='cuda')*.004).half()
            vs = (.004+torch.rand(ks.shape, device='cuda')*.004).half()
        else:
            k = torch.randn((capacity, 2, 256), dtype=torch.bfloat16, device='cuda')*.25
            v = torch.randn(k.shape, dtype=torch.bfloat16, device='cuda')*.25
            ks = torch.empty((0,), dtype=torch.float16, device='cuda')
            vs = torch.empty_like(ks)
        originals.append(NS(pos=first, pos_dev=torch.tensor([first], dtype=torch.int32, device='cuda'), image_positions=None,
            att_index={3: 0}, kc=[NS(quantized=bool(bits), bits=bits, k=k, v=v, ks=ks, vs=vs)],
            ikc=[torch.randn((capacity, 128), dtype=torch.bfloat16, device='cuda')*.25],
            pooled=[torch.randn(((capacity+3)//4, 128), dtype=torch.bfloat16, device='cuda')*.25]))
    natives = [clone_state(st) for st in originals]
    ob, nb = init_buffers(rows, capacity, projected), init_buffers(rows, capacity, projected)
    at = 0
    osegs = []
    for st, (_, count) in zip(originals, segments):
        osegs.append((st, at, at+count))
        at += count
    step = attn_multi.Step(w, osegs, False)
    native = description(w, natives, [n for _, n in segments], nb, capacity, bits)
    immutable = dict(projected=projected, inv_freq=inv, **scales,
        **{'original-position'+str(i): st.pos_dev for i, st in enumerate(originals)},
        **{'native-position'+str(i): st.pos_dev for i, st in enumerate(natives)},
        device_ints=native.keep[7], device_pointers=native.keep[8])
    before = {name: sha(t) for name, t in immutable.items()}
    original_run = lambda: attn_multi.layer(layer, w, ob, step, False, 1/16)
    native_run = lambda: call('lie_cuda_attn_multi_enqueue', c.byref(native.args))
    original_run()
    if a.matrix == 'compiler':
        stream.synchronize()
        compiler = {}
        cache = Path(os.environ['TRITON_CACHE_DIR'])
        for path in cache.rglob('*'):
            if path.is_file() and '_chunks_multi.' in path.name and path.suffix in ('.ptx', '.ttgir', '.json'):
                data = path.read_bytes()
                if len(data) > 1024*1024:
                    raise RuntimeError('Compiler witness exceeds bound')
                compiler[str(path.relative_to(cache))] = dict(sha256=hashlib.sha256(data).hexdigest(), text=data.decode())
        (a.output/(case+'-compiler.json')).write_text(json.dumps(compiler, indent=2)+'\n')
        controls.append(dict(case=case, bits=bits, original_only=True, native_operator_executed=False,
                             compiler_files=len(compiler), numerical_equality_qualified=False))
        save()
        print(json.dumps(controls[-1]), flush=True)
        return
    native_run()
    stream.synchronize()
    of, nf = fields(ob, originals), fields(nb, natives, native)
    ordinary = compare(case, 'ordinary', of, nf)
    if any(torch.count_nonzero(t).item() for t in native.status.values()):
        raise RuntimeError('Native success status is not zero')
    ot, nt = traced(original_run), traced(native_run)
    if numerical_trace(ot, False) != numerical_trace(nt, True):
        (a.output/'failed-trace.json').write_text(json.dumps(dict(case=case, original=ot, native=nt), indent=2)+'\n')
        raise RuntimeError('Actual numerical dispatch order/grid/block mismatch: '+case)
    replay = compare(case, 'replay2', of, nf)
    guarded = None
    if a.matrix == 'fault':
        # Cohort refusal must not touch numerical operands/candidates. Bookkeeping
        # statuses/counts are explicitly separate; recovery restores exact values.
        subset = {name: t for name, t in nf.items() if name not in ('nk', 'sparse')}
        hashes = {name: sha(t) for name, t in subset.items()}
        guard = torch.ones((1,), dtype=torch.int32, device='cuda')
        gt = traced(lambda: call('lie_cuda_attn_multi_guard_enqueue', c.byref(native.args), span(guard)))
        if any(sha(t) != hashes[name] for name, t in subset.items()):
            raise RuntimeError('Upstream refusal changed a numerical candidate')
        if native.status['prep'].item() != 16 or native.status['attention'].item() != 2:
            raise RuntimeError('Upstream refusal status missing')
        if capacity > 2048 and not torch.all(native.status['pool'] == 16).item():
            raise RuntimeError('Per-stream upstream pool status missing')
        guard.zero_()
        call('lie_cuda_attn_multi_guard_enqueue', c.byref(native.args), span(guard))
        stream.synchronize()
        recovery = compare(case, 'recovery', of, nf)
        if any(torch.count_nonzero(t).item() for t in native.status.values()):
            raise RuntimeError('Successful recovery retains a stale status')
        guarded = dict(replays=2, numerical_candidates_unchanged=True, graph=gt, recovery_fields=recovery)
    for name, t in immutable.items():
        if sha(t) != before[name]:
            raise RuntimeError('Read-only input changed: '+name)
    for name in ('po', 'pm', 'pl'):
        used = getattr(ob.attn, name).numel()
        suffix = getattr(native, name)[used:]
        expected = {'po': -3.25, 'pm': -4.5, 'pl': -5.75}[name]
        if suffix.numel() and not torch.all(suffix == expected).item():
            raise RuntimeError('Unused conservative partial reservation changed')
    controls.append(dict(case=case, capacity=capacity, rows=rows, segments=segments, bits=bits,
        nch=ob.attn.nch, qsa=ob.attn.qsa, table_bytes=native.table_bytes, table_ints_sha256=native.ints_sha256,
        pointer_table_sha256=native.pointer_sha256, complete_fields=ordinary, replay2_fields=replay,
        original_graph=ot, native_graph=nt, numerical_launch_geometry_exact=True, guard=guarded,
        inputs_sha256=before, inputs_immutable=True, native_status_zero=True,
        extra_native_bookkeeping='Status memsets and plan_multi; retained in complete actual graph',
        dynamic_shared_allocation_equivalence_accepted=False, workspace_reservation_equivalence_accepted=False))
    save()
    print(json.dumps(dict(case=case, fields=len(ordinary), exact_bytes=sum(f['bytes'] for f in ordinary),
                         status_zero=True, numerical_launch_geometry_exact=True)), flush=True)


try:
    save()
    ordinary = [(128, [(0, 1), (123, 5)]), (1024, [(507, 9), (1, 3)]),
                (1536, [(1019, 9)]), (2048, [(2043, 5)]),
                (8192, [(0, 3), (2047, 9), (8187, 5)]),
                (262144, [(131069, 7)]), (1048576, [(1048569, 7)])]
    fault = [(8192, [(0, 3), (2047, 9), (8187, 5)])]
    with torch.cuda.stream(stream):
        cases = [(128, [(0, 1), (123, 5)])] if a.matrix == 'compiler' else fault if a.matrix == 'fault' else ordinary
        for number, (capacity, segments) in enumerate(cases):
            for bits in (0, 8):
                if capacity == 1048576 and bits == 0:
                    continue  # Explicit budget bound; complete BF16 multi controls run through 256K.
                run_case(number, capacity, segments, bits)
                stream.synchronize()
                gc.collect()
    report['exit_code'] = 0
except BaseException as error:
    report['errors'].append(dict(type=type(error).__name__, message=str(error)))
    save()
    raise
finally:
    save()
print(json.dumps(dict(exit_code=report['exit_code'], controls=len(controls), whole_algorithm_qualified=False)), flush=True)
