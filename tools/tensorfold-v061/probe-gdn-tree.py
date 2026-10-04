# SPDX-License-Identifier: MIT
"""Capture unchanged-original CUDA tree/replay operands and complete byte witnesses.

Private operator fixtures, not model inference or performance evidence. The
binary format is shared only with tests/cuda_gdn_tree_equal_input.c. All table
addresses are rebuilt by the native diagnostic, never serialized as authority.
"""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--original-root', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(exist_ok=False)
sys.path.insert(0, str(a.original_root / 'third_party/tensorfold-v061-path/src'))
import torch
from tensorfold.cuda.kernels import gdn

device = torch.device('cuda', 0)
stream = torch.cuda.Stream()
generator = torch.Generator(device='cpu').manual_seed(73192)
record = {'scope': 'Unchanged-original private GDN tree/replay GPU fixtures; no model selection or performance',
          'torch_version': torch.__version__, 'cases': [], 'fixture_manifest': {}, 'errors': [], 'exit_code': 125}


def save():
    (a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')


def raw(t):
    return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def witness(name, data):
    (a.output / name).write_bytes(data)
    record['fixture_manifest'][name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def random(shape, dtype=torch.float32, scale=.08, offset=0):
    return (torch.randn(shape, generator=generator) * scale + offset).to(dtype).to(device)


def ints(values):
    return torch.tensor(values, dtype=torch.int32, device=device)


def rows_counts(streams, nodes, mode, zero=False):
    width = 0 if mode == 'empty' else 3
    rs = 0 if mode in ('broadcast', 'empty') else width + (4 if mode == 'padded' else 0)
    cs = 0 if mode == 'broadcast' else (3 if mode == 'padded' else 1)
    nr = (streams - 1) * rs + width if width else 0
    nc = (streams - 1) * cs + 1
    r = torch.full((nr,), -777, dtype=torch.int32, device=device)
    counts = torch.full((nc,), -999, dtype=torch.int32, device=device)
    rv = torch.as_strided(r, (streams, width), (rs, 1))
    cv = torch.as_strided(counts, (streams,), (cs,))
    for s in range(streams):
        if width:
            rv[s].copy_(ints([(s * 2 + i) % nodes for i in range(width)] if rs else [i % nodes for i in range(width)]))
        cv[s] = 0 if zero or not width else (2 if cs == 0 else (s + 2) % (width + 1))
    return rv, cv, r, counts, width, rs, cs


def packet(kind, params, buffers, initial_states, initial_final, output, states, final, layers=()):
    index = len(record['cases'])
    blobs = [bytes(x) for x in buffers] + [initial_states, initial_final, output, states, final] + list(layers)
    assert len(blobs) == 23 + (4 * params[14] if kind else 0)
    header = [1, kind, *params]
    assert len(header) == 20
    data = b'LIEGDN1\0' + struct.pack('<20I', *header)
    for blob in blobs:
        data += struct.pack('<Q', len(blob)) + blob
    name = f'case-{index:03}.bin'
    witness(name, data)
    expected = output + states + final
    witness(f'case-{index:03}-original.bin', expected)
    item = {'index': index, 'kind': 'replay' if kind else 'tree', 'params': header,
            'expected_bytes': len(expected), 'original_sha256': hashlib.sha256(expected).hexdigest()}
    record['cases'].append(item)
    save()


def tree(slots, key_type, dv, table, pending, final_mode=0, hk=2, hv=6, empty=False, live_slots=False):
    streams = 3 if table else 1
    # Empty stream ranges are deliberately included in table-mode cases.
    parents = [[-1, 0, 1, 2, 3]] if not slots else [[-1, 0, 0, 1, 1, 2, 2]]
    if table:
        parents = parents + [[]] + [[-1, 0, 1] if not slots else [-1, 0, 0]]
    if empty:
        parents = [[] for _ in range(streams)]
    if live_slots:
        n = 4 * slots - 1
        parents[0] = [-1] + [(i - 1) // 2 for i in range(1, n)]
    entries, starts, needed = [], [0], 0
    for branch in parents:
        if live_slots and branch:
            # The original level-order planner body, deliberately retaining
            # every live slot; the model's min-slot heuristic is unchanged.
            flat, need = gdn._order_slots(branch, list(range(len(branch))))
        else:
            flat, need = gdn.schedule(branch) if branch else ([], 0)
        base = starts[-1]
        entries.extend(x + base if i % 3 == 0 else x for i, x in enumerate(flat))
        starts.append(base + len(branch))
        needed = max(needed, need)
    assert needed <= slots
    if live_slots:
        assert needed == slots
    nodes = starts[-1]
    max_rows = max(1, max(map(len, parents)))
    dtype = torch.float32 if key_type else torch.bfloat16
    q, k = [random((nodes, hk, 128), dtype) for _ in range(2)]
    v = random((nodes, hv, dv), torch.bfloat16)
    g, beta = [random((nodes, hv), scale=.02, offset=x) for x in (.9, .6)]
    states = [random((hv, dv, 128), scale=.02) for _ in range(streams)]
    initial = b''.join(raw(t) for t in states)
    finals = states if final_mode == 2 else [random((hv, dv, 128), scale=.03) for _ in range(streams)]
    final_initial = b''.join(raw(t) for t in finals) if final_mode == 1 else b''
    buffers = [b''] * 18
    for i, t in enumerate((q, k, v, g, beta)):
        buffers[i] = raw(t)
    buffers[7] = raw(ints(starts)) if table else b''
    plan = ints(entries).view(nodes, 3)
    buffers[8] = raw(plan)
    buffers[9] = bytes([0xa5]) * (nodes * hv * dv * 2)
    ps, width, rs, cs = 0, 0, 0, 0
    pending_tensors = None
    if pending:
        ps = 9
        pk = random((ps, hk, 128), dtype)
        pv = random((ps, hv, dv), torch.bfloat16)
        pg, pb = [random((ps, hv), scale=.02, offset=x) for x in (.9, .6)]
        rows, counts, rstorage, cstorage, width, rs, cs = rows_counts(streams, ps, pending)
        pending_tensors = [pk, pv, pg, pb, rows, counts]
        for i, t in enumerate((pk, pv, pg, pb, rstorage, cstorage), 10):
            buffers[i] = raw(t)
    pointers = torch.tensor(gdn.pointers(states), dtype=torch.int64, device=device) if table else None
    final = None
    if final_mode:
        final = torch.tensor(gdn.pointers(finals), dtype=torch.int64, device=device) if table else finals[0]
    y = gdn.tree(q, k, v, g, beta, gdn.Plan(plan, ints(starts), slots, max_rows),
                 state=None if table else states[0], table=pointers, pending=pending_tensors, final=final)
    stream.synchronize()
    params = [nodes, streams, hk, hv, dv, key_type, slots, max_rows, ps, width, rs, cs,
              int(bool(final_mode)), int(final_mode == 2), 1, 0, int(table), needed]
    packet(0, params, buffers, initial, final_initial, raw(y), b''.join(raw(t) for t in states),
           b''.join(raw(t) for t in finals) if final_mode else b'')


def replay(key_type, dv, in_place, mode='padded', nodes=9, zero=False, hk=2, hv=6):
    layers, streams = 3, 2
    dtype = torch.float32 if key_type else torch.bfloat16
    saved = []
    for _ in range(layers):
        saved.append([random((nodes, hk, 128), dtype), random((nodes, hv, dv), torch.bfloat16),
                      random((nodes, hv), scale=.02, offset=.9), random((nodes, hv), scale=.02, offset=.6)])
    states = [[random((hv, dv, 128), scale=.02) for _ in range(layers)] for _ in range(streams)]
    initial = b''.join(raw(t) for s in states for t in s)
    rows, counts, rstorage, cstorage, width, rs, cs = rows_counts(streams, nodes, mode, zero)
    transposed = list(zip(*saved))
    table = torch.tensor(gdn.replay_table(*transposed, states), dtype=torch.int64, device=device)
    out = gdn.replay(table, layers, streams, rows, counts, saved[0][0], saved[0][1], in_place=in_place)
    stream.synchronize()
    buffers = [b''] * 18
    buffers[1], buffers[2] = raw(rstorage), raw(cstorage)
    buffers[3] = b'' if in_place else bytes([0xa5]) * len(initial)
    params = [nodes, streams, hk, hv, dv, key_type, 0, 0, 0, width, rs, cs, 0, 0, layers, int(in_place), 1, 0]
    packet(1, params, buffers, initial, b'', b'' if in_place else raw(out),
           b''.join(raw(t) for s in states for t in s), b'', [raw(t) for layer in saved for t in layer])


try:
    extension = Path(gdn._ext().__file__)
    ninja = extension.parent / 'build.ninja'
    flags = ninja.read_text()
    if '--fmad=false' not in flags or 'compute_121' not in flags:
        raise RuntimeError('Original contraction/SM121 flags differ')
    record['original_extension_sha256'] = hashlib.sha256(extension.read_bytes()).hexdigest()
    record['original_build_ninja_sha256'] = hashlib.sha256(ninja.read_bytes()).hexdigest()
    witness('original-build.ninja', ninja.read_bytes())
    record['original_gdn_source_sha256'] = hashlib.sha256((Path(gdn.__file__).parent / 'gdn.cu').read_bytes()).hexdigest()
    if record['original_gdn_source_sha256'] != '06347072707ee342e4bc45b2f3e9d8fea2042802745c79fd7a038e3d15a1e6e9':
        raise RuntimeError('Original GDN source identity differs')
    with torch.no_grad(), torch.cuda.stream(stream):
        # Force each declared slot capacity after obtaining a valid original
        # plan. This tests dispatch capacity, not a different planner policy.
        for slots in (0, 2, 4, 8, 16, 32):
            for keys in (0, 1):
                for i, dv in enumerate((1, 7, 33, 35, 128, 513)):
                    tree(slots, keys, dv, i % 2 == 0, 'padded' if i % 2 == 0 else None)
                tree(slots, keys, 128, True, 'broadcast')
        for keys in (0, 1):
            for table in (False, True):
                for final_mode in (1, 2):
                    tree(0, keys, 35, table, 'padded', final_mode)
                tree(0, keys, 33, table, 'padded', empty=True)
            for slots in (0, 8, 32):
                tree(slots, keys, 128, True, 'padded', hk=16, hv=48)
            for dv in (1, 7, 33, 35, 128, 513):
                for inplace in (False, True):
                    replay(keys, dv, inplace)
            for inplace in (False, True):
                replay(keys, 35, inplace, 'broadcast')
                replay(keys, 33, inplace, 'padded', zero=True)
                replay(keys, 33, inplace, 'empty', nodes=0, zero=True)
                replay(keys, 128, inplace, 'padded', hk=16, hv=48)
        for slots in (1, 2, 4, 8, 16, 32):
            for keys in (0, 1):
                tree(slots, keys, 35, True, 'padded', live_slots=True)
    record['case_count'] = len(record['cases'])
    assert record['case_count'] == 154
    witness('suite.txt', (str(record['case_count']) + '\n').encode())
    record.update(original_source_unmodified=True, numerical_model_qualified=False, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    save()
print(json.dumps({k: v for k, v in record.items() if k not in ('cases', 'fixture_manifest')}), flush=True)
raise SystemExit(record['exit_code'])
