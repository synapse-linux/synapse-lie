# SPDX-License-Identifier: MIT
"""Compare shared C17 pending ownership/Tables against frozen original host AST.

No Torch/CUDA import, device operation, model arithmetic or performance proof.
The completion outcomes here are explicitly simulated CPU metadata controls.
"""
import argparse
import ctypes as c
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import time
from types import SimpleNamespace

import numpy as np


class Options(c.Structure):
    _fields_ = [(name, c.c_uint32) for name in ('max_streams', 'max_rows', 'layers')] + [('memory_budget_bytes', c.c_size_t)]


class Ticket(c.Structure):
    _fields_ = [('owner', c.c_void_p), ('generation', c.c_uint64)]


class Input(c.Structure):
    _fields_ = [('id', c.c_uint64), ('rows', c.c_uint32)]


class Segment(c.Structure):
    _fields_ = [('id', c.c_uint64)] + [(name, c.c_uint32) for name in ('rows', 'base', 'pending_base', 'pending_count')]


class View(c.Structure):
    _fields_ = [('segments', c.POINTER(Segment))] + [(name, c.c_uint32) for name in
        ('streams', 'rows', 'layers', 'current_parity', 'preceding_rows')]


class Status(c.Structure):
    _fields_ = [('phase', c.c_int), ('generation', c.c_uint64), ('accepted_rounds', c.c_uint64)] + [
        (name, c.c_uint32) for name in ('registered_streams', 'pending_streams', 'streams', 'rows',
            'layers_attempted', 'current_parity', 'cancelled', 'holds')] + [('storage_bytes', c.c_size_t)]


def load_reference(root):
    path = root / 'tools/tensorfold-v061/check-gdn-tables.py'
    spec = importlib.util.spec_from_file_location('original_tables_host_boundary', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.oracle(root)


def bindings(path, host):
    class State(c.Structure):
        _fields_ = [('id', c.c_uint64), ('convolution', host.Span), ('recurrent', host.Span)]

    class Bound(c.Structure):
        _fields_ = [('args', c.POINTER(host.Args)), ('info', host.Info)] + [
            (name, host.Span) for name in ('integers', 'pointers', 'convolution', 'recurrent')]

    library = c.CDLL(str(path))
    methods = {
        'lie_pending_rows_create': [c.POINTER(Options), c.POINTER(c.c_void_p), c.c_void_p],
        'lie_pending_rows_add': [c.c_void_p, c.c_uint64, c.c_void_p],
        'lie_pending_rows_begin': [c.c_void_p, c.POINTER(Input), c.c_uint32, c.POINTER(Ticket), c.c_void_p],
        'lie_pending_rows_borrow': [c.c_void_p, Ticket, c.POINTER(View), c.c_void_p],
        'lie_pending_rows_snapshot': [c.c_void_p, c.POINTER(Status), c.c_void_p],
        'lie_pending_rows_attempt': [c.c_void_p, Ticket, c.c_uint32, c.c_void_p],
        'lie_pending_rows_cancel': [c.c_void_p, Ticket, c.c_void_p],
        'lie_pending_rows_seal': [c.c_void_p, Ticket, c.c_void_p],
        'lie_pending_rows_complete': [c.c_void_p, Ticket, c.c_uint32, c.c_void_p],
        'lie_pending_rows_accept': [c.c_void_p, Ticket, c.POINTER(c.c_int32), c.c_uint32, c.c_void_p],
        'lie_pending_rows_prepare_accept': [c.c_void_p, Ticket, c.POINTER(c.c_int32), c.c_uint32, c.c_void_p],
        'lie_pending_rows_finish_accept': [c.c_void_p, Ticket, c.c_uint32, c.c_void_p],
        'lie_pending_rows_discard': [c.c_void_p, Ticket, c.c_void_p],
        'lie_pending_rows_close': [c.POINTER(c.c_void_p), c.c_void_p],
        'lie_cuda_gdn_pending_create': [c.c_void_p, c.c_uint32, c.c_uint32, c.c_size_t, c.POINTER(c.c_void_p), c.c_void_p],
        'lie_cuda_gdn_pending_bind': [c.c_void_p, Ticket, host.Span, c.POINTER(Bound), c.c_void_p],
        'lie_cuda_gdn_pending_close': [c.POINTER(c.c_void_p), c.c_void_p],
    }
    for name, args in methods.items():
        fn = getattr(library, name)
        fn.argtypes = args
        fn.restype = c.c_int
    return library, State, Bound


def ok(value):
    if value:
        raise RuntimeError('Valid metadata operation refused: ' + str(value))


def compare(actual, expected, name):
    if actual != expected:
        raise RuntimeError('Complete original/native bytes differ: ' + name)


def sequence(library, State, Bound, host, original, nv, layers, streams, capacity, rounds, seed, large=False):
    core = c.c_void_p()
    backend = c.c_void_p()
    total_fields = total_bytes = 0
    witness = hashlib.sha256()
    rng = random.Random(seed)
    ids = [11 * (index + 1) for index in range(streams)]
    held = {ident: [] for ident in ids}
    scratch = SimpleNamespace(lin=layers, parity=0)
    options = Options(streams, capacity, layers, c.c_size_t(-1).value)
    ok(library.lie_pending_rows_create(c.byref(options), c.byref(core), None))
    for ident in ids:
        ok(library.lie_pending_rows_add(core, ident, None))
    ok(library.lie_cuda_gdn_pending_create(core, nv // 3, nv, c.c_size_t(-1).value, c.byref(backend), None))
    previous = 0
    accepted = 0
    scenarios = {'accepted': 0, 'suppressed': 0, 'executed_discard': 0, 'invalid_accept': 0}
    try:
        for turn in range(rounds):
            rng.shuffle(ids)
            lengths = ([capacity] if large else [rng.choice((1, 2, 3, 7, 31, 33, 65, 257)) for _ in ids])
            inputs = (Input * streams)(*(Input(ident, rows) for ident, rows in zip(ids, lengths)))
            ticket = Ticket()
            ok(library.lie_pending_rows_begin(core, inputs, streams, c.byref(ticket), None))
            native = View()
            ok(library.lie_pending_rows_borrow(core, ticket, c.byref(native), None))
            if (native.streams, native.rows, native.layers, native.current_parity, native.preceding_rows) != (
                    streams, sum(lengths), layers, scratch.parity, previous):
                raise RuntimeError('Core cohort geometry/parity differs')
            segments = []
            descriptors = (State * streams)()
            loans = []
            bases = []
            base = 0
            conv_bytes = 3 * (2 * (nv // 3) + nv) * 128 * 2
            state_bytes = nv * 128 * 128 * 4
            for index, (ident, rows) in enumerate(zip(ids, lengths)):
                meta = native.segments[index]
                if (meta.id, meta.rows, meta.base) != (ident, rows, base):
                    raise RuntimeError('Core stable identity/current prefix differs')
                if list(range(meta.pending_base, meta.pending_base + meta.pending_count)) != held[ident]:
                    raise RuntimeError('Core lost/reordered preceding accepted rows')
                banks = [[0x1000000000 + ident * 0x1000000000 + li * 0x4000000 + bank * 0x2000000
                          for li in range(layers)] for bank in range(2)]
                selection = [rng.randrange(2) for _ in range(layers)]
                convolution = [0x100000000000 + ident * 0x1000000000 + li * 0x4000000 for li in range(layers)]
                state = SimpleNamespace(conv=[host.Pointer(p) for p in convolution],
                                        rec=host.Rec(banks), cur=selection)
                cs = (host.Span * layers)(*(host.Span(p, conv_bytes) for p in convolution))
                rs = (host.Span * layers)(*(host.Span(banks[selection[li]][li], state_bytes) for li in range(layers)))
                descriptors[index] = State(ident, host.span(cs), host.span(rs))
                loans.extend((cs, rs))
                segments.append((state, base, base + rows))
                bases.append(base)
                base += rows
            # Original Tables receives cohort order; native state descriptors can
            # be independently reordered without changing stable-ID association.
            descriptor_order = list(range(streams))
            rng.shuffle(descriptor_order)
            shuffled = (State * streams)(*(descriptors[index] for index in descriptor_order))
            bound = Bound()
            ok(library.lie_cuda_gdn_pending_bind(backend, ticket, host.span(shuffled), c.byref(bound), None))
            table = original['Tables'](SimpleNamespace(device=None), scratch, segments, [held[ident] for ident in ids])
            expected_i = np.concatenate([table.sid.a.ravel(), table.win.a.ravel(), table.plan.entries.a.ravel(),
                table.plan.starts.a.ravel(), table.held.a.ravel(), table.held_counts.a.ravel()])
            expected_p = np.concatenate([table.conv.a.ravel(), table.state.a.ravel()])
            for name, span, expected in (('I32 Tables', bound.integers, expected_i), ('I64 selected pointers', bound.pointers, expected_p)):
                payload = c.string_at(span.data, span.bytes)
                compare(payload, expected.tobytes(), name)
                total_fields += expected.size
                total_bytes += len(payload)
                witness.update(payload)
            if bound.args.contents.saved_nodes != previous or bound.info.current_parity != scratch.parity:
                raise RuntimeError('Bound original preceding-bank geometry differs')
            conv_loans = c.cast(bound.convolution.data, c.POINTER(host.Span))
            rs_loans = c.cast(bound.recurrent.data, c.POINTER(host.Span))
            for li in range(layers):
                for index in range(streams):
                    at = li * streams + index
                    if conv_loans[at].data != table.conv.a[li, index] or rs_loans[at].data != table.state.a[li, index]:
                        raise RuntimeError('Retained round HOST loans differ from sealed pointer contents')
            mode = turn % 17
            if mode == 4:
                ok(library.lie_pending_rows_cancel(core, ticket, None))
                ok(library.lie_pending_rows_seal(core, ticket, None))
                ok(library.lie_pending_rows_complete(core, ticket, 1, None))
                ok(library.lie_pending_rows_discard(core, ticket, None))
                scenarios['suppressed'] += 1
            else:
                for li in range(layers):
                    ok(library.lie_pending_rows_attempt(core, ticket, li, None))
                ok(library.lie_pending_rows_seal(core, ticket, None))
                ok(library.lie_pending_rows_complete(core, ticket, 0, None))
                if mode == 9:
                    ok(library.lie_pending_rows_cancel(core, ticket, None))
                    ok(library.lie_pending_rows_discard(core, ticket, None))
                    held = {ident: [] for ident in ids}
                    scenarios['executed_discard'] += 1
                else:
                    kept = [rng.randrange(rows + 1) for rows in lengths]
                    if mode == 0:
                        kept = [0] * streams
                    if mode == 1:
                        kept = lengths.copy()
                    bad = (c.c_int32 * streams)(*kept)
                    bad[streams - 1] = lengths[-1] + 1
                    before = Status()
                    ok(library.lie_pending_rows_snapshot(core, c.byref(before), None))
                    if library.lie_pending_rows_accept(core, ticket, bad, streams, None) != 1:
                        raise RuntimeError('Out-of-range accepted prefix not refused')
                    after = Status()
                    ok(library.lie_pending_rows_snapshot(core, c.byref(after), None))
                    if [getattr(before, name) for name, _ in Status._fields_] != [getattr(after, name) for name, _ in Status._fields_]:
                        raise RuntimeError('Refused accepted frontier mutated metadata')
                    scenarios['invalid_accept'] += 1
                    expected_held = original['keep'](table, kept)
                    accepted_counts = (c.c_int32 * streams)(*kept)
                    if turn % 2:
                        ok(library.lie_pending_rows_prepare_accept(core, ticket, accepted_counts, streams, None))
                        committing = Status()
                        ok(library.lie_pending_rows_snapshot(core, c.byref(committing), None))
                        if (committing.phase, committing.current_parity, committing.accepted_rounds) != (5, table.cur, accepted):
                            raise RuntimeError('Acceptance preparation published scratch parity early')
                        if library.lie_pending_rows_cancel(core, ticket, None) != 1:
                            raise RuntimeError('Cancellation revoked an admitted acceptance commit')
                        for index in range(streams):
                            accepted_counts[index] = 0
                        ok(library.lie_pending_rows_finish_accept(core, ticket, 1, None))
                    else:
                        ok(library.lie_pending_rows_accept(core, ticket, accepted_counts, streams, None))
                    held = dict(zip(ids, expected_held))
                    previous = sum(lengths)
                    accepted += 1
                    scenarios['accepted'] += 1
            status = Status()
            ok(library.lie_pending_rows_snapshot(core, c.byref(status), None))
            if (status.phase, status.current_parity, status.accepted_rounds, status.pending_streams, status.holds) != (
                    0, scratch.parity, accepted, sum(bool(rows) for rows in held.values()), 1):
                raise RuntimeError('Retired core frontier/pending/parity/metadata pin differs')
    finally:
        # A comparison failure may leave ACTIVE state; do not fabricate device
        # completion to force cleanup. This process has no GPU resources.
        status = Status()
        if library.lie_pending_rows_snapshot(core, c.byref(status), None) == 0 and status.phase == 0:
            ok(library.lie_cuda_gdn_pending_close(c.byref(backend), None))
            ok(library.lie_pending_rows_close(c.byref(core), None))
    return {'rounds': rounds, 'fields': total_fields, 'bytes': total_bytes,
            'sha256': witness.hexdigest(), 'scenarios': scenarios}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    if not out.is_relative_to(root / 'evidence'):
        parser.error('Output must be a private worktree evidence directory')
    out.mkdir(exist_ok=False)
    report = {'scope': 'CPU original Tables/keep and C17 pending metadata only; no GPU/model/performance proof',
              'started_ns': time.time_ns(), 'exit_code': 125, 'commands': [], 'errors': [], 'controls': {}}
    names = ('include/lie/pending_rows.h', 'src/pending_rows.c', 'include/lie/cuda_gdn_pending.h',
             'src/cuda_gdn_pending.c', 'src/cuda_gdn_tables.c', 'tests/test_pending_rows.c',
             'tests/test_gdn_pending.c', 'tools/tensorfold-v061/check-pending-owner.py',
             'tools/tensorfold-v061/check-gdn-tables.py', 'CMakeLists.txt')
    report['source_sha256'] = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}
    try:
        host, original = load_reference(root)
        report.update(original_pin=host.PIN, original_source_sha256=host.SOURCES, numpy_version=np.__version__)
        for variant, compiler in (('gcc', 'cc'), ('clang', 'clang')):
            library_path = out / (variant + '-pending.so')
            argv = [compiler, '-std=c17', '-O2', '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-shared', '-fPIC',
                '-pthread', '-I' + str(root / 'include'), *(str(root / ('src/' + name + '.c')) for name in
                ('pending_rows', 'cuda_gdn_pending', 'cuda_gdn_tables')), '-o', str(library_path)]
            with (out / (variant + '-build.stdout.log')).open('xb') as stdout, (out / (variant + '-build.stderr.log')).open('xb') as stderr:
                result = subprocess.run(argv, stdout=stdout, stderr=stderr, env=dict(os.environ, LC_ALL='C'))
            report['commands'].append({'argv': argv, 'exit_code': result.returncode})
            if result.returncode:
                raise RuntimeError('Native pending bridge compilation failed: ' + variant)
            library, State, Bound = bindings(library_path, host)
            proofs = []
            for nv in (24, 48):
                for streams, layers in ((1, 1), (3, 2), (8, 36)):
                    proof = sequence(library, State, Bound, host, original, nv, layers, streams, 2048, 128, nv + layers)
                    proofs.append(dict(nv=nv, layers=layers, streams=streams, capacity=2048, **proof))
                for rows in (8192, 65536, 131072):
                    proof = sequence(library, State, Bound, host, original, nv, 36, 1, rows, 3, rows + nv, True)
                    proofs.append(dict(nv=nv, layers=36, streams=1, capacity=rows, **proof))
            report['controls'][variant] = {'sequences': proofs, 'rounds': sum(p['rounds'] for p in proofs),
                'exact_fields': sum(p['fields'] for p in proofs), 'exact_bytes': sum(p['bytes'] for p in proofs),
                'library_sha256': hashlib.sha256(library_path.read_bytes()).hexdigest()}
            print(json.dumps({'variant': variant, 'rounds': report['controls'][variant]['rounds'],
                              'exact_bytes': report['controls'][variant]['exact_bytes']}), flush=True)
        if report['controls']['gcc']['sequences'] != report['controls']['clang']['sequences']:
            raise RuntimeError('Compiler control complete metadata witnesses differ')
        host.oracle(root)
        report['exit_code'] = 0
    except BaseException as error:
        report['errors'].append({'type': type(error).__name__, 'message': str(error)})
    report['source_unchanged'] = all(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
                                   for name, digest in report['source_sha256'].items())
    if not report['source_unchanged']:
        report['errors'].append({'type': 'SourceChanged', 'message': 'Source changed during the oracle run'})
        report['exit_code'] = 125
    report['ended_ns'] = time.time_ns()
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'exit_code': report['exit_code'], 'errors': report['errors']}), flush=True)
    raise SystemExit(report['exit_code'])


if __name__ == '__main__':
    main()
