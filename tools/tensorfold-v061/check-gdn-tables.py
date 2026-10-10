# SPDX-License-Identifier: MIT
"""Compare C17 host tables/keep with unchanged pinned Python; no CUDA/model execution."""
from pathlib import Path
import argparse
import ast
import ctypes as c
import hashlib
import json
import os
import random
import subprocess
import time
from types import SimpleNamespace
from typing import Sequence

import numpy as np

PIN = '17c73e189f5e6a5304cda7ea37f086f9c49b4788'
SOURCES = {
    'src/tensorfold/families/qwen4_exp/cuda/gdn_multi.py':
        '8f9721bf2510b312c475d107637e0ee3fba427205d305947a6031700367e90d4',
    'src/tensorfold/cuda/kernels/gdn.py':
        '84c8cebbadd11fc676ab15757d345ec7db150033e958a37ca2e3db62457264bf',
}


class Span(c.Structure):
    _fields_ = [('data', c.c_void_p), ('bytes', c.c_uint64)]


class Segment(c.Structure):
    _fields_ = [('rows', c.c_uint32), ('pending_count', c.c_uint32),
                ('pending_rows', Span), ('conv_loans', Span), ('state_loans', Span)]


class Args(c.Structure):
    _fields_ = [(k, c.c_uint32) for k in ('abi_version', 'struct_bytes', 'streams', 'layers',
                                        'nk', 'nv', 'saved_nodes', 'current_parity')] + [('segments', Span)]


class Info(c.Structure):
    _fields_ = [(k, c.c_uint32) for k in ('rows', 'streams', 'layers', 'width', 'max_rows',
                                        'slots', 'folds', 'current_parity')] + [
        (k, c.c_uint64) for k in ('i32_bytes', 'i64_bytes', 'conv_bytes', 'state_bytes',
                                 'sid', 'windows', 'plan', 'starts', 'held', 'counts', 'conv', 'state')]


class KeepInfo(c.Structure):
    _fields_ = [('width', c.c_uint32), ('next_parity', c.c_uint32),
                ('rows_bytes', c.c_uint64), ('counts_bytes', c.c_uint64)]


class Tensor:
    """Only host slicing/reshape at original to_device boundary; no Torch import."""
    def __init__(self, a):
        self.a = a

    def __getitem__(self, key):
        return Tensor(self.a[key])

    def view(self, *shape):
        return Tensor(self.a.reshape(*shape))


class Pointer:
    def __init__(self, address):
        self.address = address

    def data_ptr(self):
        return self.address


class Rec:
    def __init__(self, addresses):
        self.addresses = addresses

    def __getitem__(self, key):
        bank, layer = key
        return Pointer(self.addresses[bank][layer])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oracle(root):
    original = root / 'third_party/tensorfold-v061-path'
    manifest = json.loads((original / 'manifest.json').read_text())
    if manifest['source_pin'] != PIN:
        raise RuntimeError('Original source pin differs')
    for name, expected in SOURCES.items():
        if digest(original / name) != expected or manifest['files'][name] != expected:
            raise RuntimeError('Pinned original source differs: ' + name)
    nodes = ast.parse((original / 'src/tensorfold/cuda/kernels/gdn.py').read_text()).body
    chosen = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in
              ('_order_slots', 'schedule', 'plan_host')]
    if len(chosen) != 3:
        raise RuntimeError('Original plan function inventory differs')
    env = {'Sequence': Sequence}
    exec(compile(ast.Module(body=chosen, type_ignores=[]), 'original-gdn.py', 'exec'), env)
    env.update(np=np, torch=SimpleNamespace(int32=np.int32, int64=np.int64),
               shared=SimpleNamespace(plan_host=env['plan_host'],
                   Plan=lambda entries, starts, slots, most: SimpleNamespace(
                       entries=entries, starts=starts, slots=slots, max_rows=most),
                   to_device=lambda values, dtype, device: Tensor(np.asarray(values, dtype=dtype))))
    nodes = ast.parse((original / next(iter(SOURCES))).read_text()).body
    chosen = [n for n in nodes if (isinstance(n, ast.ClassDef) and n.name == 'Tables') or
              (isinstance(n, ast.FunctionDef) and n.name == 'keep')]
    if len(chosen) != 2:
        raise RuntimeError('Original Tables/keep inventory differs')
    future = ast.parse('from __future__ import annotations').body
    exec(compile(ast.Module(body=future + chosen, type_ignores=[]), 'original-gdn-multi.py', 'exec'), env)
    return env


def bindings(path):
    lib = c.CDLL(str(path))
    definitions = {
        'lie_cuda_gdn_tables_layout': [c.POINTER(Args), c.POINTER(Info), c.c_void_p],
        'lie_cuda_gdn_tables_pack': [c.POINTER(Args), Span, Span, c.POINTER(Info), c.c_void_p],
        'lie_cuda_gdn_keep_layout': [c.POINTER(Args), Span, c.POINTER(KeepInfo), c.c_void_p],
        'lie_cuda_gdn_keep_pack': [c.POINTER(Args), Span, Span, Span, c.POINTER(KeepInfo), c.c_void_p],
    }
    for name, args in definitions.items():
        fn = getattr(lib, name); fn.argtypes = args; fn.restype = c.c_int
    return lib


def span(array):
    return Span(c.cast(array, c.c_void_p), c.sizeof(array))


def compare(lib, original, case):
    nv, layers, parity, lengths, pending, saved, kept = case
    n = len(lengths); nk = nv // 3; conv_bytes = 3 * (2 * nk + nv) * 128 * 2
    state_bytes = nv * 128 * 128 * 4
    segments = (Segment * n)(); states = []; loans = []
    base = 0; original_segments = []
    for s in range(n):
        conv = [0x100000000 + (s * layers + li) * 0x1000000 for li in range(layers)]
        rec = [[0x2000000000 + ((s * 2 + bank) * layers + li) * 0x1000000
                for li in range(layers)] for bank in range(2)]
        cur = [(s + li + parity) % 2 for li in range(layers)]
        original_state = SimpleNamespace(conv=[Pointer(p) for p in conv], rec=Rec(rec), cur=cur)
        original_segments.append((original_state, base, base + lengths[s])); base += lengths[s]
        cs = (Span * layers)(*[Span(p, conv_bytes) for p in conv])
        rs = (Span * layers)(*[Span(rec[cur[li]][li], state_bytes) for li in range(layers)])
        held = (c.c_int32 * len(pending[s]))(*pending[s])
        segments[s] = Segment(lengths[s], len(pending[s]), span(held) if pending[s] else Span(), span(cs), span(rs))
        loans.extend([cs, rs, held]); states.append(original_state)
    args = Args(1, c.sizeof(Args), n, layers, nk, nv, saved, parity, span(segments))
    old = bytes(args)
    scratch = SimpleNamespace(lin=layers, parity=parity)
    t = original['Tables'](SimpleNamespace(device=None), scratch, original_segments, pending)
    expected_i = np.concatenate([t.sid.a.ravel(), t.win.a.ravel(), t.plan.entries.a.ravel(),
                                 t.plan.starts.a.ravel(), t.held.a.ravel(), t.held_counts.a.ravel()])
    expected_p = np.concatenate([t.conv.a.ravel(), t.state.a.ravel()])
    info = Info()
    if lib.lie_cuda_gdn_tables_layout(c.byref(args), c.byref(info), None):
        raise RuntimeError('Native table layout refused valid original case')
    want = (base, n, layers, t.held.a.shape[1], t.plan.max_rows, t.plan.slots, int(t.folds), parity,
            expected_i.nbytes, expected_p.nbytes, conv_bytes, state_bytes,
            0, base, 5 * base, 8 * base, 8 * base + n + 1,
            8 * base + n + 1 + t.held.a.size, 0, layers * n)
    if tuple(getattr(info, key) for key, _ in Info._fields_) != want:
        raise RuntimeError('Native/original table geometry or slice differs')
    ints = (c.c_int32 * (expected_i.size + 4))(); ptrs = (c.c_int64 * (expected_p.size + 4))()
    c.memset(ints, 0xa5, c.sizeof(ints)); c.memset(ptrs, 0x5a, c.sizeof(ptrs))
    if lib.lie_cuda_gdn_tables_pack(c.byref(args), span(ints), span(ptrs), c.byref(info), None):
        raise RuntimeError('Native table packing refused valid original case')
    got_i = bytes(ints); got_p = bytes(ptrs)
    if got_i[:info.i32_bytes] != expected_i.tobytes() or got_p[:info.i64_bytes] != expected_p.tobytes():
        raise RuntimeError('Native/original complete table bytes differ')
    if got_i[info.i32_bytes:] != b'\xa5' * 16 or got_p[info.i64_bytes:] != b'\x5a' * 32:
        raise RuntimeError('Packing changed unused output suffix')
    expected_held = original['keep'](t, kept)
    width = max([len(v) for v in expected_held] + [1])
    expected_rows = np.zeros((n, width), dtype=np.int32)
    for i, rows in enumerate(expected_held):
        expected_rows[i, :len(rows)] = rows
    k = (c.c_int32 * n)(*kept); ki = KeepInfo()
    if lib.lie_cuda_gdn_keep_layout(c.byref(args), span(k), c.byref(ki), None):
        raise RuntimeError('Native keep layout refused valid original case')
    if (ki.width, ki.next_parity, ki.rows_bytes, ki.counts_bytes) != (width, scratch.parity, n * width * 4, n * 4):
        raise RuntimeError('Native/original keep geometry differs')
    rows = (c.c_int32 * (n * width + 4))(); counts = (c.c_int32 * (n + 4))()
    c.memset(rows, 0xa5, c.sizeof(rows)); c.memset(counts, 0x5a, c.sizeof(counts))
    if lib.lie_cuda_gdn_keep_pack(c.byref(args), span(k), span(rows), span(counts), c.byref(ki), None):
        raise RuntimeError('Native keep packing refused valid original case')
    if bytes(rows)[:ki.rows_bytes] != expected_rows.tobytes() or bytes(counts)[:ki.counts_bytes] != bytes(k):
        raise RuntimeError('Native/original accepted prefix bytes differ')
    if bytes(rows)[ki.rows_bytes:] != b'\xa5' * 16 or bytes(counts)[ki.counts_bytes:] != b'\x5a' * 16:
        raise RuntimeError('Keep changed unused output suffix')
    if bytes(args) != old:
        raise RuntimeError('Native packing mutated caller parity or input descriptor')
    return int(expected_i.size + expected_p.size + expected_rows.size + n), (
        expected_i.tobytes() + expected_p.tobytes() + expected_rows.tobytes() + bytes(k))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]; out = args.output.resolve()
    if not out.is_relative_to(root / 'evidence'):
        parser.error('Output must be a private worktree evidence directory')
    out.mkdir(exist_ok=False)
    proof = {'scope': 'CPU original host metadata only; no CUDA, model, owner publication or performance proof',
             'exit_code': 125, 'started_ns': time.time_ns(), 'commands': [], 'errors': [],
             'original_pin': PIN, 'original_source_sha256': SOURCES, 'numpy_version': np.__version__}
    try:
        original = oracle(root); rng = random.Random(4108); cases = []
        for nv in (24, 48):
            for parity in (0, 1):
                for layers in (1, 2, 36):
                    for lengths in ([1], [1, 1, 1], [2, 5, 1], [3, 4, 33, 65], [2048, 2, 1]):
                        for folds in (False, True):
                            saved = 17
                            pending = [[rng.randrange(saved) for _ in range(rng.randrange(9))]
                                       if folds else [] for _ in lengths]
                            cases.append((nv, layers, parity, lengths, pending, saved,
                                          [rng.randrange(n + 1) for n in lengths]))
        for _ in range(384):
            lengths = [rng.choice((1, 2, 3, 4, 8, 31, 32, 33, 65, 257)) for _ in range(rng.randint(1, 8))]
            saved = rng.choice((1, 3, 33, 2048))
            pending = [[rng.randrange(saved) for _ in range(rng.randrange(13))] for _ in lengths]
            cases.append((rng.choice((24, 48)), rng.choice((1, 2, 12, 36)), rng.randrange(2),
                          lengths, pending, saved, [rng.randrange(n + 1) for n in lengths]))
        # Larger host metadata, explicitly not a context/GPU admission claim.
        for length in (8192, 65536):
            cases.append((48, 36, 1, [length], [[0, 32, 2]], 33, [length]))
        if len(cases) != 506:
            raise RuntimeError('Original/native case inventory differs')
        totals = []
        for variant, compiler in (('gcc', 'cc'), ('clang', 'clang')):
            library = out / (variant + '-tables.so')
            argv = [compiler, '-std=c17', '-O2', '-Wall', '-Wextra', '-Wpedantic', '-Werror',
                    '-shared', '-fPIC', '-I' + str(root / 'include'), str(root / 'src/cuda_gdn_tables.c'),
                    '-o', str(library)]
            with (out / (variant + '-build.stdout.log')).open('xb') as stdout, (
                    out / (variant + '-build.stderr.log')).open('xb') as stderr:
                result = subprocess.run(argv, stdout=stdout, stderr=stderr, env=dict(os.environ, LC_ALL='C'))
            proof['commands'].append({'variant': variant, 'argv': argv, 'exit_code': result.returncode})
            if result.returncode:
                raise RuntimeError('Native fixture compilation failed: ' + variant)
            lib = bindings(library); fields = size = 0; h = hashlib.sha256()
            for case in cases:
                count, payload = compare(lib, original, case); fields += count; size += len(payload); h.update(payload)
            report = {'cases': len(cases), 'exact_fields': fields, 'exact_bytes': size,
                      'original_table_keep_sha256': h.hexdigest(), 'library_sha256': digest(library)}
            proof.setdefault('completed_controls', {})[variant] = report
            totals.append((fields, size, h.hexdigest()))
        if len(set(totals)) != 1:
            raise RuntimeError('Compiler control field/byte inventories differ')
        oracle(root)  # Recheck immutable original source after all comparisons.
        proof['exit_code'] = 0
    except BaseException as error:
        proof['errors'].append({'type': type(error).__name__, 'message': str(error)})
    finally:
        proof['source_sha256'] = {name: digest(root / name) for name in (
            'include/lie/cuda_gdn_tables.h', 'src/cuda_gdn_tables.c', 'tests/test_gdn_tables.c',
            'tools/tensorfold-v061/check-gdn-tables.py')}
        proof['ended_ns'] = time.time_ns()
        (out / 'result.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
