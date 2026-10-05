# SPDX-License-Identifier: MIT
"""Compare HOST row/cache tables with unchanged pinned Step; no numerical forward."""
import argparse
import ast
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from types import SimpleNamespace
from typing import Sequence

import numpy as np

PIN = '17c73e189f5e6a5304cda7ea37f086f9c49b4788'
SOURCE = 'src/tensorfold/families/qwen4_exp/cuda/attn_multi.py'
SHA = 'c075cf5e9c3dbf80a7ae2eaf3a6af4105d4efb23d78dc58721bb73636406cac7'


class Span(c.Structure):
    _fields_ = [('data', c.c_void_p), ('bytes', c.c_uint64)]


class Loan(c.Structure):
    _fields_ = [('address', c.c_uint64), ('bytes', c.c_uint64)]


class Segment(c.Structure):
    _fields_ = [('first', c.c_uint32), ('rows', c.c_uint32), ('pointers', Span), ('auxiliary', Span)]


class Args(c.Structure):
    _fields_ = [(k, c.c_uint32) for k in ('abi_version', 'struct_bytes', 'streams', 'layers',
        'pointer_fields', 'auxiliary_fields', 'pointer_alignment')] + [('segments', Span)]


class Info(c.Structure):
    _fields_ = [(k, c.c_uint32) for k in ('rows', 'streams', 'layers', 'pointer_fields',
        'auxiliary_fields', 'max_rows', 'max_end', 'pointer_alignment')] + [
        (k, c.c_uint64) for k in ('i32_bytes', 'i64_bytes', 'auxiliary_bytes',
                                'positions', 'stream_ids', 'first', 'counts')]


class Tensor:
    """Only HOST slice/reshape at original upload boundary; no Torch import."""
    def __init__(self, a):
        self.a = a

    def __getitem__(self, key):
        return Tensor(self.a[key])

    def view(self, *shape):
        return Tensor(self.a.reshape(*shape))


class Pointer:
    def __init__(self, address, shape=()):
        self.address, self.shape = address, shape

    def data_ptr(self):
        return self.address


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oracle(root):
    original = root / 'third_party/tensorfold-v061-path'
    manifest = json.loads((original / 'manifest.json').read_text())
    if manifest['source_pin'] != PIN or manifest['files'][SOURCE] != SHA or digest(original / SOURCE) != SHA:
        raise RuntimeError('Frozen Step source/pin differs')
    nodes = ast.parse((original / SOURCE).read_text()).body
    selected = [n for n in nodes if isinstance(n, ast.ClassDef) and n.name == 'Step']
    if len(selected) != 1:
        raise RuntimeError('Original Step inventory differs')
    env = dict(np=np, PTRS=6, Sequence=Sequence,
        torch=SimpleNamespace(int32=np.int32, int64=np.int64),
        shared=SimpleNamespace(to_device=lambda values, dtype, device: Tensor(np.asarray(values, dtype=dtype))))
    future = ast.parse('from __future__ import annotations').body
    exec(compile(ast.Module(body=future + selected, type_ignores=[]), str(original / SOURCE), 'exec'), env)
    return env['Step']


def span(a):
    return Span(c.cast(a, c.c_void_p), c.sizeof(a))


def bindings(path):
    lib = c.CDLL(str(path))
    lib.lie_row_tables_layout.argtypes = [c.POINTER(Args), c.POINTER(Info), c.c_void_p]
    lib.lie_row_tables_pack.argtypes = [c.POINTER(Args), Span, Span, Span, c.POINTER(Info), c.c_void_p]
    lib.lie_row_tables_layout.restype = lib.lie_row_tables_pack.restype = c.c_int
    return lib


def compare(lib, original, case):
    layers, firsts, lengths, mtp, images, moved, empty_scales = case
    n = len(lengths); chosen = 1 if mtp else layers; aux = 3 if any(images) else 0
    layers_list = [SimpleNamespace(index=4*i+3, linear=False) for i in range(layers)]
    weights = SimpleNamespace(device=None, layers=[SimpleNamespace(index=0, linear=True)] + layers_list,
        mtp=SimpleNamespace(layer=SimpleNamespace(index=99, linear=False)))
    segments = (Segment*n)(); keep = []; segs = []; base = 0
    for s in range(n):
        addresses = [[0x100000000 + (s*12*6 + li*6 + field)*0x10000 + moved*0x1000000000
            if not (empty_scales and field in (2, 3)) else 0 for field in range(6)] for li in range(chosen)]
        caches = [SimpleNamespace(**{k: Pointer(row[j]) for j, k in enumerate(('k', 'v', 'ks', 'vs'))})
                  for row in addresses]
        index_keys = [Pointer(row[4]) for row in addresses]; pools = [Pointer(row[5]) for row in addresses]
        # Cache storage order differs from layer order: original att_index must resolve it.
        state = SimpleNamespace(pos=firsts[s] if not mtp else 7, mtp_len=firsts[s] if mtp else 13,
            kc=list(reversed(caches)), ikc=list(reversed(index_keys)), pooled=list(reversed(pools)),
            att_index={l.index: layers-1-i for i, l in enumerate(layers_list)},
            mtp_kc=caches[0], mtp_ikc=index_keys[0], mtp_pooled=pools[0],
            image_positions=Pointer(0x400000000000+s*0x10000, (images[s], 3)) if images[s] else None,
            pos_dev=Pointer(0x500000000000+s*0x10000), rope_delta_dev=Pointer(0x600000000000+s*0x10000))
        segs.append((state, base, base+lengths[s])); base += lengths[s]
        loans = (Loan*(chosen*6))(*[Loan(p, 4096 if p else 0) for row in addresses for p in row])
        extra = (c.c_int64*3)(state.image_positions.data_ptr() if state.image_positions else state.pos_dev.data_ptr(),
                             state.rope_delta_dev.data_ptr(), images[s])
        segments[s] = Segment(firsts[s], lengths[s], span(loans), span(extra) if aux else Span())
        keep.extend((loans, extra))
    args = Args(1, c.sizeof(Args), n, chosen, 6, aux, 16, span(segments))
    snapshots = [bytes(args), bytes(segments)] + [bytes(a) for a in keep]
    t = original(weights, segs, mtp)
    expected_i = np.concatenate([t.posr.a.ravel(), t.sid.a.ravel(), t.first.a.ravel(), t.counts.a.ravel()])
    expected_p = t.ptrs.a.ravel()
    expected_x = t.vision_ptrs.a.ravel() if t.vision else np.empty((0,), np.int64)
    if t.index != {l.index: i for i, l in enumerate([weights.mtp.layer] if mtp else layers_list)}:
        raise RuntimeError('Original layer index differs')
    info = Info()
    if lib.lie_row_tables_layout(c.byref(args), c.byref(info), None):
        raise RuntimeError('Native valid original layout refused')
    want = (base, t.n, chosen, 6, aux, t.most, max(t.ends), 16,
            expected_i.nbytes, expected_p.nbytes, expected_x.nbytes, 0, base, 2*base, 2*base+n)
    if tuple(getattr(info, k) for k, _ in Info._fields_) != want:
        raise RuntimeError('Native/original geometry differs')
    ints = (c.c_int32*(expected_i.size+4))(); pointers = (c.c_int64*(expected_p.size+4))()
    extra = (c.c_int64*(expected_x.size+4))()
    c.memset(ints, 0xa5, c.sizeof(ints)); c.memset(pointers, 0x5a, c.sizeof(pointers)); c.memset(extra, 0x3c, c.sizeof(extra))
    if lib.lie_row_tables_pack(c.byref(args), span(ints), span(pointers), span(extra) if aux else Span(), c.byref(info), None):
        raise RuntimeError('Native valid original packing refused')
    payload = b''
    for got, expected, suffix in ((bytes(ints), expected_i, b'\xa5'*16),
                                  (bytes(pointers), expected_p, b'\x5a'*32),
                                  (bytes(extra), expected_x, b'\x3c'*32)):
        if got[:expected.nbytes] != expected.tobytes() or got[expected.nbytes:] != suffix:
            raise RuntimeError('Complete table bytes or preserved suffix differs')
        payload += expected.tobytes()
    if [bytes(args), bytes(segments)] + [bytes(a) for a in keep] != snapshots:
        raise RuntimeError('Packing mutated input metadata')
    return 3 if aux else 2, payload


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args(); root = Path(__file__).resolve().parents[2]
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    proof = dict(schema=1, original_pin=PIN, original_sha256={SOURCE: SHA}, started_ns=time.time_ns(),
        exit_code=1, errors=[], commands=[], cpu_metadata_only=True, gpu_inference=False,
        algorithmic_whole_path_parity_accepted=False, performance_acceptance=False)
    try:
        old = oracle(root); cases = []
        for mtp in (False, True):
            for lens, firsts in (([1], [0]), ([1], [131072]), ([3, 1, 5], [0, 8190, 128000]),
                               ([65, 2, 17, 1, 4], [8180, 32, 262000, 0, 1040000]),
                               ([3], [2147483644])):
                for vision in (False, True):
                    for moved in (0, 1):
                        for empty in (False, True):
                            images = [16 if vision and s%2 == 0 else 0 for s in range(len(lens))]
                            cases.append((12, firsts, lens, mtp, images, moved, empty))
        rng = random.Random(20261005)
        for _ in range(200):
            n = rng.randrange(1, 9); lens = [rng.randrange(1, 257) for _ in range(n)]
            firsts = [rng.randrange(1048576) for _ in range(n)]
            cases.append((rng.choice((1, 3, 12)), firsts, lens, bool(rng.randrange(2)),
                [rng.choice((0, 0, 32, 128)) for _ in range(n)], rng.randrange(2), bool(rng.randrange(2))))
        totals = []
        for name, compiler in (('gcc', 'gcc'), ('clang', 'clang')):
            library = out/(name+'-tables.so')
            argv = [compiler, '-std=c17', '-O2', '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-shared', '-fPIC',
                    '-I'+str(root/'include'), str(root/'src/row_tables.c'), '-o', str(library)]
            with (out/(name+'-build.stdout.log')).open('xb') as stdout, (out/(name+'-build.stderr.log')).open('xb') as stderr:
                result = subprocess.run(argv, stdout=stdout, stderr=stderr, env=dict(os.environ, LC_ALL='C'))
            proof['commands'].append(dict(variant=name, argv=argv, exit_code=result.returncode))
            if result.returncode:
                raise RuntimeError('Native compilation failed: '+name)
            lib = bindings(library); h = hashlib.sha256(); fields = size = 0
            for case in cases:
                count, payload = compare(lib, old, case); h.update(payload); fields += count; size += len(payload)
            proof.setdefault('completed_controls', {})[name] = dict(cases=len(cases), exact_fields=fields,
                exact_bytes=size, original_tables_sha256=h.hexdigest(), library_sha256=digest(library))
            totals.append((fields, size, h.hexdigest()))
        if len(set(totals)) != 1:
            raise RuntimeError('Compiler control inventories differ')
        oracle(root); proof['exit_code'] = 0
    except BaseException as error:
        proof['errors'].append(dict(type=type(error).__name__, message=str(error)))
    finally:
        proof['source_sha256'] = {p: digest(root/p) for p in ('include/lie/row_tables.h', 'src/row_tables.c',
            'tests/test_row_tables.c', 'tools/tensorfold-v061/check-attention-tables.py', 'CMakeLists.txt')}
        proof['ended_ns'] = time.time_ns()
        (out/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
