# SPDX-License-Identifier: MIT
"""Complete original/native GPU window-word comparison; no model/performance proof."""
import argparse
import ast
import ctypes as c
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import triton
import triton.language as tl

PIN = '17c73e189f5e6a5304cda7ea37f086f9c49b4788'
FORWARD = 'src/tensorfold/families/qwen4_exp/cuda/forward.py'
SHA = 'f0c89a55f101cac9491c2f948be701003e003e343642b70686f463d60639a28a'


class Span(c.Structure):
    _fields_ = [('data', c.c_void_p), ('bytes', c.c_uint64)]


class Launch(c.Structure):
    _fields_ = [('abi_version', c.c_uint32), ('struct_bytes', c.c_uint32), ('device', c.c_int32)] + [
        (name, c.c_uint32) for name in ('grid_x', 'grid_y', 'grid_z', 'threads')]


class Args(c.Structure):
    _fields_ = [(name, c.c_uint32) for name in ('abi_version', 'struct_bytes', 'layers', 'streams',
        'rows', 'max_rows', 'channels', 'taps', 'row_stride')] + [('layer_stride', c.c_uint64),
        ('launch', Launch), ('stream', c.c_void_p), ('buffers', Span * 4),
        ('window_loans', Span), ('kept', Span), ('starts', Span)]


def span(tensor):
    return Span(tensor.data_ptr(), tensor.numel() * tensor.element_size())


def raw(tensor):
    return tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def initial(shape, salt):
    count = int(np.prod(shape))
    # Integer fixture generation only. Reference arithmetic stays on the GPU.
    values = torch.arange(count, dtype=torch.int32, device='cuda')
    values = (values + salt) % 4096 + 0x3000
    values = values.to(torch.int16).view(torch.bfloat16)
    return values.reshape(shape)


def original(root):
    path = root / 'third_party/tensorfold-v061-path'
    manifest = json.loads((path / 'manifest.json').read_text())
    source = path / FORWARD
    if manifest['source_pin'] != PIN or manifest['files'][FORWARD] != SHA or hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise RuntimeError('Frozen complete original forward source differs')
    body = ast.parse(source.read_text()).body
    functions = [node for node in body if isinstance(node, ast.FunctionDef) and node.name in ('_shift_windows', 'shift_windows')]
    if [node.name for node in functions] != ['_shift_windows', 'shift_windows']:
        raise RuntimeError('Original complete window functions not found')
    namespace = {'__name__': 'frozen_original_window_shift', '__file__': str(source),
                 'torch': torch, 'triton': triton, 'tl': tl}
    # Both original function ASTs/decorators are unchanged; no numerical facade
    # replacement, rewritten reference kernel or CPU model arithmetic.
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['shift_windows']


def compare(out, native, reference, label):
    n, r = raw(native), raw(reference)
    if n != r:
        (out / (label + '-native.bin')).write_bytes(n)
        (out / (label + '-original.bin')).write_bytes(r)
        raise RuntimeError('Complete original/native field differs: ' + label)
    name=label+'-equal.bin.gz'
    with gzip.GzipFile(filename=str(out/name),mode='wb',compresslevel=1,mtime=0) as handle:
        handle.write(n)
    return {'bytes': len(n), 'sha256': hashlib.sha256(n).hexdigest(), 'archive':name,
            'archive_sha256':hashlib.sha256((out/name).read_bytes()).hexdigest()}


def run_case(out, library, reference, prepared, case_id, geometry):
    channels, width, taps, layers, streams, rows = geometry
    capacity = rows + 4
    lengths = [rows // streams + (i < rows % streams) for i in range(streams)]
    starts = np.array([0, *np.cumsum(lengths)], dtype=np.int32)
    policies = ([0] * streams, [min(1, length) for length in lengths],
                [max(0, length - 1) for length in lengths], lengths,
                [min(i%3,length) for i,length in enumerate(lengths)])
    source = initial((layers, capacity, width), case_id + 11)
    before = initial((streams, layers, taps, channels), case_id + 97)
    reference_old, native_old = before.clone(), before.clone()
    windows = (Span * (layers * streams))(*(span(native_old[si, li])
        for li in range(layers) for si in range(streams)))
    table = torch.tensor([windows[i].data for i in range(layers * streams)], dtype=torch.int64, device='cuda')
    device_starts = torch.from_numpy(starts).to('cuda')
    device_counts = torch.empty((streams,), dtype=torch.int32, device='cuda')
    guard = torch.zeros((1,), dtype=torch.int32, device='cuda')
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    source_data=raw(source);source_sha=hashlib.sha256(source_data).hexdigest()
    for label,data in (('projection',source_data),('initial-window',raw(before))):
        path=out/(str(case_id)+'-'+label+'.bin.gz')
        with gzip.GzipFile(filename=str(path),mode='wb',compresslevel=1,mtime=0) as handle:handle.write(data)
    del source_data
    table_bytes=raw(table)
    records = []
    # Warm original JIT/preparation outside capture; same full source function.
    with torch.cuda.stream(stream):
        for si in range(streams):
            reference(reference_old[si], source[:, starts[si]:starts[si+1]], 1, channels)
    stream.synchronize()
    for policy, counts in enumerate(policies):
        kept = np.array(counts, dtype=np.int32)
        args = Args(1, c.sizeof(Args), layers, streams, rows, capacity, channels, taps, width,
                    capacity * width, prepared, stream.cuda_stream,
                    (Span * 4)(span(source), span(table), span(device_counts), span(device_starts)),
                    Span(c.addressof(windows), c.sizeof(windows)),
                    Span(kept.ctypes.data, kept.nbytes), Span(starts.ctypes.data, starts.nbytes))
        for mode in ('ordinary', 'guard-zero', 'guard-one', 'graph-zero', 'graph-one'):
            suppressed = mode.endswith('one')
            with torch.cuda.stream(stream):
                native_old.copy_(before)
                reference_old.copy_(before)
                device_counts.copy_(torch.from_numpy(kept))
                guard.fill_(int(suppressed))
                if not suppressed:
                    for si in range(streams):
                        reference(reference_old[si], source[:, starts[si]:starts[si+1]], int(kept[si]), channels)
                if mode.startswith('graph'):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        code = library.lie_cuda_window_shift_guard_enqueue(c.byref(args), span(guard), None)
                        if code:
                            raise RuntimeError('Native captured enqueue refused: ' + str(code))
                    # Capture does not execute the kernel. Replay twice with a
                    # reset on the same stream, retaining every loan throughout.
                    for _ in range(2):
                        native_old.copy_(before)
                        graph.replay()
                else:
                    if mode == 'ordinary':
                        code = library.lie_cuda_window_shift_enqueue(c.byref(args), None)
                    else:
                        code = library.lie_cuda_window_shift_guard_enqueue(c.byref(args), span(guard), None)
                    if code:
                        raise RuntimeError('Native window enqueue refused: ' + str(code))
            stream.synchronize()
            name = str(case_id) + '-' + str(policy) + '-' + mode
            fields = {'window': compare(out, native_old, reference_old, name + '-window')}
            # Original/native share immutable projection/table/control operands;
            # each control verifies complete unchanged bytes against witnesses.
            fields['projection'] = {
                'bytes': source.numel() * 2, 'sha256': hashlib.sha256(raw(source)).hexdigest()}
            if fields['projection']['sha256'] != source_sha:
                raise RuntimeError('Window commit modified immutable projection')
            for label, tensor, expected in (('table', table, table_bytes), ('counts', device_counts, kept.tobytes()),
                                            ('starts', device_starts, starts.tobytes()),
                                            ('guard', guard, np.array([int(suppressed)], dtype=np.int32).tobytes())):
                data = raw(tensor)
                if data != expected:
                    raise RuntimeError('Window commit modified sealed control: ' + label)
                fields[label] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
            records.append({'name': name, 'mode': mode, 'kept': counts, 'fields': fields,
                            'exact_bytes': sum(item['bytes'] for item in fields.values())})
    archives={path.name:{'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
              for path in out.glob(str(case_id)+'-*.gz')}
    return {'case': case_id, 'geometry': list(geometry), 'controls': records,'archives':archives}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-root', type=Path, required=True)
    parser.add_argument('--native-library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    report = {'scope': 'Private original/native window copy/barrier GPU operator only; no model/performance acceptance',
              'original_pin': PIN, 'original_source_sha256': SHA, 'started_ns': time.time_ns(),
              'exit_code': 125, 'errors': [], 'cases': []}
    try:
        reference = original(args.original_root)
        library = c.CDLL(str(args.native_library.resolve()))
        library.lie_cuda_window_shift_prepare.argtypes = [c.POINTER(Launch), c.c_void_p]
        library.lie_cuda_window_shift_enqueue.argtypes = [c.POINTER(Args), c.c_void_p]
        library.lie_cuda_window_shift_guard_enqueue.argtypes = [c.POINTER(Args), Span, c.c_void_p]
        prepared = Launch()
        if library.lie_cuda_window_shift_prepare(c.byref(prepared), None):
            raise RuntimeError('Actual CUDA window launch preparation failed')
        geometries = []
        for channels, width, taps in ((5120, 8240, 3), (10240, 16480, 3), (10240, 10240, 9)):
            for layers, streams, rows in ((1, 1, 1), (2, 3, 33), (36, 3, 65), (2, 1, 2048)):
                geometries.append((channels, width, taps, layers, streams, rows))
        geometries += [(256, 512, taps, 2, 3, 33) for taps in (1, 2, 4, 7, 16, 31, 32)]
        for index, geometry in enumerate(geometries):
            result = run_case(args.output, library, reference, prepared, index, geometry)
            report['cases'].append(result)
            (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({'case': index, 'geometry': geometry, 'controls': len(result['controls'])}), flush=True)
        torch.cuda.synchronize()
        original(args.original_root)
        report['exit_code'] = 0
    except BaseException as error:
        report['errors'].append({'type': type(error).__name__, 'message': str(error)})
    report['case_count'] = len(report['cases'])
    report['control_count'] = sum(len(case['controls']) for case in report['cases'])
    report['exact_bytes'] = sum(control['exact_bytes'] for case in report['cases'] for control in case['controls'])
    report['ended_ns'] = time.time_ns()
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'exit_code': report['exit_code'], 'case_count': report['case_count'],
                      'control_count': report['control_count'], 'errors': report['errors']}), flush=True)
    raise SystemExit(report['exit_code'])


if __name__ == '__main__':
    main()
