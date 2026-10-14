# SPDX-License-Identifier: MIT
"""Equal-byte original/native CUDA operator checks, without model inference.

CPU tensors only initialize fixtures and serialize completed GPU outputs. The
reference arithmetic is the installed original Torch CUDA implementation. This
is neither a neural CPU forward nor a model/performance acceptance campaign.
"""
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def fixture(family, rows, columns, pattern, seed):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    dtype = (torch.bfloat16, torch.float64, torch.int64, torch.float32,
             torch.float32, torch.float64)[family]
    if dtype == torch.int64:
        data = torch.randint(-100000, 100000, (rows, columns), generator=generator)
        if pattern == 'overflow':
            data[:, ::2] = (1 << 62) - 3
            data[:, 1::2] = -(1 << 62) + 5
        return data
    data = torch.randn((rows, columns), dtype=torch.float64,
                       generator=generator).to(dtype)
    if pattern == 'ties':
        data = (torch.arange(rows * columns).reshape(rows, columns) % 7).to(dtype)
    elif pattern == 'edge':
        data[0, :] = -float('inf')
        if rows > 1:
            data[1, :] = float('inf')
        if rows > 2:
            data[2, :] = float('nan')
        if rows > 3:
            data[3, :] = -0.0
            data[3, 1::2] = 0.0
        if rows > 4:
            for column in (0, 31, 32, 127, 128, columns // 2, columns - 1):
                if column < columns:
                    data[4, column] = float('nan')
        if rows > 5:
            data[5, columns // 2] = float('inf')
    return data


def raw(tensor):
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.view(torch.int16)
    return tensor.numpy().tobytes()


def reference(family, cpu, k, largest, sorted_result):
    gpu = cpu.cuda()
    if family == 0:
        result = {'indices': torch.argmax(gpu, dim=-1)}
    elif family == 1:
        values, indices = gpu.max(dim=-1)
        result = {'values': values, 'indices': indices}
    elif family == 2:
        result = {'values': gpu.sum(dim=-1)}
    elif family == 3:
        values, indices = gpu.max(dim=-1)
        result = {'values': values, 'indices': indices,
                  'lse': torch.logsumexp(gpu, dim=-1)}
    else:
        values, indices = torch.topk(gpu, k, dim=-1, largest=bool(largest),
                                    sorted=bool(sorted_result))
        result = {'values': values, 'indices': indices}
    torch.cuda.synchronize()
    return {name: raw(value) for name, value in result.items()}


def cases():
    for family in range(3):
        for rows, columns in ((1, 2), (7, 33), (7, 128), (7, 129),
                              (35, 79591), (35, 248320)):
            yield family, rows, columns, 0, 1, 0, 0, 'random'
        if family > 0:
            for rows in (1, 2, 4, 7, 8, 65535):
                yield family, rows, 1, 0, 1, 0, 0, 'random'
        yield family, 7, 1025, 0, 1, 0, 0, 'overflow' if family == 2 else 'edge'
    for rows, columns in ((1, 2), (7, 33), (7, 128), (7, 129),
                          (7, 79591), (7, 248320)):
        yield 3, rows, columns, 0, 1, 0, 0, 'random'
    yield 3, 7, 1025, 0, 1, 0, 0, 'edge'
    for family in (4, 5):
        for rows, columns, k in ((1, 33, 7), (7, 129, 9), (35, 8001, 80),
                                 (35, 79591, 128), (35, 248320, 1024),
                                 (21, 10000, 1024), (81, 5000, 1024),
                                 (200, 3000, 1024), (800, 800, 257),
                                 (4001, 400, 129)):
            yield family, rows, columns, k, 1, 0, 0, 'random'
        for rows, columns, k in ((1, 79591, 129), (3, 1025, 1024),
                                 (35, 248320, 1024), (3, 79591, 1025),
                                 (2, 79591, 2049), (1, 79591, 4096)):
            yield family, rows, columns, k, 1, 1, 0, 'random'
        for largest in (0, 1):
            for pattern in ('ties', 'edge'):
                yield family, 7, 1025, 129, largest, 1, 0, pattern
        yield family, 35, 79591, 128, 0, 0, 0, 'random'
    for family in range(6):
        yield family, 7, 1025, 129 if family >= 4 else 0, 1, 0, 1, 'random'


def compare(expected, actual, width):
    if len(expected) != len(actual):
        return {'equal': False, 'expected_bytes': len(expected), 'actual_bytes': len(actual)}
    dtype = np.dtype('<u' + str(width))
    want, got = np.frombuffer(expected, dtype=dtype), np.frombuffer(actual, dtype=dtype)
    differing = np.flatnonzero(want != got)
    return {'equal': len(differing) == 0, 'elements': len(want),
            'different_elements': len(differing),
            'first_differences': [{'element': int(i), 'original_bits': hex(int(want[i])),
                                  'native_bits': hex(int(got[i]))} for i in differing[:8]],
            'original_sha256': hashlib.sha256(expected).hexdigest(),
            'native_sha256': hashlib.sha256(actual).hexdigest()}


def main():
    if len(sys.argv) != 3:
        raise SystemExit('Usage: cuda-sampling-qualify.py EXECUTABLE EVIDENCE_DIRECTORY')
    executable, output = Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2])
    output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    if torch.__version__ != '2.13.0a0+9186a08b2c.nv26.7.59513937':
        raise RuntimeError('Original installed Torch version differs')
    report = {'scope': 'equal-input original/native CUDA operators; no neural model forward or performance',
              'torch_version': torch.__version__, 'torch_git': torch.version.git_version,
              'cuda_version': torch.version.cuda, 'device': torch.cuda.get_device_name(0),
              'binary_sha256': digest(executable), 'cases': [],
              'model_forward': False, 'performance_accepted': False, 'algorithm_accepted': False}
    path = output / 'report.json'
    def save():
        path.write_text(json.dumps(report, indent=2) + '\n')
    save()
    for number, case in enumerate(cases()):
        family, rows, columns, k, largest, sorted_result, guard, pattern = case
        name = f'{number:03d}-f{family}-{rows}x{columns}-k{k}-l{largest}-s{sorted_result}-g{guard}-{pattern}'
        entry = {'name': name, 'family': family, 'rows': rows, 'columns': columns,
                 'k': k, 'largest': largest, 'sorted': sorted_result, 'guard': guard,
                 'pattern': pattern, 'seed': 77109 + number, 'passed': False}
        report['cases'].append(entry)
        directory = output / name
        directory.mkdir()
        try:
            cpu = fixture(family, rows, columns, pattern, entry['seed'])
            input_path = directory / 'input.bin'
            input_path.write_bytes(raw(cpu))
            entry['input_bytes'] = input_path.stat().st_size
            entry['input_sha256'] = digest(input_path)
            if not guard:
                expected = reference(family, cpu, k, largest, sorted_result)
            else:
                count = rows * k if family >= 4 else rows
                expected = {}
                if family != 0:
                    expected['values'] = b'\xa5' * count * (8 if family in (1, 2, 5) else 4)
                if family != 2:
                    expected['indices'] = b'\xa5' * count * 8
                if family == 3:
                    expected['lse'] = b'\xa5' * rows * 4
            expected['guard'] = struct.pack('<I', guard)
            for key, value in expected.items():
                (directory / ('original.' + key)).write_bytes(value)
            argv = [str(executable), *map(str, case[:7]), str(input_path), str(directory / 'native')]
            run = subprocess.run(argv, capture_output=True, timeout=90)
            entry.update(argv=argv, native_exit=run.returncode)
            (directory / 'native.stdout').write_bytes(run.stdout)
            (directory / 'native.stderr').write_bytes(run.stderr)
            if run.returncode:
                raise RuntimeError('Native check failed with exit ' + str(run.returncode))
            entry['native'] = json.loads(run.stdout)
            checks = {}
            for key, value in expected.items():
                width = 8 if key == 'indices' or (key == 'values' and family in (1, 2, 5)) else 4
                checks[key] = compare(value, (directory / ('native.' + key)).read_bytes(), width)
            entry.update(checks=checks, passed=all(check['equal'] for check in checks.values()))
        except Exception as error:
            entry['error'] = {'type': type(error).__name__, 'message': str(error)}
        save()
        print(json.dumps({'case': name, 'passed': entry['passed'],
                          'native_exit': entry.get('native_exit'), 'error': entry.get('error')}), flush=True)
    report.update(total=len(report['cases']), passed=sum(case['passed'] for case in report['cases']),
                  failed=sum(not case['passed'] for case in report['cases']))
    save()
    return 0 if not report['failed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
