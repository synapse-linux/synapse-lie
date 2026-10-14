# SPDX-License-Identifier: MIT
"""Freeze the unchanged original five-mode private check and compiler artifacts."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
for key in ('original-root', 'output'):
    p.add_argument('--' + key, type=Path, required=True)
a = p.parse_args()
a.output.mkdir(exist_ok=False)
sys.path.insert(0, str(a.original_root / 'third_party/tensorfold-v061-path/src'))
import torch
import triton
from tensorfold.families.qwen4_exp.cuda import hc_check, hc_fused

stream = torch.cuda.Stream()
device = torch.device('cuda', 0)
record = {'scope': 'Unchanged-original private five-mode byte oracle only; no model forward or performance measurement',
          'seed': 1927, 'rows': 7, 'dims': 2560, 'streams': 4, 'slots': 9, 'parts': 3,
          'fixture_manifest': {}, 'compiler_manifest': {}, 'modes': [], 'errors': [], 'exit_code': 125}

def save():
    (a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')

def raw(t):
    return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()

def witness(name, tensor):
    data = raw(tensor)
    path = a.output / name
    if path.exists() and path.read_bytes() != data:
        raise RuntimeError('Private original input changed between modes: ' + name)
    if not path.exists():
        path.write_bytes(data)
    record['fixture_manifest'][name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                                       'dtype': str(tensor.dtype), 'shape': list(tensor.shape)}

def candidate(h, pss, scale, normed, xs, streams, eps, mode, branch, inject, y, wts):
    if mode != len(record['modes']):
        raise RuntimeError('Original private mode order changed')
    for name, tensor in (('source', h), ('scale', scale), ('inject', inject),
                         ('partial' if mode in (3, 4) else 'branch', branch), ('y', y), ('wts', wts)):
        witness('input-' + name + '.bin', tensor)
    replay = (h.clone(), torch.empty_like(pss), torch.empty_like(normed), torch.empty_like(xs))
    # The candidate called by the untouched _check is the untouched original.
    hc_fused.write_norm(h, pss, scale, normed, xs, streams, eps, mode, branch, inject, y, wts)
    for name, tensor in zip(('h', 'pss', 'normed', 'sums'), (h, pss, normed, xs)):
        witness('mode-' + str(mode) + '-original-' + name + '.bin', tensor)
    rows, wide = h.shape
    dims = wide // streams
    # Independent diagnostic replay provides the exact compiler artifact;
    # it does not alter the original self-check's inputs or execution.
    kernel = hc_fused._write_norm[(rows,)](
        replay[0], replay[1], scale, replay[2], replay[3], branch, inject, y, wts,
        rows * dims, eps, D=dims, S=streams, MODE=mode, SLOTS=wts.shape[1],
        WORLD=branch.shape[0] if mode in (3, 4) else 1,
        PAD=triton.next_power_of_2(dims), num_warps=4)
    stream.synchronize()
    equal = all(raw(left) == raw(right) for left, right in zip((h, pss, normed, xs), replay))
    row = {'mode': mode, 'replay_exact': equal, 'compiler': {}}
    for kind in ('ptx', 'cubin', 'ttgir'):
        data = kernel.asm[kind]
        data = data if isinstance(data, bytes) else str(data).encode()
        name = 'mode-' + str(mode) + '-original.' + kind
        (a.output / name).write_bytes(data)
        item = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        record['compiler_manifest'][name] = item
        row['compiler'][kind] = item
    command = ['/usr/local/cuda/bin/cuobjdump', '--dump-sass',
               str(a.output / ('mode-' + str(mode) + '-original.cubin'))]
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise RuntimeError('Original SASS inspection failed: ' + str(result.returncode))
    name = 'mode-' + str(mode) + '-original.sass'
    (a.output / name).write_bytes(result.stdout)
    record['compiler_manifest'][name] = {'bytes': len(result.stdout),
                                         'sha256': hashlib.sha256(result.stdout).hexdigest()}
    record['modes'].append(row)
    save()
    if not equal:
        raise RuntimeError('Original compiled replay differs from original entry')

try:
    with torch.no_grad(), torch.cuda.stream(stream):
        record['original_unchanged_selfcheck_passed'] = hc_check._check(candidate, device)
    stream.synchronize()
    if not record['original_unchanged_selfcheck_passed'] or len(record['modes']) != 5:
        raise RuntimeError('Unchanged original private check failed')
    if len(record['fixture_manifest']) != 27 or len(record['compiler_manifest']) != 20:
        raise RuntimeError('Original input/output/compiler coverage differs')
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    save()
print(json.dumps({k: v for k, v in record.items() if k not in ('fixture_manifest', 'compiler_manifest')}), flush=True)
raise SystemExit(record['exit_code'])
