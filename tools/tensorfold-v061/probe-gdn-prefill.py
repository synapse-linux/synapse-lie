# SPDX-License-Identifier: MIT
"""Unchanged original front/prefill/back oracle for the selected C17 GDN path."""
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
from tensorfold.families.qwen4_exp.cuda import gdn_io

stream = torch.cuda.Stream()
gen = torch.Generator(device='cpu').manual_seed(573811)
sms = torch.cuda.get_device_properties(0).multi_processor_count
record = {'scope': 'Original front/prefill/back GPU operator witnesses, not complete model or performance',
          'cases': [], 'fixture_manifest': {}, 'errors': [], 'exit_code': 125, 'multiprocessors': sms}


def raw(t):
    return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def rand(shape, dtype, scale=.05, center=0):
    return (torch.randn(shape, generator=gen) * scale + center).to(dtype).cuda()


def witness(name, data):
    (a.output / name).write_bytes(data)
    record['fixture_manifest'][name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def save():
    (a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')


try:
    for name, ext in (('gdn', gdn._ext()), ('io', gdn_io._ext())):
        path = Path(ext.__file__)
        flags = (path.parent / 'build.ninja').read_bytes()
        if b'--fmad=false' not in flags or b'compute_121' not in flags:
            raise RuntimeError('Original build flags differ')
        record.setdefault('compiler', {})[name] = {'extension_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                                  'ninja_sha256': hashlib.sha256(flags).hexdigest()}
        witness('original-' + name + '-build.ninja', flags)
    with torch.no_grad(), torch.cuda.stream(stream):
        for nv in (24, 48):
            nk, channels = nv // 3, (2 * (nv // 3) + nv) * 128
            pw = channels + nv * 128 + 2 * nv
            for rows in (1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2048):
                index = len(record['cases'])
                eps = 1e-6 if rows % 2 else 1e-5
                eps = struct.unpack('<f', struct.pack('<f', eps))[0]
                inputs = [rand((rows, pw), torch.bfloat16), rand((3, channels), torch.bfloat16),
                          rand((channels, 4), torch.bfloat16), rand((nv, 128, 128), torch.float32, .02),
                          rand((nv,), torch.float32), rand((nv,), torch.float32),
                          rand((128,), torch.bfloat16, .02, 1)]
                projection, conv, weight, state, alog, bias, norm = inputs
                table = torch.tensor([conv.data_ptr()], dtype=torch.int64, device='cuda')
                sid = torch.zeros((rows,), dtype=torch.int32, device='cuda')
                windows = torch.arange(rows, dtype=torch.int32, device='cuda')[:, None] + torch.arange(4, dtype=torch.int32, device='cuda')[None, :]
                q, k, v, g, beta = gdn_io.front(projection, table, sid, windows, weight, alog, bias, nk)
                final = torch.empty_like(state)
                y = gdn.chain(q, k, v, g, beta, state, final)
                output = torch.empty((rows, nv * 128), dtype=torch.bfloat16, device='cuda')
                sums = torch.empty((rows, nv * 4), dtype=torch.float32, device='cuda')
                gdn_io.back(y, projection, norm, eps, output, sums)
                tail = torch.cat((conv, projection[:, :channels]))[-3:].contiguous()
                stream.synchronize()
                expected = inputs + [output, sums, final, tail, q, k, v, g, beta, y]
                values = [raw(t) for t in expected]
                epsilon_bits, = struct.unpack('<I', struct.pack('<f', eps))
                header = [1, rows, nk, nv, epsilon_bits, sms]
                packet = b'LIEGPF1\0' + struct.pack('<6I', *header)
                for i, data in enumerate(values):
                    initial = data if i < 7 else bytes([0xa5]) * len(data)
                    packet += struct.pack('<Q', len(data)) + initial
                    if i >= 7:
                        packet += data
                witness(f'case-{index:03}.bin', packet)
                numerical = b''.join(values[7:])
                witness(f'case-{index:03}-original.bin', numerical)
                record['cases'].append({'index': index, 'params': header, 'rows': rows, 'nk': nk, 'nv': nv,
                                        'expected_bytes': len(numerical), 'sha256': hashlib.sha256(numerical).hexdigest(),
                                        'value_rows': 128 if nv >= sms else 64})
                save()
    assert len(record['cases']) == 24
    witness('suite.txt', b'24\n')
    record.update(case_count=24, original_source_unmodified=True, complete_model_qualified=False, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    save()
print(json.dumps({k: v for k, v in record.items() if k not in ('cases', 'fixture_manifest')}), flush=True)
raise SystemExit(record['exit_code'])
