# SPDX-License-Identifier: MIT
"""GPU-only diagnostic byte validator positives, boundary corruptions and OR retention."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--library', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
library = c.CDLL(str(a.library.resolve()))
fn = library.lie_probe_compare_bytes
fn.argtypes = [c.c_void_p, c.c_void_p, c.c_uint64, c.c_void_p, c.c_void_p]
fn.restype = c.c_int
stream = torch.cuda.Stream()
checks = []
with torch.no_grad(), torch.cuda.stream(stream):
    for size in (1, 31, 32, 255, 256, 257, 65535, 65536, 65537, 1048579, 2097159):
        source = torch.arange(size, dtype=torch.int32, device='cuda').to(torch.uint8)
        peer = source.clone()
        status = torch.zeros((1,), dtype=torch.int32, device='cuda')
        def check(expected):
            code = fn(source.data_ptr(), peer.data_ptr(), size, status.data_ptr(), stream.cuda_stream)
            if code:
                raise RuntimeError('Actual validator enqueue failed: ' + str(code))
            stream.synchronize()
            if int(status.cpu()[0]) != expected:
                raise RuntimeError('Complete byte validator result differs')
        check(0)
        checks.append({'bytes': size, 'corruption': None, 'actual_status': 0})
        for index in sorted({0, min(255, size-1), min(256, size-1), min(65536, size-1), size-1}):
            peer[index].bitwise_xor_(1)
            status.zero_()
            check(1)
            checks.append({'bytes': size, 'corruption': index, 'actual_status': 1})
            peer[index].bitwise_xor_(1)
            # Equality after a preceding mismatch must preserve the OR status.
            check(1)
            status.zero_()
            check(0)
    for bad in (None, 1, 2):
        if fn(source.data_ptr(), peer.data_ptr(), size, status.data_ptr(), bad) != 1:
            raise RuntimeError('Invalid stream admission differs')
    if fn(source.data_ptr(), peer.data_ptr(), 0, status.data_ptr(), stream.cuda_stream) != 1:
        raise RuntimeError('Empty byte range admitted')
torch.cuda.synchronize()
record = {'scope': __doc__, 'exit_code': 0, 'checks': checks,
          'boundary_corruptions': sum(x['corruption'] is not None for x in checks),
          'or_retention_verified': True, 'invalid_admissions_refused': 4,
          'complete_model_qualified': False, 'performance_accepted': False,
          'validator_sha256': hashlib.sha256(a.library.read_bytes()).hexdigest()}
a.output.write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record), flush=True)
