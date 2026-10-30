# SPDX-License-Identifier: MIT
"""Exercise the full saved-array protocol with visibly synthetic CPU data."""
import gzip
import importlib.util
import json
import struct
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
source = R / 'tools/qualification/review-output-q8-address.py'
spec = importlib.util.spec_from_file_location('output_protocol', source)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def factors(trial):
    if 36 <= trial < 39:
        return 1, trial - 35
    if trial >= 39:
        bank = (trial - 39) % 3
        return bank + 1, bank + 4
    return 1, 1


def main():
    arrays, witnesses = H / 'CPU-arrays.gz', H / 'CPU-witnesses.gz'
    assert not arrays.exists() and not witnesses.exists()
    with arrays.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=1, mtime=0) as stream:
        for trial, n in enumerate(reader.NUMERIC_ROWS + [2048] * 45):
            w, x = factors(trial)
            data = reader.CANARY * reader.G + struct.pack('<f', reader.K * w * x) * (n * reader.M) + reader.CANARY * reader.G
            stream.write(struct.pack('<4Q', trial, n, reader.M, len(data) // 4))
            for at in range(0, len(data), 16384):
                stream.write(data[at:at + 16384]); stream.write(data[at:at + 16384])
    with witnesses.open('xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=1, mtime=0) as stream:
        for trial, n in enumerate(reader.NUMERIC_ROWS + [2048] * 3):
            w, x = factors(trial)
            stream.write(struct.pack('<4Q', trial, n, reader.M, reader.K))
            stream.write((struct.pack('<e', 1.) + struct.pack('<b', w) * 32) * (4 * reader.K // 32))
            stream.write(struct.pack('<e', x) * (4 * reader.K))
            stream.write(struct.pack('<f', reader.K * w * x) * 32)
    with gzip.open(arrays, 'rb') as stream:
        hashes, bound = reader.arrays_check(stream)
    with gzip.open(witnesses, 'rb') as stream:
        oracle = reader.oracle_check(stream, bound)
    out = dict(passed=True, GPU_used=False, numerical_GPU_qualified=False, model_inference=False,
               CPU_synthetic_protocol_only=True, full_array_pairs=len(hashes), FP64=oracle)
    assert len(hashes) == 84 and oracle['records'] == 42 and oracle['FP64_samples'] == 1344
    (H / 'CPU-protocol-result.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
