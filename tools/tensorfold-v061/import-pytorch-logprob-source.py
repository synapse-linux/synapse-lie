# SPDX-License-Identifier: MIT
"""Retain official numerical sources at the installed-reference Torch pin.

Source-only network import. No model, SDK build, GPU, install or runtime use.
Never overwrite another capsule or an already retained file.
"""
import datetime
import hashlib
import json
import urllib.request
from pathlib import Path

PIN = '9186a08b2c12b534aa935ca92e3f94834939c06a'
FILES = ('LICENSE',
         'aten/src/ATen/native/TensorCompare.cpp',
         'aten/src/ATen/native/cuda/Indexing.cu',
         'aten/src/ATen/native/cuda/CompareKernels.cu',
         'aten/src/ATen/native/cuda/CompareEQKernel.cu',
         'aten/src/ATen/native/cuda/TensorCompare.cu',
         'aten/src/ATen/native/cuda/BinaryBitwiseOpsKernels.cu',
         'aten/src/ATen/native/cuda/BinaryShiftOpsKernels.cu',
         'aten/src/ATen/native/cuda/UnaryOpsKernel.cu',
         'aten/src/ATen/native/cuda/RangeFactories.cu')


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / 'third_party/pytorch-9186a08b2c-logprobs'
    output.mkdir(exist_ok=False)
    record = {'schema': 1, 'upstream': 'pytorch/pytorch', 'commit': PIN,
              'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'scope': 'Official raw-logprob operator source; no compiled runtime dependency',
              'files': {}, 'complete': False, 'errors': []}
    manifest = output / 'source.json'
    try:
        for name in FILES:
            url = 'https://raw.githubusercontent.com/pytorch/pytorch/' + PIN + '/' + name
            request = urllib.request.Request(url, headers={'User-Agent': 'Synapse-LIE-source-import'})
            with urllib.request.urlopen(request, timeout=40) as response:
                data = response.read(2097153)
                if response.status != 200 or len(data) > 2097152:
                    raise ValueError('Invalid or oversized official source: ' + url)
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            record['files'][name] = {'url': url, 'bytes': len(data),
                                     'sha256': hashlib.sha256(data).hexdigest()}
            manifest.write_text(json.dumps(record, indent=2) + '\n')
        record['complete'] = True
    except Exception as error:
        record['errors'].append({'type': type(error).__name__, 'message': str(error)})
        raise
    finally:
        manifest.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'manifest': str(manifest), 'files': len(record['files']),
                      'source_only': True, 'compiled': False, 'gpu_run': False}))


if __name__ == '__main__':
    main()
