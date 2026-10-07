# SPDX-License-Identifier: MIT
"""Retain the official original vectorized first-dimension gather source.

Source-only fixed-pin import; no GPU, SDK, dependency installation or model.
Existing frozen capsules are never overwritten or reused as fetched artifacts.
"""
import datetime
import hashlib
import json
from pathlib import Path
import urllib.request

PIN = '9186a08b2c12b534aa935ca92e3f94834939c06a'
FILES = ('LICENSE', 'aten/src/ATen/native/cuda/IndexKernelUtils.cu')


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / 'third_party/pytorch-9186a08b2c-index-gather'
    output.mkdir(exist_ok=False)
    record = {'schema': 1, 'upstream': 'pytorch/pytorch', 'commit': PIN,
              'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'scope': 'Official vectorized gather source; no compiled runtime dependency',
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
