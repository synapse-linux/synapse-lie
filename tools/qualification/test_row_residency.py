# SPDX-License-Identifier: MIT
"""CTest driver: actual byte forwarding and observer failures stay separate."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from row_residency_records import read_frames


def main():
    executable, mode = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix='lie-row-residency-') as directory:
        path = Path(directory) / 'records.bin'
        env = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1',
                   CUDA_VISIBLE_DEVICES='-1')
        if mode == 'disabled':
            env.pop('LIE_DIAG_ROW_SERVICE_EVENTS', None)
        else:
            env['LIE_DIAG_ROW_SERVICE_EVENTS'] = str(path)
        result = subprocess.run([executable, mode], env=env, capture_output=True, text=True, timeout=20)
        print(result.stdout, end='')
        print(result.stderr, end='', file=sys.stderr)
        assert result.returncode == 0, result.returncode
        logs = [json.loads(line) for line in result.stderr.splitlines() if line.startswith('{')]
        if mode in ('normal', 'known-masks'):
            assert len(logs) == 3 and all(x['valid'] for x in logs)
            frames = read_frames(path, offset=64, table_bytes=8192*320)
            assert len(frames) == 1
            frame = frames[0]
            assert frame['reads']['calls'] == frame['resident_after'] == 1024
            assert frame['pages_straddled'] > 0
            key = 'resident' if mode == 'normal' else 'absent'
            assert frame['by_residency'][key]['calls'] == 1024
        elif mode == 'disabled':
            assert not logs and not path.exists()
        else:
            assert not path.exists() and any(not x['valid'] for x in logs)


if __name__ == '__main__':
    main()
