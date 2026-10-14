#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only two-scan retirement check for the SP13 owned .158 window."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
model = Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf')
job = root / 'evidence/qwen38-ds4-hc-score-20261014-r46/window'
record = json.loads((job / 'result.json').read_text())
assert record['exit_code'] == record['container_exit_code']
assert record['container_removed'] and not record['errors']
assert (record['lease']['device'], record['lease']['inode']) == (66306, 35395086)

def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return int(fields[19]), int(fields[2]), fields[0]
    except (FileNotFoundError, ProcessLookupError):
        return None

scans = []
for _ in range(2):
    fd = (root / 'coordination/gpu.lock').open('r+b')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(fd, fcntl.LOCK_UN)
    fd.close()
    live = []
    for proc in record['owned_processes']:
        now = identity(proc['pid'])
        if now and now[0] == proc['start_ticks']:
            live.append((proc['pid'], proc['start_ticks'], now[2]))
    containers = subprocess.check_output(['docker', 'ps', '-aq', '--no-trunc', '--filter',
        'label=org.synapse.lie.job'], text=True, timeout=10).split()
    owned_containers = [record['container']] if record['container'] in containers else []
    clients = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
        '--format=csv,noheader'], text=True, timeout=10).strip().splitlines()
    stat = model.stat()
    scan = {'owned_live': live, 'owned_containers': owned_containers,
            'compute_clients': clients,
            'model_stat_dev_ino_size': [stat.st_dev, stat.st_ino, stat.st_size],
            'lease_available': True}
    assert not live and not owned_containers and not clients, scan
    assert scan['model_stat_dev_ino_size'] == [66306, 34742053, 147207127040], scan
    scans.append(scan)
    time.sleep(0.3)
(job / 'postflight.json').write_text(json.dumps({'scans': scans, 'released': True}, indent=2) + '\n')
print(job / 'postflight.json')
