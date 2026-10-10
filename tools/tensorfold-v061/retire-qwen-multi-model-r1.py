# SPDX-License-Identifier: MIT
"""Interrupt only the verified R1 controller; its frozen runner drains its own job."""
import json
import os
from pathlib import Path
import signal
import subprocess

ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
OUT = ROOT/'evidence/native-qwen-multi-graph-model-r1'
CAP = ROOT/'capsules/d9dd12da553ea6cb'
assert os.uname().machine == 'aarch64'
result = json.loads((OUT/'result.json').read_text())
assert result.get('ended_ns') is None and result['capsule'] == str(CAP)
assert result['supervisor']['pid'] == 424923 and result['supervisor']['start_ticks'] == 92325427
assert [(x['name'], x['exit_code']) for x in result['arms']] == [
    ('observer-build', 0), ('native', 0), ('original-v061', None)]
pid = result['supervisor']['pid']
handle = os.pidfd_open(pid)
try:
    stat = (Path('/proc')/str(pid)/'stat').read_text()
    assert int(stat[stat.rfind(')')+2:].split()[19]) == 92325427
    argv = (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')[:-1]
    assert argv == [b'python3', b'-B', str(CAP/'tools/tensorfold-v061/run-qwen-multi-graph-model.py').encode(),
                    b'--capsule', b'd9dd12da553ea6cb', b'--attempt', b'native-qwen-multi-graph-model-r1']
    start = json.loads((OUT/'original-v061/start.json').read_text())
    cid = start['container']
    assert len(cid) == 64 and all(x in '0123456789abcdef' for x in cid)
    container = json.loads(subprocess.check_output(['docker', 'inspect', cid], timeout=10))[0]
    assert container['Id'] == cid and container['Config']['Labels']['org.synapse.lie.job'] == str(OUT/'original-v061')
    assert container['State']['Running'] and container['State']['Pid'] == start['child']['pid']
    signal.pidfd_send_signal(handle, signal.SIGTERM)
    print(json.dumps(dict(scope=__doc__, exit_code=0, signal='SIGTERM',
                         verified_supervisor=result['supervisor'], container=cid,
                         request_sent=True, retirement_verified=False)))
finally:
    os.close(handle)
