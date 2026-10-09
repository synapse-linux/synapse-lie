# SPDX-License-Identifier: MIT
"""Launch a serial-component State/logit comparison on dedicated .158."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import shlex
import subprocess

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--attempt',required=True,help='Unique attempt label, for example r2')
args=parser.parse_args()
if not re.fullmatch(r'r[1-9][0-9]*',args.attempt):
    parser.error('attempt must match r[1-9][0-9]*')
root=Path(__file__).resolve().parents[2]
controller=(Path(__file__).parent/'current-state-logits-controller.py').read_text()
payload={'attempt':args.attempt,
         'observer_c':(root/'tests/cuda_current_state_logits_capture.c').read_text(),
         'original_capture_py':(Path(__file__).parent/'capture-original-current-state-logits.py').read_text()}
output=root/'evidence'/('mlx-current-state-logits-8k-'+args.attempt)
output.mkdir(exist_ok=False)
command=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=10',
         '-o','ConnectionAttempts=1','paperboy@192.168.5.158',
         'python3 -B -u -c '+shlex.quote(controller)]
with (output/'controller.log').open('x') as log:
    process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,text=True)
    process.stdin.write(json.dumps(payload))
    process.stdin.close()
    for line in process.stdout:
        log.write(line)
        log.flush()
        print(line,end='',flush=True)
    status=process.wait()
(output/'transport-result.json').write_text(json.dumps({'exit_code':status,
    'controller_sha256':hashlib.sha256(controller.encode()).hexdigest()},indent=2)+'\n')
raise SystemExit(status)
