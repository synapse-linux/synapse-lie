# SPDX-License-Identifier: MIT
"""Read the actual unscored thinking/MTP/cache proof; never issue a model call."""
import hashlib
import json
from pathlib import Path
import subprocess

HOME = Path(__file__).resolve().parent
PIN = '4436fba3ecb3adbca40b122160117146f67443da83c6fa5de2550d0164c43f8b'
assert hashlib.sha256((HOME / 'window-plan.json').read_bytes()).hexdigest() == PIN
SOURCE = r'''
import datetime,hashlib,json
from pathlib import Path
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-thinking-mtp-20261108-r895')
def read(name):
 p=base/name
 assert p.is_file()and not p.is_symlink()and p.stat().st_size<200000
 raw=p.read_bytes()
 return json.loads(raw),hashlib.sha256(raw).hexdigest()
plan,plan_sha=read('plan.json')
assert plan_sha=='4436fba3ecb3adbca40b122160117146f67443da83c6fa5de2550d0164c43f8b'
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot_id']
proof,proof_sha=read('q2/admission-proof.json')
assert set(proof)=={'passed','MTP_capability','actual_MTP_drafts','thinking_enabled',
 'actual_reasoning_tokens','quality_gate','unscored_prefix_requests',
 'actual_cached_tokens','exact_internal_KV_only_branch_capture_claimed'}
assert all(proof[k]is True for k in ('passed','MTP_capability','actual_MTP_drafts',
 'thinking_enabled','actual_reasoning_tokens'))
assert proof['quality_gate']is False and proof['unscored_prefix_requests']==3
assert type(proof['actual_cached_tokens'])is int and proof['actual_cached_tokens']>0
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 plan_sha256=plan_sha,proof_sha256=proof_sha,proof=proof,read_only=True,
 raw_private_text_exported=False,new_model_request=False,new_GPU_work=False,future_grant=False)))
'''
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=SOURCE.encode(), capture_output=True, timeout=45)
record = dict(actual_exit_code=result.returncode,
              reader_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              sent_source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),
              stderr=result.stderr.decode(errors='replace'))
if result.returncode == 0:
    record['observation'] = json.loads(result.stdout)
with (HOME / 'actual-thinking-probe-read.json').open('x') as target:
    json.dump(record, target, indent=2)
    target.write('\n')
print(json.dumps(dict(actual_exit_code=result.returncode, record='actual-thinking-probe-read.json')))
raise SystemExit(result.returncode)
