# SPDX-License-Identifier: MIT
"""Collect completed R758 profile records; never launch or restart GPU work."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
PARENT = H.parent / 'r758-q8-cu-normal-model256k'
PLAN_SHA = 'bc04640a16b5dfe2f459dcd6041f6a5cbcf7b470197e78be0870f6e977e1acd2'
plan_bytes = (PARENT / 'window-plan.json').read_bytes()
assert hashlib.sha256(plan_bytes).hexdigest() == PLAN_SHA
p = json.loads(plan_bytes)
pair = json.loads((PARENT / 'profile-pair-live.json').read_bytes())
assert pair['plan_sha256'] == PLAN_SHA and pair['passed']
expected = pair['source_case_sha256']
remote = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + p['label']
source = r'''import hashlib,json
from pathlib import Path
r=Path(REMOTE)
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==PLAN_SHA
records=[]
for name,expected in EXPECTED.items():
 assert Path(name).name==name
 raw=(r/name).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==expected
 q=json.loads(raw)
 assert sum(q['prefill_durations_ns'].values())==q['prefill']['kernel_ns']
 assert set(q['prefill_counts'])==set(q['prefill_durations_ns'])
 selected=dict(case=q['case'],candidate=q['candidate'],actual_prefill_chunks=q['actual_prefill_chunks'],
  prefill_kernel_ns=q['prefill']['kernel_ns'],prefill_counts=q['prefill_counts'],
  prefill_durations_ns=q['prefill_durations_ns'])
 utf8=json.dumps(selected,sort_keys=True,indent=2)+'\n'
 records.append(dict(name=name,derived_name=name.removesuffix('-case-review.json')+'-prefill-map.json',
  source_sha256=expected,source_bytes=len(raw),
  derived_sha256=hashlib.sha256(utf8.encode()).hexdigest(),utf8=utf8))
print(json.dumps(dict(records=records,read_only=True,workload_started_or_restarted=False)))
'''.replace('REMOTE', repr(remote)).replace('PLAN_SHA', repr(PLAN_SHA)).replace('EXPECTED', repr(expected))
compile(source, 'read-only-remote-profile-extractor', 'exec')
result = subprocess.run(
    ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
     '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
    input=source, text=True, capture_output=True, timeout=45)
stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
if result.returncode:
    failed = dict(observed_at=stamp, actual_exit_code=result.returncode,
                  stdout=result.stdout, stderr=result.stderr, read_only=True)
    (H / ('collection-failure-' + str(datetime.datetime.now().timestamp()) + '.json')).write_text(
        json.dumps(failed, indent=2) + '\n')
    raise SystemExit(result.returncode)
out = json.loads(result.stdout)
assert out['read_only'] and not out['workload_started_or_restarted']
assert len(out['records']) == 2
for row in out['records']:
    assert row['source_sha256'] == expected[row['name']]
    assert hashlib.sha256(row['utf8'].encode()).hexdigest() == row['derived_sha256']
    with (H / row['derived_name']).open('x') as f:
        f.write(row['utf8'])
out.update(observed_at=stamp, actual_exit_code=result.returncode, stderr=result.stderr,
           schema='lie.current-prefill-profile-collection.v1', plan_sha256=PLAN_SHA,
           provisional_until_R758_final_review=True, model_throughput_measurement=False,
           collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
with (H / 'collection.json').open('x') as f:
    json.dump(out, f, indent=2)
    f.write('\n')
print(json.dumps(dict(passed=True, read_only=True,
                     source_hashes={r['name']: r['source_sha256'] for r in out['records']})))
