# SPDX-License-Identifier: MIT
"""Exact CPU replay of the frozen remote reviewer after complete collection."""
import hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
ROOT=H.parents[2]

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
want=(H/'window-plan.sha256').read_text().strip();assert sha(H/'window-plan.json')==want
p=json.loads((H/'window-plan.json').read_text());r=H/p['label']
v=json.loads((H/'verification.json').read_text());assert v['passed'] and v['external_passed']
assert sha(r/'plan.json')==want
assert sha(r/'strong-closure.json')==v['strong_sha256'] and sha(r/'release.json')==v['release_sha256']
assert sha(r/'review.py')==p['staged_sha256']['review.py']
strong=json.loads((r/'strong-closure.json').read_text())
release=json.loads((r/'release.json').read_text())
assert strong['passed'] and release['passed']
assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0) for i,c in enumerate(p['cases'])]
assert strong['independent_review_exit_code']==0
assert release['strong_closure_sha256']==sha(r/'strong-closure.json')
assert release['future_grant'] is False and release['lease_policy']==p['lease_policy']
logical_root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
binaries={n:ROOT/p['local_inputs'][n] for n in ['qwen-control','qwen-candidate']}

def inventory():
 for name,digest in strong['artifact_hashes'].items():
  assert sha(binaries.get(name,r/name))==digest,name

class ReadOnlyMappedPath(type(Path())):
 def physical(self):
  value=Path(str(self))
  if value.is_relative_to(logical_root):
   relative=value.relative_to(logical_root)
   return binaries.get(str(relative),r/relative)
  return value
 def open(self,mode='r',*args,**kwargs):
  if mode not in ('r','rb','rt'):raise ValueError('Replay inputs are read-only')
  return self.physical().open(mode,*args,**kwargs)
 def exists(self,*args,**kwargs):return self.physical().exists(*args,**kwargs)
 def rglob(self,pattern,*args,**kwargs):
  for file in self.physical().rglob(pattern,*args,**kwargs):
   yield ReadOnlyMappedPath(logical_root/file.relative_to(r))

inventory()
spec=importlib.util.spec_from_file_location('frozen_review',r/'review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.Path=ReadOnlyMappedPath
m.W.Path=ReadOnlyMappedPath
m.P.Path=ReadOnlyMappedPath
x=dict(passed=False,plan_sha256=want);x.update(m.check(ReadOnlyMappedPath(logical_root),want))
saved=json.loads((r/'independent-review.json').read_text())
# The actual remote CLI serializes JSON, which makes integer shape-map keys
# strings. Compare that same representation, preserving every value and order.
assert json.loads(json.dumps(x))==saved
inventory()
for i,c in enumerate(p['cases']):
 assert json.loads((r/(str(i)+'-'+c+'-exit.json')).read_text())['independent_case_review_exit']==0
journal=[json.loads(line) for line in (r/'keeper-progress.jsonl').read_text().splitlines()]
complete=[line for line in journal if line['event']=='window_complete']
assert len(complete)==1 and complete[0]['passed'] is True and complete[0]['error'] is None
assert [line['index'] for line in journal if line['event']=='case_complete']==list(range(len(p['cases'])))
result=dict(passed=True,saved_review_exactly_reproduced=True,frozen_reviewer_changed=False,plan_sha256=want,strong_sha256=v['strong_sha256'],reviewer_sha256=sha(r/'review.py'),actual_CPU_replay=True,new_GPU_work=False,
 read_only_path_mapping='Remote logical names map only to hash-verified collected files and pinned local binaries; no frozen assertions or artifact bytes changed',
 artifact_hashes_verified=len(strong['artifact_hashes']),saved_artifact_hashes_reverified_after_replay=True,final_progress_journal_verified=True,
 comparison_representation='Exact JSON roundtrip used by the frozen remote CLI; integer object keys become strings; no values removed or rounded')
with (H/'independent-exact-CPU-replay.json').open('x') as output:output.write(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
