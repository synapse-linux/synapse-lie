# SPDX-License-Identifier: MIT
"""Recompute every published cell from raw model output; verify exact receipts."""
import collections,csv,hashlib,json,math,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');j=read(H/'result.json');root=H/p['label'];strong=read(root/'strong-closure.json');v=read(H/'verification.json');ext=read(H/'external-check.json');replay=read(H/'independent-exact-CPU-replay.json');old=read(E/'r627-ssm-lds-layout-normal-preparation/build-receipt.json');b=read(E/'r632-q2-code-global32-model-preparation/build-receipt.json')
assert j['passed'] and j['GPU_used'] and j['actual_driver_exit']==0 and j['actual_case_exits']==[0]*8
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert replay['passed'] and replay['saved_review_exactly_reproduced'] and replay['saved_artifact_hashes_reverified_after_replay']
assert j['artifact_hashes_verified']==v['artifact_hashes_verified']==replay['artifact_hashes_verified']==len(strong['artifact_hashes'])==147
for n,w in strong['artifact_hashes'].items():assert sha(R/p['local_inputs'][n]if n=='qwen-bench'else root/n)==w,n
for n,w in p['source_sha256'].items():assert sha(R/n)==w,n
for n,w in p['analysis_source_sha256'].items():assert sha(R/n)==w,n
for f in [*old['binaries'].values(),*old['archives'].values(),*b['binaries'].values(),*b['archives'].values()]:assert sha(R/f['path'])==f['sha256'],f['path']
assert b['all36_selected_GPU_images_exact'] and b['qualified_R631_global32_full_function_and_metadata_exact'] and not b['qualified_R631_global32_full_image_exact']
assert j['same_binary'] and j['same_executable_path'] and p['control_binary_sha256']==p['candidate_binary_sha256']
assert not j['normal_default_changed'] and j['MTP_paused'] and not j['decision']['default_promoted']
assert j['decision']['retain_small_positive_for_full_context_qualification'] and j['decision']['no_minimum_gain_floor']
assert ext['passed'] and len(ext['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in ext['scans'])
assert sha(root/'strong-closure.json')==j['strong_sha256']==v['strong_sha256']
assert sha(root/'release.json')==j['release_sha256']==v['release_sha256']==ext['release_sha256']
for f,w in j['performance_files_sha256'].items():assert sha(R/f)==w,f
assert j['verification_sha256']==sha(H/'verification.json') and j['CPU_replay_sha256']==sha(H/'independent-exact-CPU-replay.json')
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
with (D/'Q2-CODE-GLOBAL32-MODEL8K-R635-SAMPLES.csv').open()as f:rows=list(csv.DictReader(f))
assert len(rows)==24 and sum(x['measured']=='True'for x in rows)==16 and sum(x['warmup']=='True'for x in rows)==8
raw=[]
for index,spec in enumerate(p['case_specs']):
 if spec['profiled']:continue
 stem=str(index)+'-'+spec['name'];events=[json.loads(x)for x in(root/(stem+'.jsonl')).read_text().splitlines()];jobs=[x for x in events if x['event']=='job'];points=[x for x in events if x['event']=='walk_point']
 assert len(jobs)==len(points)==4
 for n,job,point in zip([2048,4096,6144,8192],jobs,points):
  row=next(x for x in rows if x['case']==spec['name']and int(x['context'])==n)
  assert job['output_tokens']==128 and len(job['output_ids'])==128 and point['prefill_tokens']==2048
  for field in ['prefill_ns','decode_ns']:assert int(row[field])==point[field]
  assert math.isclose(float(row['PP']),2048e9/point['prefill_ns'],abs_tol=1e-10)
  assert math.isclose(float(row['AR']),128e9/point['decode_ns'],abs_tol=1e-10)
  raw.append(dict(candidate=spec['candidate'],measured=spec['measured'],context=n,**point))
for cell in j['points']:
 for candidate in [False,True]:
  data=[x for x in raw if x['measured']and x['candidate']==candidate and x['context']==cell['context']];assert len(data)==2
  for name,t,field in [('PP',2048,'prefill_ns'),('AR',128,'decode_ns')]:assert math.isclose(cell['candidate'if candidate else'control'][name],2*t*1e9/sum(x[field]for x in data),abs_tol=1e-10)
for candidate in [False,True]:
 data=[x for x in raw if x['measured']and x['candidate']==candidate];assert len(data)==8
 for name,t,field in [('PP',2048,'prefill_ns'),('AR',128,'decode_ns')]:assert math.isclose(j['aggregate']['candidate'if candidate else'control'][name],8*t*1e9/sum(x[field]for x in data),abs_tol=1e-10)
links=0
for file in [D/'Q2-CODE-GLOBAL32-MODEL8K-R635.md',D/'LATEST-EXPERIMENT-TESTS.md']:
 for dest in re.findall(r'\]\(([^)]+)\)',file.read_text()):
  if '://'in dest or dest.startswith('#'):continue
  assert (file.parent/dest.split('#',1)[0]).exists(),(file,dest);links+=1
c=read(E/'CURRENT.json');assert c['active_runtime']is None and c['active_gpu_window']is None and not c['owned_gpu_work_remaining']
assert c['selected_build']==j['selected_build'] and c['latest_release']['release_sha256']==j['release_sha256']
assert c['latest_completed_block']==c['last_completed_block']
assert read(R/'docs/development/validation/qwen-q2-code-global32-model8k-r635-2026-10-30.json')==j
out=dict(passed=True,GPU_used=False,artifact_hashes_reverified=147,all24samples_recomputed=True,all4context_cells_and_aggregates_recomputed=True,links_verified=links,normal_selected_unchanged=True,goal_complete=False)
(H/'publication-check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
