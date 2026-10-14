#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Freeze one original-model 2K comparison using the existing bench binaries."""
import datetime,hashlib,json,struct
from pathlib import Path
root=Path.cwd();prep=Path('evidence/glm53-q2-packed-157-preparation-r1')
run_id='glm53-q2-packed-157-20261010-r1';plan_path=Path('config')/(run_id+'-plan.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
state=json.loads((prep/'remote-state.json').read_text())
assert state['registry_tail']['label']=='halo-original-core19-q2-full-20261010-r9' and state['registry_tail']['event']=='window_release'
assert state['receipt_sha256']=='168f9bf3aa3959c716a12174dd189c66b13a6e99e1cde59255caba00787e954e' and not state['kfd']
old=json.loads(Path('config/glm53-matrix-iq2-157-20261010-r1-plan.json').read_text())
runner=Path('tools/glm53-matrix-iq2-157-window.py').read_text()
changes={old['run_id']:run_id,old['runner']:str(prep/'window.py'),old['reviewer']:str(prep/'review.py'),old['predecessor']['label']:state['registry_tail']['label'],old['predecessor']['release_sha256']:state['receipt_sha256'],old['predecessor']['strong_closure_sha256']:'a333e31ea66fb301a7af5d047694cc6f020ac4f00a5f5781ebe5a552ee71e27a','len(plan["commands"]) == 4 and len(plan["input_preflights"]) == 4':'len(plan["commands"]) == 2 and len(plan["input_preflights"]) == 2','worktree = Path(__file__).resolve().parent.parent':'worktree = Path(__file__).resolve().parents[2]'}
for a,b in changes.items():
 if a==old['runner']:continue
 assert a in runner,a
 runner=runner.replace(a,b)
(prep/'window.py').write_text(runner)
review=Path(old['reviewer']).read_text().replace('the four frozen core-bench measurements','the two frozen 2K core-bench measurements').replace('("parent", "16k"), ("candidate", "16k"), ("parent", "128k"), ("candidate", "128k")','("parent", "2k"), ("candidate", "2k")').replace('synapse-lie.glm53-matrix-iq2-157-review.v1','synapse-lie.glm53-q2-packed-157-review.v1')
(prep/'review.py').write_text(review)
p=dict(old)
p.update(schema='synapse-lie.glm53-q2-packed-157-plan.v1',run_id=run_id,created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_commit='052ce3c1',scope='Two original GLM Q2 2K AR core requests on .157: saved current composite then the same composite plus the opt-in Q2 down packed pipeline. Existing frozen synapse-lie-bench binaries and unchanged physical 2048-token input. No build, profiler, model conversion or task/integration test.',runner=str(prep/'window.py'),reviewer=str(prep/'review.py'),runner_sha256=sha(prep/'window.py'),reviewer_sha256=sha(prep/'review.py'),coordination_file='config/'+run_id+'-coordination.json')
p['binaries']={arm:{'path':path,'staged_path':arm+'/synapse-lie-bench','sha256':sha(path)} for arm,path in (('parent','.deps/glm53-composed-mtp-admission-20261010-r1/synapse-lie-bench'),('candidate','.deps/glm53-q2-packed-pipeline-20261010-r1/synapse-lie-bench'))}
assert p['binaries']['parent']['sha256']=='6d9ee278625c97a80c37828bf91a669b3c52360b16ec18774ec16f2452c7c7ba'
assert p['binaries']['candidate']['sha256']=='5630e7f42713371e2ff8db3b34602cb3a9c861ce9bef0a2740eab434725107ef'
input_path=Path('evidence/glm53-existing-bench-input-2048-r1/physical-ids.json');ids=json.loads(input_path.read_text());assert len(ids)==2048
p['inputs']={'2k':{'path':str(input_path),'staged_path':'inputs/2k.json','sha256':sha(input_path),'physical_prompt_tokens':2048,'context_capacity':4096,'physical_ids_sha256':hashlib.sha256(b''.join(struct.pack('<I',x) for x in ids)).hexdigest()}}
p['commands']=[];p['input_preflights']=[]
for index,arm in enumerate(('parent','candidate'),1):
 tag=f'{index:02}-{arm}-2k'
 p['commands'].append({'tag':tag,'arm':arm,'input':'2k','argv':[arm+'/synapse-lie-bench','--suite','core','--model',p['model'],'--tokens-file','inputs/2k.json','--context','4096','--chunk','2048','--users','1','--tg','128','--warmups','0','--repetitions','1','--timeout-ms','1080000','--kv-cache-ram-mb','0','--output','evidence/'+tag+'.bench.jsonl']})
 p['input_preflights'].append({'tag':'input-'+tag,'argv':[arm+'/synapse-lie-bench','--suite','glm-quality','--tokens-file','inputs/2k.json','--context','4096','--chunk','2048','--tg','128','--validate-input-only']})
p['command_timeout_seconds_each']=300;p['maximum_window_seconds']=900
p['window_timeout_policy']='Two commands bounded to300 seconds each, two masked CPU-only input checks, collection/review and strong closure. No automatic repeat or future reservation.'
p['fixed_parameters']['timeout_ms']=1080000
p['predecessor']={'label':state['registry_tail']['label'],'release_sha256':state['receipt_sha256'],'strong_closure_sha256':'a333e31ea66fb301a7af5d047694cc6f020ac4f00a5f5781ebe5a552ee71e27a'}
p['performance_contract']='One ordered parent/candidate pair on the same host with canonical physical IDs/C1/chunk2048/TG128/cache0 and unchanged timers. Keep raw timings and outputs, no cross-host speedup attribution or sequence-equality gate. Reference binaries are reused without compilation; this current-composite 2K reference has not previously been measured on .157.'
p['controller_provenance']='Same five-FD runner and CPU reviewer as the completed matrix-IQ2 window, specialized only to this two-command 2K plan and its current predecessor; controller sources retained locally and hashed.'
paths=['src/models/glm53/qwen_routed_body.hip.inc','src/models/glm53/qwen_routed.hip.cpp','cmake/glm53/KyojinCandidate.cmake','config/glm53-q2-packed-pipeline-155-20261010-results.json','evidence/glm53-q2-packed-pipeline-build-20261010-r1/build.json','evidence/glm53-composed-mtp-admission-build-20261010-r1/build.json','tools/glm53-matrix-iq2-157-window.py','tools/review-glm53-matrix-iq2-157.py',str(prep/'prepare.py')]
p['source_pins']={name:sha(name) for name in paths}
with plan_path.open('x') as f:json.dump(p,f,indent=2);f.write('\n')
print(json.dumps({'plan':str(plan_path),'sha256':sha(plan_path),'commands':len(p['commands']),'preflights':len(p['input_preflights'])},indent=2))
