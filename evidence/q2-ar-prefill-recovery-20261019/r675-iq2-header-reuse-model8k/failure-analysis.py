# SPDX-License-Identifier: MIT
"""Preserve the failed GPU attempt and prove exact failure/retirement from saved bytes."""
import hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json');s=read(r/'strong-closure.json');release=read(r/'release.json');external=read(H/'external-check.json')
driver=read(H/'actual-window-driver-result.json')
assert not v['passed']and v['actual_launch_exit']==driver['actual_child_exit_code']==1
assert not driver['timeout']and driver['error']is None
assert v['external_passed']and external['passed']and len(external['scans'])==2
assert all(not x['owned_pids']and not x['kfd']and not any(x['groups'].values())for x in external['scans'])
assert s['plan_sha256']==release['plan_sha256']==sha(H/'window-plan.json')
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']==external['release_sha256']
assert s['commands']==[dict(case=p['cases'][i],index=i,actual_exit_code=i)for i in [0,1]]
assert not release['future_grant']and release['lease_policy']=='owner-waived-five-fds'
for n,digest in s['artifact_hashes'].items():assert sha(R/p['local_inputs'][n]if n=='qwen-bench'else r/n)==digest,n
assert len(s['artifact_hashes'])==49
image=[];profiles=[];outputs=[]
sp=importlib.util.spec_from_file_location('frozen_R675_profile',r/'profile-review.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
for index,candidate in [(0,False),(1,True)]:
 stem=str(index)+'-'+p['cases'][index];ex=read(r/(stem+'-exit.json'))
 assert ex['model_exit_code']==ex['actual_exit_code']==index and ex['model_timed_out']is False
 capture=read(r/(stem+'-images/loaded-codeobjects.json'));image.append(capture)
 assert capture['passed']is (not candidate)
 assert(r/(stem+'-images/loaded-parent-storage.hsaco')).exists()is(not candidate)
 assert sha(r/(stem+'-images/loaded-candidate-storage.hsaco'))==p['expected_image']['candidate']['sha256']
 if not candidate:assert sha(r/(stem+'-images/loaded-parent-storage.hsaco'))==p['expected_image']['parent']['sha256']
 rows=[json.loads(x)for x in(r/(stem+'.jsonl')).read_text().splitlines()]
 assert rows[-1]==dict(event='complete',exit_code=0)
 jobs=[x for x in rows if x['event']=='job'];assert len(jobs)==1
 assert jobs[0]['prompt_tokens']==jobs[0]['prefill_tokens']==8192 and jobs[0]['output_tokens']==1
 outputs.append(jobs[0]['output_ids'])
 trace,=list((r/(stem+'-profile')).rglob('*_kernel_trace.csv'))
 proof=m.trace_check(trace,candidate,p,8192);profiles.append(proof)
assert outputs[0]==outputs[1]
assert[sum(x['header_reuse_calls']for x in q['chunks'])for q in profiles]==[0,192]
assert all(sum(x['native_tail_calls']for x in q['chunks'])==192 for q in profiles)
ledger=m.compare_profiles(*profiles);assert ledger['closure_residual_ns']==0
for n,digest in s['artifact_hashes'].items():assert sha(R/p['local_inputs'][n]if n=='qwen-bench'else r/n)==digest,n
out=dict(passed=True,scope='Independent failure/closure diagnosis only; failed model qualification is not converted to PASS',
 frozen_driver_exit=1,frozen_workload_passed=False,full_frozen_review_executed=False,
 failed_case=p['cases'][1],failure='Loaded-image guard: native wide module absent from candidate process',
 candidate_loaded_image_exact=True,control_both_loaded_images_exact=True,
 same_binary_does_not_force_lazy_native_module=True,
 diagnostic_IQ2_private_launches=192,diagnostic_native_tail_calls_per_profile=192,
 diagnostic_first_output_identical=True,diagnostic_phase_ledger_residual_ns=ledger['closure_residual_ns'],
 actual_ABBA_or_warmup_commands=0,model_PP_TG_measured=False,quality_assessed=False,
 artifact_hashes_verified=49,all_hashes_reverified=True,external_retirement_passed=True,
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
 no_new_GPU_work=True,normal_R654_selected=True,goal_complete=False,future_grant=False,
 next='Correct the host-only bridge to query both exact native and candidate symbols in both arms; preserve this failure and freeze a new model scope.')
(H/'failure-analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
