# SPDX-License-Identifier: MIT
"""Independently verify the published gate and signed timing arithmetic."""
import csv,hashlib,json,math,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;Q=E/'r672-iq2-header-reuse-qualifier'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json');a=read(H/'analysis.json')
assert v['passed']and a['passed']and v['full_array_CPU_replay']
assert sha(H/'window-plan.json')==sha(r/'plan.json')==a['plan_sha256']==(H/'window-plan.sha256').read_text().strip()
for n,w in p['analysis_source_sha256'].items():assert sha(R/n)==w,n
for n,w in p['source_sha256'].items():assert sha(R/n)==w,n
for n,f in p['local_inputs'].items():assert sha(R/f)==p['staged_sha256'][n]==sha(r/n),n
s=read(r/'strong-closure.json');release=read(r/'release.json');external=read(H/'external-check.json')
assert s['passed']and release['passed']and s['independent_review_exit_code']==0
assert s['commands']==[dict(case=n,index=i,actual_exit_code=0)for i,n in enumerate(p['cases'])]
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']==external['release_sha256']
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==86
assert len(external['scans'])==2 and external['passed']and external['boot_matches']and external['model_metadata_unchanged']
assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
replay=read(H/'remote-full-array-replay.json');assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
assert replay['passed']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified']==s['artifact_hashes']
for n,w in s['artifact_hashes'].items():
    if n.endswith('/arrays.bin.gz'):assert not(r/n).exists()
    else:assert sha(r/n)==w,n
review=read(r/'independent-review.json');result=replay['full_array_cpu_replay']
assert all(review[k]==value for k,value in result.items())
assert result['full_array_pairs']==870 and result['encoded_FP64_witnesses']==3264
assert result['graph_nodes']==384 and result['explicit_arguments']==4608 and result['graph_edges']==382
assert result['changed_input_graph_replays']==6 and result['actual_binding_refusals']==42
rows=[]
for name in p['cases']:
    q=review['cases'][name];assert q['passed']and q['numerics']['full_pairs']==435 and q['numerics']['encoded_FP64_witnesses']==1632
    assert q['changed_graph_inputs_independently_checked']
    samples=q['timing']['samples'];assert len(samples)==8
    measured=[x for x in samples if not x['warmup']];assert len(measured)==6
    native=statistics.mean(x['native_ms']for x in measured);candidate=statistics.mean(x['candidate_ms']for x in measured)
    assert math.isclose(a['cases'][name]['native_ms'],native,abs_tol=1e-9)
    assert math.isclose(a['cases'][name]['candidate_ms'],candidate,abs_tol=1e-9)
    assert math.isclose(a['cases'][name]['latency_delta_percent'],100*(candidate/native-1),abs_tol=1e-9)
    assert a['cases'][name]['favorable_pairs']==sum(x['candidate_ms']<x['native_ms']for x in measured)
    for order in ['AB','BA']:
        sub=[x for x in measured if x['order']==order];assert len(sub)==3
        x=100*(statistics.mean(k['candidate_ms']for k in sub)/statistics.mean(k['native_ms']for k in sub)-1)
        assert math.isclose(a['cases'][name]['execution_orders'][order]['latency_delta_percent'],x,abs_tol=1e-9)
        assert x<0
    for x in samples:rows.append(dict(gather=name,**{k:x[k]for k in ['sample','warmup','order','native_ms','candidate_ms']},latency_delta_percent=100*(x['candidate_ms']/x['native_ms']-1)))
with(H/'samples.csv').open()as f:csvrows=list(csv.DictReader(f))
assert csvrows==[{k:str(v)for k,v in row.items()}for row in rows]and len(rows)==16
assert (D/'IQ2-HEADER-REUSE-COMPONENT-R673-SAMPLES.csv').read_bytes()==(H/'samples.csv').read_bytes()
assert sum(q['favorable_pairs']for q in a['cases'].values())==11
qualification=read(R/'docs/development/validation/qwen-iq2-header-reuse-component-2026-10-31.json')
assert qualification['report_sha256']==sha(R/qualification['report_path'])and qualification['analysis_sha256']==sha(H/'analysis.json')
for name in ['qwen-iq2-header-reuse-qualifier-2026-10-31.json','qwen-iq2-feature-header-reuse-preparation-2026-10-31.json']:
    q=read(R/'docs/development/validation'/name);assert q['report_sha256']==sha(R/q['report_path'])
b=read(Q/'build-result.json');assert b['passed']and b['nine_CTests_passed']and not b['numerical_objects_recompiled']
for pin in b['numerical_objects'].values():assert sha(R/pin['path'])==pin['sha256']
for name,pin in b['expected_images'].items():assert sha(Q/('expected-'+name+'.hsaco'))==sha(r/('expected-'+name+'.hsaco'))==pin['sha256']
assert '100% tests passed out of 9'in(Q/'CPU-CTest.log').read_text()
for n in ['preparation','method','freeze-method','freeze','collection','analysis','publication']:
    t=read(H/(n+'-thermal')/'result.json');assert t['exit_code']==t['child_exit_code']==0 and t['reason']is None
driver=read(H/'actual-window-driver-result.json');assert driver['actual_child_exit_code']==0 and driver['error']is None and not driver['timeout']
normal=read(E/'r669-current-fixed-path-route-intake/build-receipt.json')
for pin in normal['normal_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
c=read(E/'CURRENT.json');assert c['latest_release']['label']==p['label']and c['latest_release']['passed']
assert c['r673']['model_PP_TG_pending']and c['goal_achieved']is False and not c['owned_gpu_work_remaining']
assert c['runtime']is c['active_runtime']is c['active_gpu_window']is None
out=dict(passed=True,GPU_used=False,actual_operator_GPU_qualification_verified=True,
    all86_artifact_hashes_verified=True,two_full_saved_array_replays_exact=True,
    all16_signed_pairs_and_order_strata_verified=True,all_actual_images_match_saved_objects=True,
    decision=a['decision'],normal_default_changed=False,model_performance_assessed=False,goal_complete=False,future_grant=False)
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
