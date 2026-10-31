# SPDX-License-Identifier: MIT
"""Recheck publication against actual saved records and immutable scope bytes."""
import ast,csv,hashlib,importlib.util,json,os
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
p=read(H/'window-plan.json');root=H/p['label'];a=read(H/'analysis.json');v=read(H/'verification.json')
assert a['passed']and v['passed']and sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()
for n,w in p['analysis_source_sha256'].items():assert sha(R/n)==w,n
for n,w in p['source_sha256'].items():assert sha(R/n)==w,n
for n,source in p['local_inputs'].items():assert sha(R/source)==sha(root/n)==p['staged_sha256'][n],n
strong=read(root/'strong-closure.json');release=read(root/'release.json');external=read(H/'external-check.json')
assert strong['commands']==[dict(case='route-capture',index=0,actual_exit_code=0)]
assert strong['passed']and release['passed']and strong['independent_review_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert len(strong['artifact_hashes'])==34
for n,w in strong['artifact_hashes'].items():assert sha(root/n)==w,n
assert not any(s['kfd']or s['owned_pids']or any(s['groups'].values())for s in external['scans'])
assert len(external['scans'])==2 and external['passed']and external['model_metadata_unchanged']and external['boot_matches']
replay=read(H/'independent-exact-CPU-replay.json')
assert replay['passed']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified']==strong['artifact_hashes']
spec=importlib.util.spec_from_file_location('route_oracle',R/'tools/qualification/review-qwen-route-capture.py')
oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
events=oracle.review_log(root/'0-route-capture.log',48,replay=R/p['local_inputs']['fixture-route-replay'])
assert events==read(root/'independent-review.json')['runs'][0]['route_events']
assert sum(e['wide_tiles']for e in events)==a['wide_tiles']==7023
assert sum(e['tail_tiles']for e in events)==a['tail_tiles']==10050
assert sum(e['tail_rows']for e in events)==a['tail_useful_rows']==134719
hist={}
for e in events:
    for k,n in e['tail_live_rows'].items():hist[k]=hist.get(k,0)+n
assert hist==a['live_histograms']['tail']and sum(n for k,n in hist.items()if int(k)<=16)==7205
assert sum(e['total_route_slots']for e in events)==a['total_route_slots']==983040
assert sum(e['tail_nonzero_expert_offsets']for e in events)==a['tail_nonzero_expert_offsets']==782
assert a['descriptor_capacity_rows']-16*a['already_skipped_dead16_fragments']==a['existing_live16_fragment_rows']
assert a['existing_live16_fragment_rows']-a['partial_live16_padding_rows']==983040
with(D/'IQ2-CURRENT-ROUTE-CAPTURE-R670-LAYERS.csv').open()as f:rows=list(csv.DictReader(f))
assert len(rows)==48 and [{k:str(v)for k,v in x.items()}for x in a['layers']]==rows
assert read(D/'IQ2-CURRENT-ROUTE-ENVELOPE-R670.json')==a
qualification=read(R/'docs/development/validation/qwen-current-iq2-route-capture-2026-10-31.json')
assert qualification['report_sha256']==sha(R/qualification['report_path'])
assert qualification['analysis_sha256']==sha(H/'analysis.json')and qualification['verification_sha256']==sha(H/'verification.json')
b=read(H/'build-result.json')
for pin in b['normal_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
for name in ['fixture-bench']:
    with(root/name).open('rb')as f:data=ELFFile(f).get_section_by_name('.hip_fatbin').data()
    assert len(data)==b['hip_fatbin']['bytes']and hashlib.sha256(data).hexdigest()==b['hip_fatbin']['sha256']
for name in ['method-checks.json','review-method-checks.json','freeze-checks.json']:assert read(H/name)['passed']
assert read(H/'method-thermal/result.json')['child_exit_code']==1
for n in ['preparation','method-corrected','review-method','freeze-method','freeze','collection','analysis','publication']:
    t=read(H/(n+'-thermal')/'result.json');assert t['exit_code']==t['child_exit_code']==0 and t['reason']is None
driver=read(H/'actual-window-driver-result.json');assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
c=read(E/'CURRENT.json');assert c['latest_release']['label']==p['label']and c['latest_release']['passed']
assert c['goal_achieved']is False and not c['owned_gpu_work_remaining']and c['active_runtime']is c['active_gpu_window']is c['runtime']is None
result=dict(passed=True,GPU_used=False,actual_current_model_capture=True,artifact_hashes_verified=34,
    current_route_events_independently_replayed=48,full_numerical_fatbin_exact=True,normal_binaries_unchanged=True,
    publication_matches_saved_records=True,complete_loaded_module_inventory_claimed=False,
    performance_assessed=False,quality_assessed=False,normal_default_changed=False,goal_complete=False,future_grant=False)
(H/'publication-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
