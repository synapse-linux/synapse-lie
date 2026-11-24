# SPDX-License-Identifier: MIT
"""Check actual terminal evidence and recompute published cells independently."""
import csv,hashlib,json,math
from decimal import Decimal,localcontext
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=read(H/'result.json');p=read(H/'window-plan.json');root=H/p['label'];s=read(root/'strong-closure.json');release=read(root/'release.json');v=read(H/'verification.json');replay=read(H/'remote-full-array-replay.json');q=read(root/'independent-review.json')
assert r['passed']and s['passed']and release['passed']and v['passed']and q['passed']and replay['passed']
assert sha(H/'window-plan.json')==r['receipt']['plan_sha256']==s['plan_sha256']==sha(root/'plan.json')
assert sha(root/'strong-closure.json')==r['receipt']['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==r['receipt']['release_sha256']==v['release_sha256']
assert len(s['artifact_hashes'])==37 and replay['artifact_hashes_verified']==s['artifact_hashes']
assert replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
for n,want in s['artifact_hashes'].items():
 if Path(n).name!='arrays.bin':assert sha(root/n)==want,n
assert p['array_archive_uncompressed_bytes']==replay['raw_arrays_bytes']['numerical']==1894500292
assert q['full_output_pairs']==29 and q['full_output_elements']==176615424 and q['changed_input_graph_replays']==9
for n,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][n],n
for n,want in p['source_sha256'].items():assert sha(R/n)==want,n
ext=read(H/'external-check.json');assert ext['passed']and len(ext['scans'])==2
assert all(not x['owned_pids']and not x['kfd']and not any(x['groups'].values())for x in ext['scans'])
driver=read(H/'actual-window-driver-result.json');assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
raw=q['case_results']['numerical']['log']['timings'];assert len(raw)==96
with(D/'ATTENTION-CHUNK2048-R730-SAMPLES.csv').open()as f:csv_rows=list(csv.DictReader(f))
assert len(csv_rows)==96
for a,b in zip(raw,csv_rows,strict=True):assert set(a)==set(b)and all(str(v)==b[k]for k,v in a.items())
with localcontext()as ctx:
 ctx.prec=70
 for cell in r['cells']:
  events=[x for x in raw if x['index']==cell['index']];assert len(events)==12
  a=sum(Decimal(str(x['hip_ms']))for x in events[4:]if x['arm']==4)/4
  b=sum(Decimal(str(x['hip_ms']))for x in events[4:]if x['arm']==1)/4
  assert math.isclose(float(a),cell['native_ms'],rel_tol=1e-14,abs_tol=1e-14)
  assert math.isclose(float(b),cell['candidate_ms'],rel_tol=1e-14,abs_tol=1e-14)
  assert math.isclose(float((b/a-1)*100),cell['latency_delta_percent'],rel_tol=1e-14,abs_tol=1e-14)
  for name,aa,bb in [('AB',[4,8],[5,9]),('BA',[7,11],[6,10])]:
   delta=(sum(Decimal(str(events[i]['hip_ms']))for i in bb)/sum(Decimal(str(events[i]['hip_ms']))for i in aa)-1)*100
   assert math.isclose(float(delta),cell['order_delta_percent'][name],rel_tol=1e-14,abs_tol=1e-14)
assert r['cells'][4]['order_delta_percent']['AB']>0 and r['cells'][4]['order_delta_percent']['BA']>0
assert all(c['latency_delta_percent']<0 and all(x<0 for x in c['order_delta_percent'].values())for c in r['cells'][6:])
assert not r['default_enabled']and not r['normal_model_caller_connected']and not r['model_performance_measured']and r['selected_normal']=='R718'
c=read(E/'CURRENT.json');ad=read(E/'r720-attention-tagged-normal-model256k/normal-admission.json')
assert c['latest_release']==r['receipt']and c['active_gpu_window']is None and c['selected_build']==ad['selected_build']
for pin in ad['qualified_candidate_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
B=E/'r729-attention-chunk2048-qualifier';bp=read(B/'masked-build-plan.json');br=B/bp['label'];assert read(B/'verification.json')['passed']
assert read(br/'workspace/build-receipt.json')['actual_CTests']==7 and read(br/'independent-review.json')['passed']
assert read(B/'external-check.json')['passed']and read(B/'actual-masked-build-driver-result.json')['actual_child_exit_code']==0
for n,want in read(br/'strong-closure.json')['artifact_hashes'].items():assert sha(br/n)==want,n
(H/'final-delivery-checks.json').write_text(json.dumps(dict(passed=True,new_GPU_work=False,actual_R730_GPU_numerics=True,
 operator_timing_verified=True,published_samples=96,cells=8,all_order_strata_preserved=True,independent_Decimal_recomputation=True,
 R729_masked_build_hashes=643,R730_hashes=37,all_local_and_remote_replay_hashes_verified=True,normal_R718_exact=True,
 model_throughput_test_for_new_candidate=False,model_quality_assessed=False,source_sha256={str(x.relative_to(R)):sha(x)for x in [H/'verify-delivery.py',D/'ATTENTION-CHUNK2048-R730.md',D/'ATTENTION-CHUNK2048-R730-SAMPLES.csv']},future_grant=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,actual_GPU_test=True,cells=8,samples=96,normal_R718_unchanged=True)))
