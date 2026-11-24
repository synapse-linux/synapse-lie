# SPDX-License-Identifier: MIT
"""Independently reconcile all selected family/kernel/phase duration ledgers."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];Q=H.parent/'r720-attention-tagged-normal-model256k'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()
p=read(H/'intake.json');plan=read(Q/'window-plan.json');root=Q/plan['label']
strong=read(root/'strong-closure.json');v=read(Q/'verification.json')
assert v['passed'] and read(Q/'normal-admission.json')['selected']=='R718'
assert sha(root/'independent-review.json')==p['source_review_sha256']==strong['artifact_hashes']['independent-review.json']
assert p['all_trace_rows_accounted'] and p['unclassified_ns']==0 and p['CPU_only'] and not p['GPU_used']
for phase in p['phases']:
 path=R/phase['source_trace'];assert sha(path)==phase['source_sha256']
 assert sha(path)==strong['artifact_hashes'][str(path.relative_to(root))]
 rows=[x for x in p['kernels']if x['arm']==phase['arm']and x['phase']==phase['phase']]
 families=[x for x in p['families']if x['arm']==phase['arm']and x['phase']==phase['phase']]
 total=phase['phase_totals'];unit=phase['divisor']
 assert abs(sum(x['ms_per_unit']for x in rows)*unit*1e6-total['kernel_ns'])<.001
 assert abs(sum(x['ms_per_unit']for x in families)*unit*1e6-total['kernel_ns'])<.001
 assert total['kernel_ns']-total['overlap_ns']+total['gap_ns']==total['span_ns']
 if phase['phase']=='decode':
  assert phase['diagnostic_decode_steps_from_embed']==1 and unit==1
  # Independent per-layer families corroborate the single diagnostic step.
  assert sum(x['calls']for x in rows if x['short_name']=='RouterTopKKernel')==48
  assert sum(x['calls']for x in rows if x['short_name']=='Q2DownRowsKernel')==48
  assert sum(x['calls']for x in rows if x['short_name']=='GdnKernel')==36
 if phase['phase']=='prefill':assert unit==128
result=dict(passed=True,CPU_only=True,GPU_used=False,all_phase_signed_ledgers_closed=True,
 kernel_rows=len(p['kernels']),family_rows=len(p['families']),unknown_duration_ns=0,
 decode_divisor_crosschecked_with_three_reached_families=True,
 intake_sha256=sha(H/'intake.json'),source_sha256=sha(Path(__file__)),
 no_new_model_throughput=True,normal_selected='R718',future_grant=False)
(H/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
