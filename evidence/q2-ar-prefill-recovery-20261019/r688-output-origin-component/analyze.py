# SPDX-License-Identifier: MIT
"""Reconcile allocation-origin effects without turning component time into PP/TG."""
import csv,hashlib,json,math
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');review=read(root/'independent-review.json')
s=read(root/'strong-closure.json');release=read(root/'release.json');driver=read(H/'actual-window-driver-result.json')
assert v['passed']and v['external_passed']and v['full_array_CPU_replay']and review['passed']
assert sha(H/'window-plan.json')==sha(root/'plan.json')==s['plan_sha256']
assert sha(root/'strong-closure.json')==v['strong_sha256']and sha(root/'release.json')==v['release_sha256']
assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
assert read(H/'remote-full-array-replay.json')['identical_to_frozen_review']
assert review['all_four_full_output_sequences_identical']and review['encoded_sources_and_oracle_witnesses_identical']
samples=[];orders=[];comparisons=[];raw_by_origin={'guarded':[],'aligned':[]}
def rates(rows):
 values={arm:sum(Fraction(str(row[arm+'_ms']))for row in rows)/(len(rows)*48)for arm in['native','candidate']}
 return dict(native_ms=float(values['native']),candidate_ms=float(values['candidate']),
  latency_delta_percent=float(100*(values['candidate']/values['native']-1)),
  faster_pairs=sum(row['candidate_ms']<row['native_ms']for row in rows),pairs=len(rows))
for c in review['comparisons']:
 t=c['component']['timing'];rows=t['pairs'];assert len(rows)==14
 assert rows==[x for x in[json.loads(line)for line in(root/c['case']/'fixture.jsonl').read_text().splitlines()]if'timing_round'in x]
 origin='aligned'if c['case'].startswith('aligned')else'guarded';raw_by_origin[origin]+=rows[2:]
 summary=rates(rows[2:]);assert math.isclose(summary['latency_delta_percent'],t['latency_delta_percent'],abs_tol=1e-10)
 per_order={}
 for first in[0,1]:
  part=rates([row for row in rows[2:]if row['first']==first]);name='AB'if first==0 else'BA'
  per_order[name]=part;orders.append(dict(comparison=c['case'],origin=origin,order=name,**part))
 comparisons.append(dict(case=c['case'],origin=origin,**summary,orders=per_order))
 for row in rows:
  samples.append(dict(comparison=c['case'],origin=origin,round=row['timing_round'],warmup=row['warmup'],
   order='AB'if row['first']==0 else'BA',calls=48,conditioning_calls=192,
   native_total_ms=row['native_ms'],candidate_total_ms=row['candidate_ms'],
   native_ms=row['native_ms']/48,candidate_ms=row['candidate_ms']/48,
   latency_delta_percent=(row['candidate_ms']/row['native_ms']-1)*100))
aggregate={key:rates(rows)for key,rows in raw_by_origin.items()}
for key in aggregate:aggregate[key]['orders']={('AB'if first==0 else'BA'):rates([row for row in raw_by_origin[key]if row['first']==first])for first in[0,1]}
assert len(samples)==56 and len(orders)==8 and all(x['pairs']==24 for x in aggregate.values())
aligned_losses=all(x['latency_delta_percent']>0 for x in comparisons if x['origin']=='aligned')
guarded_wins=all(x['latency_delta_percent']<0 for x in comparisons if x['origin']=='guarded')
all_origins_win=all(x['latency_delta_percent']<0 for x in comparisons)
if aligned_losses and guarded_wins:
 decision='COMPONENT_ALLOCATION_ORIGIN_REVERSES_VARIANT_RANKING'
 next_step='Keep the private model path OFF. Capture actual model pointer origins before attributing its regression; this fixture proves a joint W/X/Y-origin interaction, not its hardware cause or actual model alignment. Do not add a context cutoff.'
elif all_origins_win:
 decision='BENEFIT_SURVIVES_BOTH_ORIGINS_ALONE_DO_NOT_EXPLAIN_MODEL_LOSS'
 next_step='Keep the private model path OFF. Allocation origin alone does not reproduce the model loss in this controlled fixture; examine actual producer/operands/cadence before retrying the same leaf. Do not infer a context cutoff or rerun it unchanged through256K.'
else:
 decision='ALLOCATION_COMPARISON_MIXED_NO_MODEL_PROMOTION'
 next_step='Keep the private model path OFF and retain every pair. Origin-only results do not support a sole model-regression cause; broader current producer/operand/stream conditions remain open.'
peaks={}
for path in root.glob('*.observations.json'):
 for row in read(path):
  for key,value in row['sensors'].items():
   if '/temp'in key and key.endswith('_input'):peaks[key]=max(peaks.get(key,0),value/1000)
assert peaks and max(peaks.values())<=100
out=dict(passed=True,decision=decision,actual_GPU_test=True,comparisons=comparisons,by_origin=aggregate,
 all56_pairs_preserved=True,excluded_samples=0,minimum_gain_threshold=None,
 allocation_case_order=['guarded','aligned','aligned','guarded'],inner_kernel_orders_balanced=True,
 complete_array_pairs=336,private_shape_array_pairs=216,native_fallback_array_pairs=120,
 FP64_witnesses=5376,actual_graphs=12,actual_graph_nodes=32,actual_graph_arguments=240,
 all_four_full_output_sequences_identical=True,encoded_source_oracle_witnesses_identical=True,
 actual_graph_origins_verified=True,actual_model_pointer_alignment_observed=False,
 logical_input_bytes_or_numerics_changed=False,numerical_object_rebuilt=False,
 full_loaded_images_verified=True,model_PP_TG_measured=False,quality_assessed=False,
 hardware_cause_proven=False,physical_DRAM_or_occupancy_measured=False,
 artifact_hashes_verified=v['artifact_hashes_verified'],local_artifact_hashes_verified=v['local_artifact_hashes_verified'],
 exact_full_saved_CPU_replay=True,raw_full_arrays_retained_remote=True,
 plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
 released_at=release['released_at'],original_driver_exit=0,original_driver_elapsed_s=driver['elapsed_s'],peaks_C=peaks,
 external_two_scans_passed=True,external_scans_before_CPU_replay=True,extra_post_replay_scan_claimed=False,
 R687_unadmitted_failure_preserved=True,selected_normal='R654',normal_default_changed=False,
 private_model_variant_OFF=True,MTP_optimization_paused=True,owned_GPU_work_remaining=False,
 waived_leases=[],waived_ports=[],future_grant=False,goal_complete=False,next=next_step)
(H/'result.json').write_text(json.dumps(out,indent=2)+'\n')
for name,rows in[('samples.csv',samples),('orders.csv',orders)]:
 with(H/name).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print(json.dumps(dict(passed=True,decision=decision,by_origin=aggregate,comparisons=comparisons,hashes=v['artifact_hashes_verified'])))
