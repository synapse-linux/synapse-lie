# SPDX-License-Identifier: MIT
"""Publish complete operator evidence only after full collection and replay."""
import csv,hashlib,importlib.util,json
from pathlib import Path,PurePosixPath
H=Path(__file__).resolve().parent;R=H.parents[2]
load=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=load(H/'window-plan.json');r=H/p['label'];v=load(H/'verification.json')
assert v['passed']and v['external_passed']and v['actual_launch_exit']==0
assert load(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
strong,release=load(r/'strong-closure.json'),load(r/'release.json')
assert strong['passed']and release['passed']and release['future_grant']is False
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']
for n,want in strong['artifact_hashes'].items():assert sha(R/p['local_inputs'][n]if n=='fixture'else r/n)==want,n
external=load(H/'external-check.json');assert external['passed']and len(external['scans'])==2
assert all(not s['kfd']and not s['owned_pids']and not any(s['groups'].values())for s in external['scans'])
assert p['leases']==[]and p['lease_policy']=='owner-waived-five-fds'

# Read the original frozen review without editing its remote argv/receipts.
class ReplayPath:
 def __init__(self,physical,logical):self.physical,self.logical=physical,logical
 def __truediv__(self,name):
  physical=self.physical/name
  if self.physical==r and name=='fixture':physical=R/p['local_inputs']['fixture']
  return ReplayPath(physical,self.logical/name)
 def __fspath__(self):return str(self.physical)
 def __str__(self):return str(self.logical)
 def read_bytes(self):return self.physical.read_bytes()
 def read_text(self):return self.physical.read_text()
spec=importlib.util.spec_from_file_location('frozen_review',r/'review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
replayed=m.check(ReplayPath(r,PurePosixPath('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']),sha(H/'window-plan.json'))
encoded=(json.dumps(replayed,indent=2)+'\n').encode();assert encoded==(r/'independent-review.json').read_bytes()
with(H/'independent-replay.json').open('xb')as f:f.write(encoded)
component=replayed['component']
assert component['passed']and component['exactness_class']=='exact-to-parent'
assert component['full_native_candidate_output_pairs']==14 and component['all_arrays_compared_in_full']
assert component['independent_raw_FP64_diagnostic_only']and not component['literal_gate_V_gate']
records=[json.loads(s)for s in(r/'fixture.jsonl').read_text().splitlines()if s.startswith('{')]
samples=[s for s in records if s.get('timing')];assert len(samples)==84
result=dict(passed=True,synthetic_operator_only=True,model_inference=False,model_quality_assessed=False,
 model_throughput_assessed=False,exactness_class='exact-to-parent',
 full_pairs=14,output_arrays=112,graphs_verified=14,timing_records=84,measured_timing_records=56,
 collected_hashes_verified=len(strong['artifact_hashes']),frozen_review_replay_byte_identical=True,
 whole_loaded_images_verified=True,mathematical_errors_diagnostic_only=True,
 timings=component['timings'],numerics=component['numerics'],
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
 external_retirement_passed=True,normal_default_changed=False,MTP_optimization_paused=True,
 observed_lower_latency_shapes=[x['rows']for x in component['timings']if x['latency_delta_percent']<0],
 shape_selection_not_model_admission=True,all_samples_retained=True,future_grant=False)
with(H/'component-result.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
out=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
stem='ATTENTION-FIXED-SHAPE-R479'
fields=['rows','position','native_operator_ms','candidate_operator_ms','latency_delta_percent','lower_latency_pairs','paired_latency_delta_percent']
with(out/(stem+'.csv')).open('x',newline='')as f:
 writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");writer.writeheader()
 for index,row in enumerate(component['timings']):
  writer.writerow(dict(rows=row['rows'],position=p['operation_contract']['cases'][index][1],
   native_operator_ms=row['native_operator_ms'],candidate_operator_ms=row['candidate_operator_ms'],
   latency_delta_percent=row['latency_delta_percent'],lower_latency_pairs=sum(x<0 for x in row['paired_latency_delta_percent']),
   paired_latency_delta_percent=json.dumps(row['paired_latency_delta_percent'])))
with(out/(stem+'-SAMPLES.csv')).open('x',newline='')as f:
 fields=['rows','round','order','arm','warmup_round','replays','prewarm_replays','complete_operator_ms','operator_ms_per_replay']
 writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");writer.writeheader()
 for row in samples:writer.writerow({k:(row['complete_operator_ms']/8 if k=='operator_ms_per_replay'else row[k])for k in fields})
lines=['<!-- SPDX-License-Identifier: MIT -->','# Complete attention projection caller-surface comparison — R479','',
 'All seven synthetic cases pass exact native/private Q/gate/K/V bits,full cache/outer guards,changed-input replay,14actual graph ABIs and complete loaded images.112arrays/14pairs and every84timing record are retained. Independent literal/FP64 deviations remain diagnostics;this is not original-F32/model-quality qualification.','',
 'Same numerical R459 image,original Q8_0 weights/F16 inputs/F32 Q/gate/F16 KV,no model access. Only M13312/K2560 caller propagation differs between the native and private entries. Each arm has eight prewarm/eight timed graph replays per alternating-order round;two warmup rounds and four measured pairs per shape. Table times are complete projection/norm/RoPE/KV milliseconds per call,not model PP/TG.','',
 '| Input rows | KV position | Native ms | Candidate ms | Latency delta | Candidate faster pairs |',
 '|---:|---:|---:|---:|---:|---:|']
for index,row in enumerate(component['timings']):
 pairs=row['paired_latency_delta_percent'];lines.append(f"| {row['rows']} | {p['operation_contract']['cases'][index][1]} | {row['native_operator_ms']:.6f} | {row['candidate_operator_ms']:.6f} | {row['latency_delta_percent']:+.4f}% | {sum(x<0 for x in pairs)}/4 |")
lines += ['', 'Negative latency delta means the candidate is faster. Every opposing pair and warmup remains in the CSVs. Shapes have different work volumes/positions;their means are not averaged into a model-throughput claim. Observed lower-latency shapes remain candidates for phase/shape-specific model qualification;this report changes no normal selector or build.', '',
 f"All{len(strong['artifact_hashes'])}collected hashes,byte-identical frozen-review CPU replay and two external owned-process/group/KFD scans pass. Strong `{v['strong_sha256']}`;release `{v['release_sha256']}` at{release['released_at']}. Leases=[]/owner-waived-five-fds;no waived lock operation. Model metadata/boot/release registry unchanged;no ports configured/checked in this CLI-only scope.", '',
 'R477 failure/partial timings stay retained;none is mixed into this fresh full comparison. The fixture-only logical-capacity correction keeps all three physical post-tail canary rows and the original maximum. R467 remains the selected normal build,MTP paused,2300PP/37AR open. No additional precision narrowing,model mutation,service deployment or future grant.', '',
 f'[Every shape and pair]({stem}.csv). [All84samples including warmups]({stem}-SAMPLES.csv).', '',
 'Local evidence:`evidence/q2-ar-prefill-recovery-20261019/r479-attention-guarded-full-gpu/`,including full raw arrays,loaded modules,receipts,`component-result.json`and`independent-replay.json`.']
with(out/(stem+'.md')).open('x')as f:f.write('\n'.join(lines)+'\n')
print(json.dumps({k:v for k,v in result.items()if k not in ['timings','numerics']}))
print(json.dumps(component['timings']))
