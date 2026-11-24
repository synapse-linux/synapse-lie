# SPDX-License-Identifier: MIT
"""Independent actual-record, identity, exact timing and documentation checks."""
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda path:json.loads(path.read_bytes())
def sha(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];out=read(H/'result.json')
v=read(H/'verification.json');review=read(root/'independent-review.json');ext=read(H/'external-check.json')
assert v['passed'] and v['external_passed'] and ext['passed']
assert read(H/'independent-exact-CPU-replay.json')['full_array_CPU_replay']==review
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert read(H/'replay-r2-thermal/result.json')['exit_code']==0
assert read(H/'publication-thermal/result.json')['exit_code']==0
for name,want in read(root/'strong-closure.json')['artifact_hashes'].items():assert sha(root/name)==want,name
for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
for name,want in p['analysis_source_sha256'].items():assert sha(R/name)==want,name
rows=list(csv.DictReader((H/'samples.csv').open()))
assert len(rows)==14
for i,row in enumerate(rows):
 assert int(row['timing_round'])==i and row['warmup']==str(i<2) and int(row['first'])==i%2
 assert int(row['calls'])==192 and int(row['conditioning_replays'])==128
native=sum(Fraction(row['native_ms'])/192 for row in rows[2:])/12
candidate=sum(Fraction(row['candidate_ms'])/192 for row in rows[2:])/12
assert all(Fraction(row['candidate_ms'])>Fraction(row['native_ms']) for row in rows[2:])
assert abs(float(native)-out['timing']['aggregate']['native_ms_per_call'])<1e-15
assert abs(float(candidate)-out['timing']['aggregate']['candidate_ms_per_call'])<1e-15
assert abs(float(100*(candidate/native-1))-out['timing']['aggregate']['latency_delta_percent'])<1e-12
assert out['decision']=='NUMERICALLY_QUALIFIED_OPERATOR_REGRESSION' and not out['retain_for_model_qualification']
assert not out['normal_default_changed'] and not out['model_inference']
assert (D/'HC-UP-SUBWAVE-COMPONENT-R726-SAMPLES.csv').read_bytes()==(H/'samples.csv').read_bytes()
assert read(R/'docs/development/validation/qwen-hc-up-subwave-component-r726-2026-11-05.json')==out
assert 'R726' in (D/'LATEST-EXPERIMENT-TESTS.md').read_text()
assert '33.643192' in (D/'HC-UP-SUBWAVE-COMPONENT-R726.md').read_text()
for number,name,passed,code in [(722,'failure-retention-preparation',True,0),(724,'ordered-chains-preparation',False,1),(725,'ordered-intrinsics-preparation',False,1)]:
 base=H.parent/f'r{number}-hc-up-{name}'
 assert read(base/'verification.json')['passed'] is passed
 assert read(base/'actual-masked-build-driver-result.json')['actual_child_exit_code']==code
 assert read(base/'external-check.json')['passed']
assert read(H.parent/'r723-hc-up-failure-arrays/failure-result.json')['passed'] is False
result=dict(passed=True,actual_GPU_qualification=True,full_output_pairs=263,artifact_hashes_verified=v['artifact_hashes_verified'],
 exact_saved_CPU_replay=True,all_timing_samples_recomputed_from_CSV=True,all_failures_preserved=True,
 candidate_excluded=True,normal_selected='R718',new_model_throughput_claim=False,
 source_sha256=sha(Path(__file__)),future_grant=False)
(H/'final-delivery-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
