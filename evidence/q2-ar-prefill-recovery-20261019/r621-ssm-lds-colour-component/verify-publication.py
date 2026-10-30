# SPDX-License-Identifier: MIT
"""Check publication values and exact failed/recovered source provenance."""
import csv,hashlib,json,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
load=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
b=load(H/'build-result.json');root=H/'lie-ssm-lds-colour-20261030-r621'
verified={}
for n,w in b['source_sha256'].items():
 candidates=[R/n,H/'frozen-sources-before-CPU-recovery'/Path(n).name,root/Path(n).name]
 matches=[p for p in candidates if p.is_file()and sha(p)==w]
 assert matches,n
 verified[n]=str(matches[0].relative_to(R))
recovery=load(H/'cpu-review-recovery/CPU-recovery-result.json');assert recovery['passed']
receipt=load(R/'docs/development/validation/qwen-ssm-lds-colour-component-r621-2026-10-30.json')
assert receipt['passed']is False and receipt['CPU_schema_recovery_passed']is True
assert receipt['normal_default_changed']is False and receipt['model_performance_assessed']is False
assert receipt['actual_fixture_exit_code']==0 and receipt['frozen_independent_review_exit_code']==1
for p,w in recovery['source_sha256'].items():assert sha(H/'cpu-review-recovery'/p)==w
rows=list(csv.DictReader((D/'SSM-LDS-COLOUR-COMPONENT-R621-SAMPLES.csv').open()))
actual=recovery['full_array_cpu_replay']['case_results']['numerical']['timing']['pairs']
assert len(rows)==len(actual)==8
for row,p in zip(rows,actual):
 assert int(row['round'])==p['timing_round']and int(row['calls'])==p['calls']
 assert (row['warmup']=='True')==p['warmup']
 assert float(row['native_graph_ms'])==p['native_ms']and float(row['candidate_graph_ms'])==p['candidate_ms']
 assert float(row['native_ms_per_call'])==p['native_ms']/p['calls']
 assert float(row['candidate_ms_per_call'])==p['candidate_ms']/p['calls']
report=D/'SSM-LDS-COLOUR-COMPONENT-R621.md'
links=[]
for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
 if '://'in link or link.startswith('#'):continue
 p=report.parent/link;assert p.exists(),link;links.append(link)
current=load(R/'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json')
for k in ('latest_release','latest_remote_window','latest_window','latest_actual_release'):
 assert current[k]['release_sha256']==receipt['release_sha256']
 assert current[k]['passed']is False and current[k]['corrected_CPU_recovery_passed']is True
assert current['active_gpu_window']is None and current['active_runtime']is None
out=dict(passed=True,frozen_source_hashes_reconciled=verified,recovered_sources_verified=True,
 event_samples_exact=8,local_links_checked=len(links),frozen_failure_not_relabelled=True,
 actual_GPU_numerics_recovered=True,model_performance_not_claimed=True)
(H/'publication-self-check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,frozen_sources=len(verified),event_samples=8,links=len(links))))
