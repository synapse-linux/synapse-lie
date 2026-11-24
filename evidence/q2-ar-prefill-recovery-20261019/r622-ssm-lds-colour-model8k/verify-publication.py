# SPDX-License-Identifier: MIT
"""Verify the exact published model rates, lineage, signed closure and sources."""
import csv,hashlib,json,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];q=read(r/'independent-review.json');a=read(H/'analysis.json')
result=read(H/'result.json');receipt=R/'docs/development/validation/qwen-ssm-lds-colour-model8k-2026-10-30.json'
assert read(receipt)==result and result['passed']and not result['normal_default_changed']
assert result['actual_driver']['actual_child_exit_code']==0
assert len(result['actual_command_exits'])==8 and all(x['actual_exit_code']==0 for x in result['actual_command_exits'])
for n,w in p['source_sha256'].items():assert sha(R/n)==w,n
for n,w in p['analysis_source_sha256'].items():assert sha(R/n)==w,n
old=(H/'prior-C17-policy.c').read_text()
expected=old.replace('"lie/qwen_ssm_tap_cache.h"','"lie/qwen_ssm_component.h"').replace('lie_qwen_ssm_tap_cache_plan','lie_qwen_ssm_prefill_component_plan')
assert (R/'src/models/qwen_ssm_component.c').read_text()==expected
samples=list(csv.DictReader((D/'SSM-LDS-COLOUR-MODEL8K-R622-SAMPLES.csv').open()))
assert len(samples)==24
for row, (run,point) in zip(samples,[(run,point)for run in q['runs']for point in run['points']],strict=True):
 assert row['case']==run['case']and int(row['context'])==point['context']
 for key in ('prefill_ns','decode_ns','total_ns','checkpoint_capture_ns','checkpoint_restore_ns','snapshot_payload_bytes'):assert int(row[key])==point[key],key
 assert float(row['pp_tps'])==point['pp_tps']and float(row['tg_tps'])==point['tg_tps']
assert read(D/'SSM-LDS-COLOUR-MODEL8K-R622-PROFILE.json')==read(H/'profile-attribution.json')
assert q['profile_ledgers'][0]['closure_residual_ns']==0
assert sum(x['PP_positive_pairs']for x in a['per_context'])==8
assert all(x>0 for x in a['whole_curve_pair_delta_percent']['PP'].values())
assert a['whole_curve_pair_delta_percent']['AR']['a']<0<a['whole_curve_pair_delta_percent']['AR']['b']
report=D/'SSM-LDS-COLOUR-MODEL8K-R622.md';links=[]
for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
 if '://'in link or link.startswith('#'):continue
 assert (report.parent/link).exists(),link;links.append(link)
current=read(R/'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json')
assert current['active_gpu_window']is None and current['active_runtime']is None
assert current['latest_release']['release_sha256']==result['release_sha256']
out=dict(passed=True,frozen_sources_exact=True,prior_C17_policy_extraction_exact=True,actual_commands=8,
 published_samples_exact=24,all_observed_PP_pairs_positive=True,AR_opposite_order_signs_retained=True,
 signed_profile_closure_exact=True,profile_counterevidence_not_hidden=True,links_checked=len(links),
 normal_default_unchanged=True,owned_GPU_work_remaining=False)
(H/'publication-self-check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
