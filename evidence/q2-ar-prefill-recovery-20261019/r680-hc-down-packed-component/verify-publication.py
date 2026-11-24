# SPDX-License-Identifier: MIT
"""Independent frozen-source, numerical-result and publication arithmetic audit."""
import ast,csv,hashlib,json,os,subprocess
from pathlib import Path
from decimal import Decimal
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
p=read(H/'window-plan.json');r=read(H/'result.json');root=H/p['label'];v=read(H/'verification.json');raw=read(root/'independent-review.json')
assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()==r['plan_sha256']
for group in ('source_sha256','analysis_source_sha256'):
 for name,want in p[group].items():assert sha(R/name)==want,name
for name,rel in p['local_inputs'].items():assert sha(R/rel)==p['staged_sha256'][name]
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:assert sha(H/name)==p[key]
strong=read(root/'strong-closure.json');release=read(root/'release.json');ext=read(H/'external-check.json');replay=read(H/'remote-full-array-replay.json')
assert sha(root/'strong-closure.json')==v['strong_sha256']==r['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==r['release_sha256']==ext['release_sha256']
assert r['passed']and v['passed']and raw['passed']and strong['passed']and release['passed']and ext['passed']
assert strong['commands']==[dict(case=n,index=i,actual_exit_code=0)for i,n in enumerate(p['cases'])]
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert replay['passed']and replay['identical_to_frozen_review']and replay['artifact_hashes_verified']==strong['artifact_hashes']
assert len(strong['artifact_hashes'])==53
for name,want in strong['artifact_hashes'].items():
 if name.endswith('/arrays.bin.gz'):
  key=name.split('/')[0];assert replay['raw_arrays'][key]['sha256']==want
 else:assert sha(root/name)==want,name
assert len(ext['scans'])==2 and all(not s['owned_pids']and not s['kfd']and not any(s['groups'].values())for s in ext['scans'])
assert ext['boot_matches']and ext['model_metadata_unchanged']and ext['receipts_match']
assert ext['registry_tail']['receipt_sha256']==r['release_sha256']
# Compute all ratios again from the raw retained per-fixture event records.
samples=list(csv.DictReader((D/'HC-DOWN-PACKED-R680-SAMPLES.csv').open()))
orders=list(csv.DictReader((D/'HC-DOWN-PACKED-R680-ORDERS.csv').open()))
assert len(samples)==28 and len(orders)==4
for case in raw['comparisons']:
 rows=[json.loads(x)for x in (root/case['case']/'fixture.jsonl').read_text().splitlines()]
 events=[x for x in rows if 'timing_round'in x];assert len(events)==14
 want,=[x for x in r['comparisons']if x['comparison']==case['case']]
 for first in (None,0,1):
  use=[x for x in events if not x['warmup']and(first is None or x['first']==first)]
  n=sum(x['calls']for x in use)
  a=sum(Decimal(str(x['parent_ms']))for x in use)/n
  b=sum(Decimal(str(x['fused_ms']))for x in use)/n
  delta=(b/a-1)*100
  assert delta>0 and all(x['fused_ms']>x['parent_ms']for x in use)
  if first is None:assert abs(float(delta)-want['latency_delta_percent'])<1e-10
  else:
   row,=[x for x in orders if x['comparison']==case['case']and x['order']==('AB'if first==0 else'BA')]
   assert abs(float(delta)-float(row['latency_delta_percent']))<1e-10
 for event in events:
  row,=[x for x in samples if x['comparison']==case['case']and int(x['round'])==event['timing_round']]
  assert (row['warmup']=='True')==event['warmup']
  assert abs(float(row['parent_ms'])*48-event['parent_ms'])<1e-8
  assert abs(float(row['candidate_ms'])*48-event['fused_ms'])<1e-8
assert read(E/'r678-current-fixed-phase-intake/verification.json')['passed']
assert read(E/'r678-current-fixed-phase-intake/verification-thermal/result.json')['child_exit_code']==1
assert read(E/'r678-current-fixed-phase-intake/verification-corrected-thermal/result.json')['child_exit_code']==0
prep=E/'r679-hc-down-packed-preparation'
assert read(prep/'build-thermal/result.json')['child_exit_code']==1
assert 'hc_down_buffer' in (prep/'initial-wrong-target/prepare.py').read_text()
assert read(prep/'build-corrected-thermal/result.json')['child_exit_code']==0
assert '100% tests passed out of 8' in (prep/'CTest.log').read_text()
assert '100% tests passed out of 4' in (H/'CTest.log').read_text()
# Explicit architecture refusals must precede compiler/device discovery.
refusals=[]
for i,target in enumerate(('', 'gfx1100', 'gfx1151;gfx1100')):
 cmd=['cmake','-S',str(R/'tools/qualification/hc_down_packed'),'-B',str(H/('refused-target-'+str(i))),'-DCMAKE_HIP_ARCHITECTURES='+target]
 q=subprocess.run(cmd,cwd=R,capture_output=True,timeout=30)
 f=H/('refused-target-'+str(i)+'.log');f.write_bytes(q.stdout+q.stderr)
 assert q.returncode!=0 and b'Private packed HC qualification requires gfx1151'in q.stderr
 assert b'compiler identification'not in q.stdout
 refusals.append(dict(target=target,actual_exit_code=q.returncode,log_sha256=sha(f)))
# The selected normal binaries must remain the retained delivery, not these
# two private fixtures or a silently relinked candidate.
current=read(E/'CURRENT.json');normal=current['selected_normal_build']
for item in normal['binaries'].values():assert sha(R/item['path'])==item['sha256']
assert normal['build_root']=='build/ssm-grid4-normal-r654'and not r['normal_default_changed']
for key in ('latest_release','latest_actual_release','latest_remote_window','latest_window'):assert current[key]['release_sha256']==r['release_sha256']
assert not current['owned_GPU_work_remaining']and current['pending_frozen_scope']is None
assert not current['goal_complete']and not current['goal_achieved']
assert not r['model_inference']and not r['model_PP_TG_measured']and r['decision']=='RETAIN_NATIVE_PRIVATE_PACKED_WIDE_OFF'
assert read(R/'docs/development/validation/qwen-hc-down-packed-r680-2026-10-31.json')==r
prov=read(R/'third_party/gufo/qwen-hc-down-packed.json');assert prov['launch_verified']and prov['numerical_GPU_qualified']and not prov['selected_by_default']
assert not prov['model_PP_TG_measured']and not prov['operator_performance_qualified']
for path in [D/'HC-DOWN-PACKED-R680.md',D/'CURRENT-PHASE-COSTS-R678.md',D/'LATEST-EXPERIMENT-TESTS.md',R/'docs/PROGRESS.md',R/'README.md']:
 assert path.exists()
record=dict(passed=True,GPU_used=False,new_GPU_work=False,all53_hashes_verified=True,all28_timing_pairs_and_four_orders_independently_recomputed=True,
 frozen_sources_and_commands_unchanged=True,original_local_failures_retained=True,normal_R654_three_binaries_exact=True,
 architecture_refusals=refusals,latest_state_aliases_agree=True,model_benchmark_or_quality_claim=False,
 goal_achieved=False,MTP_paused=True,source_sha256={str(f.relative_to(R)):sha(f)for f in [H/'verify-publication.py',D/'HC-DOWN-PACKED-R680-SAMPLES.csv',D/'HC-DOWN-PACKED-R680-ORDERS.csv',D/'HC-DOWN-PACKED-R680.md',D/'CURRENT-PHASE-COSTS-R678.md',E/'CURRENT.json']})
(H/'publication-verification.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:v for k,v in record.items()if k not in ('source_sha256','architecture_refusals')}))
