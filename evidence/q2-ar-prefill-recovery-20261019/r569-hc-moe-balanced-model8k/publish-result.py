# SPDX-License-Identifier: MIT
"""Publish every canonical model sample after exact saved-review replay."""
import base64
import csv
import hashlib
import json
from pathlib import Path

R=Path.cwd();H=Path(__file__).resolve().parent;E=H.parent
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
p=read(H/'window-plan.json');want=sha(H/'window-plan.json');run=H/p['label']
v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json')
driver=read(H/'actual-window-driver-result.json');external=read(H/'external-check.json')
assert v['passed']and v['external_passed']and replay['passed']and external['passed']
assert replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
assert driver['actual_child_exit_code']==v['actual_launch_exit']==0 and not driver['timeout']and driver['error']is None
assert all(x['actual_exit_code']==0 for x in read(H/'collection-replay-exits.json'))
strong=read(run/'strong-closure.json');release=read(run/'release.json');review=read(run/'independent-review.json')
assert strong['passed']and release['passed']and review['passed']and review['plan_sha256']==want
assert sha(run/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(run/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2
assert all(not row['kfd']and not row['owned_pids']and not any(row['groups'].values())for row in external['scans'])
for name,digest in strong['artifact_hashes'].items():
    local=R/p['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else run/name
    assert sha(local)==digest,name
assert review['actual_balanced_launches_verified']and review['unchanged_other_dispatch_geometry_verified']
assert review['all_physical_prefixes_and_full_native_outputs_checked']and review['loaded_selected_whole_images_verified']
assert review['actual_original_model_frontiers']==32 and review['measured_frontiers']==16
assert len(review['profiles'])==2 and len(review['runs'])==6 and len(review['points'])==4
assert all(x['target_calls']==184 and x['actual_decode_embeds']==512 for x in review['profiles'])
assert all(x['closure_residual_ns']==0 for x in review['profile_ledgers'])
samples=[]
for case in [*review['profiles'],*review['runs']]:
    name=case['case'];on='candidate'in name
    warm=name.endswith('warmup');profiled=name.startswith('profile-')
    for point in case['points']:
        assert point['context']in p['depths']
        samples.append(dict(case=name,context=point['context'],candidate=on,
            profiled=profiled,warmup=warm,performance_assessed=not(profiled or warm),
            prefill_ns=point['prefill_ns'],decode_ns=point['decode_ns'],
            PP_tps=2048e9/point['prefill_ns'],AR_tps=128e9/point['decode_ns']))
assert len(samples)==32 and sum(x['performance_assessed']for x in samples)==16
arms={on:[x for x in samples if x['performance_assessed']and x['candidate']is on]for on in [False,True]}
aggregate={}
for on,rows in arms.items():
    assert len(rows)==8
    aggregate['candidate'if on else'control']=dict(
        PP_tps=len(rows)*2048e9/sum(x['prefill_ns']for x in rows),
        AR_tps=len(rows)*128e9/sum(x['decode_ns']for x in rows))
for metric in ['PP_tps','AR_tps']:
    aggregate[metric+'_delta_percent']=(aggregate['candidate'][metric]/aggregate['control'][metric]-1)*100
peaks={'CPU':[],'GPU':[]}
for path in run.glob('*.observations.json'):
    for observation in read(path):
        sensors=observation['sensors']
        peaks['CPU'].append(sensors['k10temp/temp1_input']/1000)
        peaks['GPU'].append(sensors['amdgpu/temp1_input']/1000)
assert peaks['CPU']and peaks['GPU']and max(peaks['CPU'])<=100
directory=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
csvpath=directory/'HC-MOE-BALANCED-MODEL8K-R569-SAMPLES.csv'
with csvpath.open('w',newline='')as out:
    writer=csv.DictWriter(out,fieldnames=list(samples[0]),lineterminator='\n');writer.writeheader();writer.writerows(samples)
record=dict(passed=True,state='BALANCED_HC_MODEL8K_QUALIFIED_FULL_CONTEXT_NORMAL_DELIVERY_PENDING',
    label=p['label'],plan_sha256=want,model_inference=True,task_quality_assessed=False,
    original_formats_and_arithmetic_preserved=True,actual_balanced_launches_verified=True,
    unchanged_other_dispatch_geometry_verified=True,whole_loaded_images_verified=True,
    exact_full_output_and_physical_prefix_frontiers=32,measured_frontiers=16,warmup_frontiers=8,
    diagnostic_frontiers=8,all_samples_retained=True,excluded_samples=0,
    context_capacity=p['context'],PP_chunk=2048,TG=128,C1=True,MTP=False,cache='RAM0/liveOFF/SSD0',
    same_executable_and_path=True,same_loaded_module=True,points=review['points'],
    equal_token_aggregate=aggregate,profile_ledgers=review['profile_ledgers'],
    component_latency_change_percent=-1.6774953052303143,
    normal_default_changed=False,full_context_model_gate_pending=True,
    artifact_hashes_verified=v['artifact_hashes_verified'],exact_independent_CPU_replay=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    external_two_scans_pass=True,leases=[],lease_policy='owner-waived-five-fds',ports_verified=False,
    actual_driver_exit=0,frozen_review_exit=strong['independent_review_exit_code'],
    CPU_limit_C=100,sampled_CPU_peak_C=max(peaks['CPU'])if peaks['CPU']else None,
    sampled_GPU_peak_C=max(peaks['GPU'])if peaks['GPU']else None,
    raw_sample_csv=str(csvpath.relative_to(R)),future_grant=False,
    decision='Retain the qualified positive complete-operator mechanism and every original model sample. Full-context and normal automatic delivery remain separate;no minimum-gain cutoff or model-speed prediction.')
path=R/'docs/development/validation/qwen-hc-moe-balanced-model8k-2026-10-29.json';save(path,record)
lines=['<!-- SPDX-License-Identifier: MIT -->','# Balanced HC shared-model comparison — R569','',
    'Same R568 executable/path/module;private balanced OFF/ON. Canonical C1 AR,',
    'PP2048/chunk2048/TG128,original physical corpus,RAM0/liveOFF/SSD0,capacity262273.',
    'Two profiled walks and two process warmups are retained separately from ABBA.',
    'All32complete output/input frontiers and184selected HC producers/profile pass;',
    'other phase/kernel geometry,loaded images and signed timing closure verify.','',
    '| Context | Control PP | Candidate PP | PP change | Control AR | Candidate AR | AR change |',
    '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for x in review['points']:
    lines.append(f"| {x['context']} | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.4f}% | {x['control']['AR']:.4f} | {x['candidate']['AR']:.4f} | {x['AR_delta_percent']:+.4f}% |")
lines+=['',f"Equal-token2K..8K PP {aggregate['control']['PP_tps']:.6f} to {aggregate['candidate']['PP_tps']:.6f} t/s ({aggregate['PP_tps_delta_percent']:+.6f}%);AR {aggregate['AR_tps_delta_percent']:+.6f}%.",
    '[All32warm/measured/diagnostic samples](HC-MOE-BALANCED-MODEL8K-R569-SAMPLES.csv).',
    'Component latency-1.677495%is separate from these model measurements. No task-quality claim.',
    'Full-context and normal automatic delivery remain open;normalR509/R520 and MTPpause stay.',
    '',f"All{v['artifact_hashes_verified']}hashes/exact frozen CPUreplay/external two-scan closure pass.",
    f"Strong`{v['strong_sha256']}`;release`{v['release_sha256']}`.",
    'Leases=[]under waiver;no waived-lock/port check or futuregrant claim.','']
(directory/'HC-MOE-BALANCED-MODEL8K-R569.md').write_text('\n'.join(lines))
c=read(E/'CURRENT.json')
c.update(active_runtime=None,active_gpu_window=None,owned_gpu_work_remaining=False,
    latest_remote_window=dict(label=p['label'],plan_sha256=want,strong_sha256=v['strong_sha256'],
        release_sha256=v['release_sha256'],workload_passed=True,independent_retirement_verified=True,
        actual_launch_exit=0,external_passed=True,status=record['state']),
    current_work='R569 original-model8Kcomparison,all32outputs/inputs,actual balanced calls/full images,frozen review and exact CPUreplay/retirement complete. Review measured PP/TG before a distinct full-context/normal-delivery gate.',
    current_goal_turn_classification='progress: R569 actual original-model comparison and independent replay/closure complete',
    next_action=record['decision'],next_available_safe_action=record['decision'])
c['latest_actual_release']=dict(c['latest_remote_window']);c['r569']=dict(status=record['state'],record=str(path.relative_to(R)),sha256=sha(path),GPU_used=True,normal_default_changed=False)
save(E/'CURRENT.json',c)
logs={str(f.relative_to(H)):dict(sha256=sha(f),base64=base64.b64encode(f.read_bytes()).decode())
      for f in sorted(H.rglob('*'))if f.is_file()and f.suffix in ['.log','.stderr']}
save(H/'logs.raw.json',logs)
print(json.dumps(dict(passed=True,points=record['points'],aggregate=aggregate,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    normal_default_changed=False)),flush=True)
