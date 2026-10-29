# SPDX-License-Identifier: MIT
"""Publish the complete frozen model curve only after verified retirement."""
import base64
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')


def main():
    plan=read(H/'window-plan.json');want=sha(H/'window-plan.json');root=H/plan['label']
    v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json')
    driver=read(H/'actual-window-driver-result.json');external=read(H/'external-check.json')
    assert v['passed']and replay['passed']and v['external_passed']and external['passed']
    assert replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
    assert driver['actual_child_exit_code']==v['actual_launch_exit']==0
    assert not driver['timeout']and driver['error']is None
    assert all(x['actual_exit_code']==0 for x in read(H/'collection-replay-exits.json'))
    strong=read(root/'strong-closure.json');release=read(root/'release.json')
    review=read(root/'independent-review.json')
    assert strong['passed']and release['passed']and review['passed']
    assert sha(root/'plan.json')==review['plan_sha256']==replay['plan_sha256']==want
    assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
    assert len(external['scans'])==2
    assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
    for name,digest in strong['artifact_hashes'].items():
        source=R/plan['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else root/name
        assert sha(source)==digest,name
    assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==replay['artifact_hashes_verified']
    assert review['actual_original_model_frontiers']==770
    assert review['actual_buffer_ssm_launches_verified']and review['unchanged_other_dispatch_geometry_verified']
    assert review['all_physical_prefixes_and_full_native_outputs_checked']and review['loaded_selected_whole_images_verified']
    assert len(review['profiles'])==2 and all(x['target_calls']==9216 for x in review['profiles'])
    assert all(x['closure_residual_ns']==0 for x in review['profile_ledgers'])
    assert read(H/'model-tables-checks.json')['passed']
    assert read(H/'model-tables-checks.json')['source_sha256']==sha(H/'model-tables.py')
    spec=importlib.util.spec_from_file_location('full_tables',H/'model-tables.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    data=m.tables(review,plan)
    base=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    table=base/'SSM-Q8-BUFFER-MODEL256K-R580-SAMPLES.csv'
    with table.open('w',newline='')as out:
        writer=csv.DictWriter(out,fieldnames=list(data['samples'][0]),lineterminator='\n')
        writer.writeheader();writer.writerows(data['samples'])
    assert b'\r'not in table.read_bytes()
    diagnostics=[]
    for index,profile in enumerate(review['profiles']):
        assert profile['candidate']is bool(index)
        file=root/(str(index)+'-'+plan['cases'][index]+'.jsonl')
        events=[json.loads(line)for line in file.read_text().splitlines()]
        points=[x for x in events if x['event']=='walk_point']
        assert len(points)==1
        diagnostics.append(dict(case=profile['case'],candidate=profile['candidate'],
            whole_prompt_tokens=262144,output_tokens=1,scope='whole-prefix diagnostic;not PP2048 throughput',
            client_prefill_ns=points[0]['prefill_ns'],client_decode_ns=points[0]['decode_ns'],
            target_kernel_ns=profile['target_ns'],target_calls=9216,
            PP_intervals=profile['prefill'],AR_intervals=profile['decode'],
            performance_assessed=False))
    thermal=[]
    for path in root.glob('*.observations.json'):thermal+=read(path)
    cpu=max(x['sensors']['k10temp/temp1_input']for x in thermal)/1000
    gpu=max(x['sensors']['amdgpu/temp1_input']for x in thermal)/1000
    assert cpu<=100
    record=dict(passed=True,state='SSM_Q8_BUFFER_FULL256K_MODEL_QUALIFIED_NORMAL_ADMISSION_UNDECIDED',
        label=plan['label'],plan_sha256=want,original_model_inference=True,task_quality_assessed=False,
        original_formats_and_arithmetic_preserved=True,control_saved_selected_R509=True,complete_model_integration_overhead_included=True,same_binary_comparison=False,
        actual_buffer_ssm_launches_verified=True,whole_loaded_images_verified=True,
        unchanged_other_dispatch_geometry_verified=True,full_output_input_frontiers=770,
        measured_frontiers=512,warmup_frontiers=256,diagnostic_frontiers=2,
        measured_samples_excluded=0,all_warm_and_slow_samples_retained=True,
        PP2048=True,chunk2048=True,TG128=True,C1_AR=True,MTP=False,
        cache='RAM0/liveOFF/SSD0',capacity=262273,points=data['points'],
        equal_token_aggregate=data['equal_token_aggregate'],aggregate_pairs=data['aggregate_pairs'],
        diagnostics=diagnostics,diagnostic_profile_ledgers=review['profile_ledgers'],
        component_latency_change_percent=-0.6891768979483515,minimum_gain_cutoff=None,
        normal_default_changed=False,automatic_admission_decision_pending=True,
        exact_frozen_CPU_replay=True,artifact_hashes_verified=v['artifact_hashes_verified'],
        strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
        released_at=release['released_at'],external_two_scans_pass=True,
        leases=[],lease_policy='owner-waived-five-fds',ports_verified=False,future_grant=False,
        sampled_CPU_peak_C=cpu,sampled_GPU_peak_C=gpu,CPU_limit_C=100,
        report=str((base/'SSM-Q8-BUFFER-MODEL256K-R580.md').relative_to(R)),
        sample_CSV=str(table.relative_to(R)),table_source_sha256=sha(H/'model-tables.py'),
        model_table_CPU_checks_sha256=sha(H/'model-tables-checks.json'))
    destination=R/'docs/development/validation/qwen-ssm-q8-buffer-model256k-2026-10-29.json'
    save(destination,record)
    lines=['<!-- SPDX-License-Identifier: MIT -->','# SSM Q8 buffer complete model curve — R580','',
        'Saved selected R509 control versus R579 candidate;complete integration overhead included.',
        'Original corpus,C1 AR,PP2048/chunk2048/TG128,RAM0/liveOFF/SSD0,capacity262273.',
        'Both full-process warmups and every measured sample remain. Separate',
        'whole256K/TG1profiles verify dispatch;their times are not PP2048 throughput.',
        'All770output/input frontiers,9216selected SSM projection/convolution calls/profile,whole images,',
        'unchanged other phase geometry and exact signed timing closure pass.','',
        '| Context | Control PP | Candidate PP | PP change | Control AR | Candidate AR | AR change |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in data['points']:
        lines.append(f"| {row['context']} | {row['control']['PP']:.3f} | {row['candidate']['PP']:.3f} | {row['PP_delta_percent']:+.4f}% | {row['control']['AR']:.4f} | {row['candidate']['AR']:.4f} | {row['AR_delta_percent']:+.4f}% |")
    a=data['equal_token_aggregate']
    lines+=['',f"Equal-token whole-curve PP {a['control']['PP']:.6f} to {a['candidate']['PP']:.6f} t/s ({a['PP_delta_percent']:+.6f}%);AR {a['control']['AR']:.6f} to {a['candidate']['AR']:.6f} t/s ({a['AR_delta_percent']:+.6f}%).",'',
        '[All768warm/measured walk samples](SSM-Q8-BUFFER-MODEL256K-R580-SAMPLES.csv).',
        'The two complete-prompt diagnostic records stay separate in the result JSON.',
        'These are measured model rates;the prior component latency benefit is separate.',
        'No arbitrary minimum-gain or fitted context cutoff is applied. Automatic',
        'normal admission requires a separate assessment of all cells and guards.',
        'No task-quality or physical-bandwidth/occupancy claim. Normal R509/R520',
        'and MTPpause remain until that decision.','',
        f"All{v['artifact_hashes_verified']}hashes and exact frozen CPUreplay/two external scans pass.",
        f"Strong`{v['strong_sha256']}`;release`{v['release_sha256']}`.",
        f"Sampled CPU/GPU{cpu:.3f}/{gpu:.3f}C,CPUlimit100C.",
        'Leases=[]under waiver;no waived-lock or port-check claim. No futuregrant.','']
    (base/'SSM-Q8-BUFFER-MODEL256K-R580.md').write_text('\n'.join(lines))
    c=read(E/'CURRENT.json')
    finished=dict(label=plan['label'],plan_sha256=want,strong_sha256=v['strong_sha256'],
        release_sha256=v['release_sha256'],workload_passed=True,
        independent_retirement_verified=True,actual_launch_exit=0,external_passed=True,status=record['state'])
    c.update(active_runtime=None,active_gpu_window=None,owned_gpu_work_remaining=False,
        latest_release=finished,latest_actual_release=finished,latest_remote_window=finished,
        current_work='R580 full256Kmodel qualification,all770frontiers/actual SSM buffer calls/whole images and exact CPUreplay/closure complete. Assess all128measured cells/paired signs before normal admission.',
        current_goal_turn_classification='progress: R570 full-context original-model measurement and independent qualification complete',
        next_action='Assess the complete R580curve and paired/resource/AR guards;retain every small demonstrated benefit without a minimum-gain cutoff. No automatic promotion from a single favorable context.')
    c['r580']=dict(status=record['state'],record=str(destination.relative_to(R)),sha256=sha(destination),
                   GPU_used=True,normal_default_changed=False)
    save(E/'CURRENT.json',c)
    logs={str(p.relative_to(H)):dict(sha256=sha(p),base64=base64.b64encode(p.read_bytes()).decode())
          for p in sorted(H.rglob('*'))if p.is_file()and p.suffix in ['.log','.stderr']}
    save(H/'result-logs.raw.json',logs)
    print(json.dumps(dict(passed=True,equal_token_aggregate=a,
        artifact_hashes_verified=v['artifact_hashes_verified'],strong_sha256=v['strong_sha256'],
        release_sha256=v['release_sha256'],normal_admission_pending=True)),flush=True)


if __name__=='__main__':main()
