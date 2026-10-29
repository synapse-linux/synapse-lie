# SPDX-License-Identifier: MIT
"""Publish normal SSM delivery after exact review, retirement and raw-time checks."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

H=Path(__file__).resolve().parent; R=H.parents[2]; E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda path:json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def put(path,data):
    with path.open('x')as stream:stream.write(json.dumps(data,indent=2)+'\n')

def equal(a,b):
    assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10),(a,b)

def main():
    p=read(H/'window-plan.json');want=sha(H/'window-plan.json');run=H/p['label']
    assert want==(H/'window-plan.sha256').read_text().strip()
    v=read(H/'verification.json')
    replay,external,driver=[read(H/n)for n in ['independent-exact-CPU-replay.json',v['external_record'],'actual-window-driver-result.json']]
    assert v['passed']and v['external_passed']and external['passed']and replay['passed']
    assert replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
    assert driver['actual_child_exit_code']==v['actual_launch_exit']==0
    assert not driver['timeout']and driver['error']is None
    strong,release,review=[read(run/n)for n in ['strong-closure.json','release.json','independent-review.json']]
    assert strong['passed']and release['passed']and review['passed']
    assert sha(run/'plan.json')==strong['plan_sha256']==release['plan_sha256']==review['plan_sha256']==want
    assert sha(run/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
    assert sha(run/'release.json')==v['release_sha256']==external['release_sha256']
    assert len(external['scans'])==2
    assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
    assert p['leases']==[]and p['lease_policy']=='owner-waived-five-fds'and not release['future_grant']
    for name,digest in strong['artifact_hashes'].items():
        path=R/p['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else run/name
        assert sha(path)==digest,name
    assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==replay['artifact_hashes_verified']
    for key in ['source_sha256','analysis_source_sha256']:
        for name,digest in p[key].items():assert sha(R/name)==digest,name
    assert review['actual_original_model_frontiers']==26 and review['measured_frontiers']==16
    assert review['predeclared_warmup_frontiers']==8 and review['diagnostic_frontiers']==2
    for key in ['all_physical_prefixes_and_full_native_outputs_checked','actual_buffer_ssm_launches_verified',
                'unchanged_other_dispatch_geometry_verified','loaded_selected_whole_images_verified']:
        assert review[key],key
    assert p['candidate_is_normal_default']and p['variant_environment_by_arm']=={'OFF':'0','ON':'0'}
    assert p['control_binary_sha256']!=p['candidate_binary_sha256']
    prep=read(R/p['base_preparation_receipt'])
    assert sha(R/p['base_preparation_receipt'])==p['build_receipt_sha256']
    assert prep['normal_has_no_private_environment_override']and prep['shared_bench_server_captured_fatbin']
    accepted=read(E/'r580-ssm-q8-buffer-model256k/decision.json')
    assert accepted['passed']and accepted['accepted_for_normal_prefill_delivery']
    old=E/'r513-hc-moe-normal8k/publish-result.py'
    old_receipt=read(R/'docs/development/validation/qwen-hc-moe-normal8k-2026-10-28.json')
    assert sha(old)==old_receipt['publisher_sha256']
    spec=importlib.util.spec_from_file_location('retained_four_frontier_tables',old)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    rows,samples=m.throughput(review);totals=m.aggregate(review)
    for row in rows:
        del row['OFF_carry_selected'],row['ON_carry_selected']
        row.update(control_selected_R509=True,candidate_automatic_R584=True)
    for row in samples:row['candidate']=row.pop('carry_arm')
    # Independent extraction from hash-verified raw events, not reviewer summaries.
    raw={};raw_hashes={}
    for index,specification in enumerate(p['case_specs']):
        if specification['profiled']:continue
        path=run/(str(index)+'-'+specification['name']+'.jsonl');raw_hashes[path.name]=sha(path)
        assert raw_hashes[path.name]==strong['artifact_hashes'][path.name]
        points=[x for x in map(json.loads,path.read_text().splitlines())if x.get('event')=='walk_point']
        assert[x['prompt_tokens']for x in points]==[2048,4096,6144,8192]
        assert[x['point']for x in points]==list(range(4))
        for point in points:
            assert point['prefill_tokens']==2048 and point['output_tokens']==128
            assert point['prefill_scope']=='core_sync_elapsed'
            raw[(specification['name'],point['prompt_tokens'])]=point
    assert len(raw)==len(samples)==24
    for sample in samples:
        point=raw[(sample['case'],sample['context'])]
        assert sample['prefill_ns']==point['prefill_ns']and sample['decode_ns']==point['decode_ns']
        equal(sample['PP_tps'],2048e9/point['prefill_ns']);equal(sample['AR_tps'],128e9/point['decode_ns'])
    for row in rows:
        context=row['context']
        for phase,field,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
            for arm,kind in [('OFF','control'),('ON','candidate')]:
                times=[raw[(kind+'-'+pair,context)][field]for pair in ['a','b']]
                equal(row[arm+'_'+phase+'_tps'],2*tokens*1e9/sum(times))
                equal(row[arm+'_'+phase+'_min'],min(tokens*1e9/time for time in times))
                equal(row[arm+'_'+phase+'_max'],max(tokens*1e9/time for time in times))
    for phase,field,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
        for kind,role in [('control','control_tps'),('candidate','candidate_tps')]:
            times=[value[field]for(key,_),value in raw.items()if key in [kind+'-a',kind+'-b']]
            assert len(times)==8;equal(totals[phase][role],8*tokens*1e9/sum(times))
        for index,pair in enumerate(['a','b']):
            a=sum(raw[('control-'+pair,depth)][field]for depth in [2048,4096,6144,8192])
            b=sum(raw[('candidate-'+pair,depth)][field]for depth in [2048,4096,6144,8192])
            equal(totals[phase]['paired_delta_percent'][index],(a/b-1)*100)
    assert len(review['profiles'])==2 and len(review['profile_ledgers'])==1
    for index,profile in enumerate(review['profiles']):
        assert profile['candidate']is bool(index)and profile['target_calls']==288
        assert profile['depth']==8192 and len(profile['chunks'])==4
        assert all(c['projection_calls']==c['boundary_calls']==36 and c['buffer_selected']is bool(index)for c in profile['chunks'])
    assert review['profile_ledgers'][0]['closure_residual_ns']==0
    observations=[x for path in run.glob('*.observations.json')for x in read(path)]
    cpu=max(value/1000 for x in observations for key,value in x['sensors'].items()if key.startswith('k10temp/temp')and key.endswith('_input'))
    gpu=max(value/1000 for x in observations for key,value in x['sensors'].items()if key.startswith('amdgpu/temp')and key.endswith('_input'))
    assert cpu<=100
    stem='SSM-Q8-BUFFER-NORMAL8K-R586';outputs=[D/(stem+suffix+'.csv')for suffix in ['', '-SAMPLES']]
    report=D/(stem+'.md');record=R/'docs/development/validation/qwen-ssm-q8-buffer-normal8k-2026-10-30.json'
    for path in outputs+[report,record,H/'result-timing-checks.json']:assert not path.exists(),path
    for path,data in zip(outputs,[rows,samples],strict=True):m.base.write_csv(path,data)
    checks=dict(passed=True,GPU_used=False,raw_timing_points_checked=24,measured_points=16,
        warmup_points=8,all_four_contexts_and_paired_sums_independently_checked=True,
        no_sample_excluded=True,retained_four_cell_publication_arithmetic_sha256=sha(old),
        raw_JSONL_sha256=raw_hashes,publisher_sha256=sha(Path(__file__)))
    put(H/'result-timing-checks.json',checks)
    summary=dict(cells=4,equal_token=totals,PP_both_pairs_positive=sum(x['PP_positive_pairs']==2 for x in rows),
        PP_both_pairs_negative=sum(x['PP_positive_pairs']==0 for x in rows),CPU_peak_C=cpu,GPU_peak_C=gpu)
    lines=['<!-- SPDX-License-Identifier: MIT -->','# Automatic normal SSM delivery — R586','',
        'Saved selected R509 versus automatic normal R584. Both private overrides OFF.',
        'Original shared-core corpus walk;C1 AR/noMTP,PP2048/chunk2048/TG128,',
        '2/4/6/8K,capacity262273,RAM0/liveOFF/SSD0,original temporary-prefix accounting.',
        'Two full-process warmups precede four measured ABBA walks;all samples retained.','',
        '| Context | Control PP | Automatic PP | PP change | Control AR | Automatic AR | AR change | PP positive pairs |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:lines.append('| {context} | {OFF_PP_tps:.3f} | {ON_PP_tps:.3f} | {PP_delta_percent:+.4f}% | {OFF_AR_tps:.4f} | {ON_AR_tps:.4f} | {AR_delta_percent:+.4f}% | {PP_positive_pairs}/2 |'.format(**row))
    for phase in ['PP','AR']:
        a=totals[phase];lines+=['',f"Equal-token {phase}: {a['control_tps']:.6f} to {a['candidate_tps']:.6f} tok/s ({a['delta_percent']:+.6f}%).",
            f"Aggregate paired changes: {a['paired_delta_percent'][0]:+.6f}% / {a['paired_delta_percent'][1]:+.6f}%."]
    lines+=['','## Qualification and limits','',
        'All26physical-prefix/full output frontiers and24complete128-ID walk vectors pass.',
        'Separate8K/TG1traces verify144automatic buffer projections and144unchanged',
        'convolution boundaries;control retains144native projections. Other reached',
        'phase/count/geometry,complete loaded images and signed kernel/gap closure pass.',
        'Instrumented timing is not substituted for unprofiled throughput.',
        'Bench/server/captured share the qualified C17owner/fatbin;no new HTTP run.',
        'Native AR dispatch is unchanged;observed AR differences are guards,not a causal gain.',
        'No task-quality or measured DRAM bandwidth/occupancy claim;MTP remains paused.',
        'Full256K R580 comparison and numerical body are reused,not rerun here.','',
        f"All{v['artifact_hashes_verified']}collected hashes,exact frozen CPUreplay and two external scans pass.",
        f"Strong`{v['strong_sha256']}`;release`{v['release_sha256']}`.",
        f"Sampled CPU/GPU{cpu:.3f}/{gpu:.3f}C;CPUlimit100C. Leases=[]under waiver;no lock/port claim or futuregrant.",
        'Automatic selection decision is recorded separately after reviewing all signed guards.','']
    with report.open('x')as stream:stream.write('\n'.join(lines))
    result=dict(passed=True,state='NORMAL_SSM_DELIVERY_QUALIFIED_DECISION_PENDING',label=p['label'],plan_sha256=want,
        original_model_inference=True,all_full_outputs_and_physical_prefixes_verified=True,
        automatic_normal_variant_launch_verified=True,private_override_OFF_in_both_arms=True,
        complete_loaded_images_verified=True,unchanged_other_dispatch_geometry_verified=True,
        same_accepted_numerical_body=True,complete_model_overhead_included=True,
        actual_frontiers=26,warmup_frontiers=8,measured_frontiers=16,diagnostic_frontiers=2,
        full_unprofiled_output_vectors=24,all_warm_and_slow_samples_retained=True,summary=summary,points=rows,
        diagnostic_profiles=review['profiles'],diagnostic_profile_ledger=review['profile_ledgers'][0],
        exact_saved_review_reproduced=True,raw_timing_independent_check=checks,
        strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
        artifact_hashes_verified=v['artifact_hashes_verified'],external_two_scans_pass=True,
        normal_selected_artifact_changed=False,ordinary_AR_dispatch_unchanged=True,
        new_precision_narrowing=False,task_quality_assessed=False,MTP_optimization_paused=True,
        HTTP_qualification_new=False,broader_targets_open=True,leases=[],lease_policy=p['lease_policy'],future_grant=False,
        sample_CSV=str(outputs[1].relative_to(R)),report=str(report.relative_to(R)),
        published_sha256={str(path.relative_to(R)):sha(path)for path in outputs+[report]},publisher_sha256=sha(Path(__file__)))
    put(record,result)
    print(json.dumps(dict(passed=True,receipt=str(record.relative_to(R)),points=rows,summary=summary)))

if __name__=='__main__':main()
