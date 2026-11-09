# SPDX-License-Identifier: MIT
"""Matched unprofiled F32 preparation cost; original quality stays separate."""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys

read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def token_digest(tokens):
    """Match core-bench.c ids_hash: ordered uint32 little-endian words."""
    assert type(tokens)is list and all(type(x)is int and 0<=x<248320 for x in tokens)
    return hashlib.sha256(b''.join(struct.pack('<I',x)for x in tokens)).hexdigest()


def frame(events,expected,tokens,mtp,guard):
    counts=collections.Counter(x['event']for x in events)
    assert dict(counts)=={n:1 for n in ('identity','core_ready','input','job','sample','walk_point','kernel_dispatch','complete')}
    one=lambda n:next(x for x in events if x['event']==n)
    assert events[0]==expected and events[-1]==dict(event='complete',exit_code=0)
    inp=one('input');job=one('job');point=one('walk_point');sample=one('sample')
    assert inp['prompt_tokens']==2048 and inp['physical_ids']==tokens[:2048]
    assert inp['physical_ids_sha256']==token_digest(tokens[:2048])
    for key,value in {'prompt_tokens':2048,'prefill_tokens':2048,'output_tokens':128,'prefill_chunk':2048,'prefill_capacity':2048,'prefill_calls':1,'user':0,'rep':0,'warmup':0}.items():
        assert type(job[key])is int and job[key]==value,key
    assert job['finish']=='length' and job['prefill_scope']=='prepared_phase_elapsed'
    assert len(job['output_ids'])==128 and all(type(x)is int and 0<=x<248320 for x in job['output_ids'])
    for key in ['cached_tokens','live_cached_tokens','ssd_cached_tokens','checkpoint_replayed_tokens','checkpoint_payload_bytes','checkpoint_capture_ns','checkpoint_restore_ns']:
        assert type(job[key])is int and job[key]==0,key
    for key in ['cached_tokens','replayed_tokens','snapshot_payload_bytes','checkpoint_capture_ns','checkpoint_restore_ns']:
        assert type(point[key])is int and point[key]==0,key
    assert point['point']==0 and point['prompt_tokens']==point['prefill_tokens']==2048
    assert point['output_tokens']==128 and point['restore_method']=='none'
    assert point['prefill_scope']=='core_sync_elapsed'
    for key in ['prefill_ns','decode_ns']:
        assert type(point[key])is int and point[key]>0
        assert type(job[key])is int and job[key]>0
        assert job['checkpoint_'+key]==point[key]
    assert job['total_ns']>=point['prefill_ns']+point['decode_ns']
    drafts,accepted=job['mtp_drafted_tokens'],job['mtp_accepted_tokens']
    assert type(drafts)is type(accepted)is int and 0<=accepted<=drafts
    assert drafts>0 if mtp else drafts==accepted==0
    assert type(job['decode_calls'])is int and job['decode_calls']>0
    if not mtp:assert job['decode_calls']==128
    prep=sample['preparation'];assert prep['available']and prep['timing_valid']
    assert all(type(prep[k])is int and prep[k]==0 for k in ['tickets','io_outstanding','reader_output_bytes','io_failures'])
    ready=one('core_ready')['kernel_plan'];final=one('kernel_dispatch')['kernel_plan']
    guard.checked_plan(ready,dispatched=False,mtp=mtp)
    guard.checked_plan(final,dispatched=True,mtp=mtp)
    assert ready['fingerprint']==final['fingerprint']
    return dict(context=2048,prefill_ns=point['prefill_ns'],decode_ns=point['decode_ns'],
        job_prepared_phase_ns=job['prefill_ns'],total_ns=job['total_ns'],
        PP=2048e9/point['prefill_ns'],TG=128e9/point['decode_ns'],
        mtp_drafted_tokens=drafts,mtp_accepted_tokens=accepted,
        output_ID_sha256=hashlib.sha256(json.dumps(job['output_ids'],separators=(',',':')).encode()).hexdigest(),
        physical_input_sha256=inp['physical_ids_sha256'],preparation=prep)


def case(root,index,plan):
    spec=plan['case_specs'][index];name=spec['name'];stem=f'{index:02d}-'+name
    command=read(root/(stem+'-command.json'))
    assert command['argv']==plan['case_argv'][name]and command['profiled']is False
    assert command['arm']==spec['arm']and command['mode']==spec['mode']
    assert command['warmup']is spec['warmup']and command['measured']is spec['measured']
    assert command['env_delta']==dict(plan['fixed_environment'],LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')))
    argv=command['argv'];assert argv[0]==plan['model_clients'][spec['arm']]['path']
    assert '--mtp'in argv if spec['mode']=='mtp'else '--mtp'not in argv
    assert not any('rocprof'in value for value in argv)
    assert sha(Path(argv[0]))==plan['model_clients'][spec['arm']]['sha256']
    status=read(root/(stem+'-exit.json'))
    assert status['actual_exit_code']==0 and not status['timed_out']and status['error']is None
    guard=module('unchanged_normal_event_guard',root/'q8-weight-hint-normal-model-gates.py')
    events=[json.loads(x)for x in(root/(stem+'.jsonl')).read_text().splitlines()]
    point=frame(events,plan['expected_identity'][spec['mode']],read(root/'tokens.json'),spec['mode']=='mtp',guard)
    images=module('unchanged_F32_image_guard',root/'model-diagnostic-review.py')
    expected=(root/'expected-small.hsaco').read_bytes()
    assert hashlib.sha256(expected).hexdigest()==plan['expected_small_image_sha256']
    images.loaded_small(root/(stem+'-images'),expected)
    storage=read(root/(stem+'-storage.json'))
    assert storage['passed']and not storage['persistent_copy_created']
    assert storage['source_stat']==plan['model_assets']['qwen']['stat']
    assert storage['cache_inventory']==plan['normal_cache']['inventory_before']
    assert storage['source_bytes']==storage['unencoded_coverage_bytes']==102400491520
    return dict(case=spec['rate_case'],name=name,mode=spec['mode'],arm=spec['arm'],
        candidate=spec['arm']=='original-f32',performance_assessed=spec['measured'],
        predeclared_process_warmup=spec['warmup'],points=[point],
        actual_HSA_small_bytes_verified=True,original_storage_unchanged=True,quality_assessed=False)


def review(root):
    plan=read(root/'plan.json');assert plan['schema']=='lie.original-f32-cost.v1'
    assert not plan['profiler_used']and plan['performance_assessed']and not plan['normal_default_changed']
    for name,pin in plan['staged_sha256'].items():assert sha(root/name)==pin,name
    preflight=read(root/'masked-preflights.json');assert len(preflight)==4
    assert all(x['actual_exit_code']==0 and x['GPU_masked']for x in preflight)
    runs=[case(root,index,plan)for index in range(12)]
    rates=module('unchanged_exact_walk_rates',root/'model_walk_rates.py')
    groups={}
    for mode in ('ar','mtp'):
        selected=[x for x in runs if x['mode']==mode]
        summary=rates.summarize(selected,[2048])
        # The older arithmetic's AR key means decode_ns/128, including here
        # for MTP. Rename only the public label; retain the exact calculation.
        groups[mode]=dict(PP=summary['aggregate']['PP'],TG=summary['aggregate']['AR'],
            pair_deltas=dict(PP=summary['order_pair_delta_percent']['PP'],TG=summary['order_pair_delta_percent']['AR']),
            raw_warmup_and_measured_samples=6,measured_samples=4,
            raw_samples=[dict(name=x['name'],arm=x['arm'],warmup=x['predeclared_process_warmup'],
                **{k:v for k,v in x['points'][0].items()if k!='preparation'})for x in selected])
    return dict(passed=True,plan_sha256=sha(root/'plan.json'),groups=groups,runs=runs,
        original_model_processes=12,measured_processes=8,warmup_processes=4,
        all_actual_small_HSA_bytes_verified=True,all_physical_inputs_and_cache_scopes_verified=True,
        phase_rates_use_core_corpus_walk_point_ns=True,all_samples_retained=True,posthoc_exclusions=0,
        performance_assessed=True,task_quality_assessed=False,model_inference=True,
        normal_default_changed=False,causal_per_kernel_cost_claim=False,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1]);result=dict(passed=False,future_grant=False)
    try:result=review(root)
    except BaseException as error:result['error']=repr(error)
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k not in('groups','runs')}))
    raise SystemExit(0 if result['passed']else 1)
