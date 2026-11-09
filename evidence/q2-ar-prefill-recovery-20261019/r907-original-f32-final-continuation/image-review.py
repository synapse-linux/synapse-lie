# SPDX-License-Identifier: MIT
"""Actual original-F32 model consumers; no task-quality or throughput claim."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def loaded_small(images,expected):
    report=read(images/'loaded-codeobjects.json')
    assert report['passed']and report['memory_objects_observed']>0
    assert [x['name']for x in report['targets']]==['parent','candidate']
    for row in report['targets']:
        assert row['expected_prefix_bytes']==row['loaded_storage_bytes']==len(expected)
        assert (images/('expected-'+row['name']+'.hsaco')).read_bytes()==expected
        assert (images/('loaded-'+row['name']+'-storage.hsaco')).read_bytes()==expected


def small_trace(rows,mtp):
    assert rows and all(int(x['End_Timestamp'])>int(x['Start_Timestamp'])for x in rows)
    router=alpha=half_target=0;f32_names=set();blas=set()
    for row in rows:
        name=row['Kernel_Name'];grid=int(row['Grid_Size_X']);threads=int(row['Workgroup_Size_X'])
        if 'SmallGemmKernel<'in name:
            if re.search(r'WeightType\)0,',name):
                if grid==16512 and threads==128:router+=1;f32_names.add(name)
                if grid==3072 and threads==128:alpha+=1;f32_names.add(name)
            elif re.search(r'WeightType\)1,',name)and grid in(16512,3072)and threads==128:
                half_target+=1
        if name.startswith('Cijk_')and'_SB_'in name:blas.add(name)
    assert router>0 and alpha>0 and half_target==0 and blas
    if not mtp:assert router==192 and alpha==144
    assert f32_names and all('WeightType)0,'in x for x in f32_names)
    return router,alpha,half_target,f32_names,blas


def case(root,index,plan):
    spec=plan['case_specs'][index];mode=spec['mode'];mtp=mode=='mtp';stem=str(index)+'-'+mode
    command=read(root/(stem+'-command.json'))
    assert command['argv']==plan['case_argv'][mode]
    assert command['env_delta']==dict(plan['fixed_environment'],LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')))
    status=read(root/(stem+'-exit.json'))
    assert status['actual_exit_code']==0 and not status['timed_out'] and status['error']is None
    events=[json.loads(line)for line in(root/(stem+'.jsonl')).read_text().splitlines()]
    s=importlib.util.spec_from_file_location('unchanged_normal_event_guard',root/'q8-weight-hint-normal-model-gates.py')
    guard=importlib.util.module_from_spec(s);s.loader.exec_module(guard)
    # This exact guard already covers the original core/physical-ID/MTP/cache/
    # warmup/shape contract. The changed F32 kernel census is checked below.
    host=guard.host_events(events,mtp=mtp,expected_identity=plan['expected_identity'][mode],
        expected_physical_ids=read(root/'tokens.json')[:8192],expected_input_sha256=plan['input_prefix_sha256'])
    job=guard.one(events,'job');sample=guard.one(events,'sample')
    assert isinstance(sample.get('preparation'),dict)
    assert sample['preparation']['io_failures']==0
    images=root/(stem+'-images')
    expected=(root/'expected-small.hsaco').read_bytes()
    assert hashlib.sha256(expected).hexdigest()==plan['expected_small_image_sha256']
    loaded_small(images,expected)
    traces=list((root/(stem+'-profile')).rglob('*kernel_trace.csv'));assert len(traces)==1
    with traces[0].open(newline='')as stream:rows=list(csv.DictReader(stream))
    router,alpha,half_target,f32_names,blas=small_trace(rows,mtp)
    memory=read(root/(stem+'-memory.json'))
    assert memory['samples']>0 and memory['foreign_processes_read']==0
    storage=read(root/(stem+'-storage.json'))
    assert storage['passed']and not storage['persistent_copy_created']
    assert storage['source_stat']==plan['model_assets']['qwen']['stat']
    assert storage['cache_inventory']==plan['normal_cache']['inventory_before']
    assert storage['source_bytes']==storage['unencoded_coverage_bytes']==102400491520
    return dict(passed=True,mode=mode,host=host,source_shape_router_small_calls=router,
        source_shape_alpha_beta_small_calls=alpha,F16_small_target_calls=half_target,
        reached_F32_small_symbols=sorted(f32_names),reached_F32_BLAS_symbols=sorted(blas),
        HSA_loaded_small_image_bytes_exact=True,HSA_loaded_small_image_sha256=plan['expected_small_image_sha256'],
        distinct_HSA_small_images=1,all_runtime_libraries_and_BLAS_images_captured=False,
        all_prepared_stack_values_individually_read_back=False,
        actual_MTP_drafted_tokens=job['mtp_drafted_tokens'],actual_MTP_accepted_tokens=job['mtp_accepted_tokens'],
        actual_output_count=len(job['output_ids']),output_ID_sha256=hashlib.sha256(json.dumps(job['output_ids'],separators=(',',':')).encode()).hexdigest(),
        memory=memory,original_weight_storage_unchanged=True,trace_sha256=sha(traces[0]),model_inference=True,
        performance_assessed=False,task_quality_assessed=False)


def review(root):
    plan=read(root/'plan.json');assert plan['schema']=='lie.original-f32-model-diagnostic.v1'
    assert sha(Path(plan['model_client']))==plan['model_client_sha256']
    for name,pin in plan['staged_sha256'].items():assert sha(root/name)==pin,name
    preflight=read(root/'masked-preflights.json')
    assert len(preflight)==2 and all(x['actual_exit_code']==0 and x['GPU_masked']for x in preflight)
    result=[case(root,i,plan)for i in range(2)]
    return dict(passed=True,plan_sha256=sha(root/'plan.json'),case_results=result,
        actual_AR_and_MTP_original_F32_consumers_observed=True,
        HSA_loaded_small_image_bytes_verified=True,complete_dynamic_runtime_custody=False,
        complete_prepared_weight_payload_readback=False,model_inference=True,
        performance_assessed=False,task_quality_assessed=False,normal_default_changed=False,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1]);result=dict(passed=False,future_grant=False)
    try:result=review(root)
    except BaseException as error:result['error']=repr(error)
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='case_results'}))
    raise SystemExit(0 if result['passed']else 1)
