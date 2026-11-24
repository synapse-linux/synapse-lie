# SPDX-License-Identifier: MIT
"""Canonical128-frontier unprofiled ABBA; timing,physical input and storage gates."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_bytes())


def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def case(root,index,p):
    spec=p['case_specs'][index];stem=str(index)+'-'+spec['name']
    for name,pin in p['staged_sha256'].items():assert sha(root/name)==pin,name
    command=read(root/(stem+'-command.json'));argv=command['argv']
    assert command['same_binary']and command['profiled']is False and command['candidate']is spec['candidate']
    assert command['performance_assessed']is spec['measured']and command['predeclared_process_warmup']is spec['warmup']
    assert not command['quality_assessed']and command['MTP_optimization_paused']
    assert argv[0]==str(root/'fixture-model')and '--mtp'not in argv and p['profiler_used']is False
    flags={'--model':p['model_path'],'--output':str(root/(stem+'.jsonl')),
        '--rope-scaling':'yarn2','--prefill-chunk':'2048','--users':'1','--warmups':'0',
        '--kv-live-session-cache':'off','--suite':'corpus-walk-core','--tokens-file':str(root/'tokens.json'),
        '--ctx-alloc':'262273','--ctx-start':'2048','--ctx-max':'262144','--step-incr':'2048',
        '--gen-tokens':'128','--repetitions':'1','--kv-cache-ram-mb':'0','--restore':'auto'}
    assert len(argv)==2*len(flags)+2 and argv.count('--ignore-eos')==1
    for flag,value in flags.items():assert argv.count(flag)==1 and argv[argv.index(flag)+1]==value,flag
    expected_env=dict(p['fixed_environment'],LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        LIE_DIAG_SSM_Q8_BUFFER='0',LIE_DIAG_SSM_LDS_COLOUR='0',LIE_QWEN_GDN_WINDOW8='0',
        LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',
        LIE_DIAG_IQ2_NARROW_COMMIT='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')),
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT='1'if spec['candidate']else'0',
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS='0')
    assert command['env_delta']==expected_env and 'LIE_DIAG_INDEXER_FLOAT_CARRY'not in expected_env
    ex=read(root/(stem+'-exit.json'))
    assert ex['actual_exit_code']==ex['model_exit_code']==0 and not ex['model_timed_out']and ex['error']is None
    walk=load('retained_canonical_walk',root/'walk-review.py')
    assert p['depths']==list(range(2048,262145,2048))
    points=walk.walk(root,stem,p,None)
    assert len(points)==128
    image=root/(stem+'-images');loaded=read(image/'loaded-codeobjects.json');proof={}
    assert loaded['passed']and loaded['memory_objects_observed']>0
    assert [x['name']for x in loaded['targets']]==['parent','candidate']
    for role,source in spec['loaded_roles'].items():
        expected=root/('expected-'+source+'.hsaco');actual=image/('loaded-'+role+'-storage.hsaco')
        assert sha(expected)==p['expected_images'][source]['sha256']
        assert (image/('expected-'+role+'.hsaco')).read_bytes()==actual.read_bytes()==expected.read_bytes()
        item=next(x for x in loaded['targets']if x['name']==role)
        assert item['expected_prefix_bytes']==item['loaded_storage_bytes']==expected.stat().st_size
        proof[source]=dict(sha256=sha(actual),bytes=actual.stat().st_size)
    inspected=read(root/(stem+'-storage.json'))
    assert inspected['passed']and inspected['path']==p['model_path']and not inspected['persistent_copy_created']
    assert inspected['source_stat']==p['model_assets']['qwen']['stat']
    assert inspected['unencoded_coverage_bytes']==inspected['source_bytes']==102400491520
    assert inspected['source_offset']==44806635520 and inspected['cache_inventory']==p['normal_cache']['inventory_before']
    backing=[];hc=[]
    for line in(root/(stem+'.log')).read_text(errors='replace').splitlines():
        if line.startswith('LIE_QWEN_ROW_STORAGE '):
            backing.append({k:int(v)for k,v in(x.split('=')for x in line.split()[1:])})
        if line.startswith('LIE_HC_UP_PANEL_MODEL '):hc.append(json.loads(line.removeprefix('LIE_HC_UP_PANEL_MODEL ')))
        assert not line.startswith(('LIE_ROW_BACKING_CREATE ','LIE_ROW_BACKING_REJECT '))
    assert backing==[dict(status=2,selected=0,reused=0,bytes=0,copy_ns=0,verify_ns=0,
        scratch_bytes=0,reader_status=0,close_status=0)]
    assert len(hc)==1
    h=hc[0];assert h['state']=='ready'and h['consumer']=='panel'
    assert h['slots']==h['pack_calls']==96 and h['mirror_bytes']==629145600
    assert h['preparation_time_valid']and type(h['preparation_ns'])is int and h['preparation_ns']>0
    for k in ['future_session_bytes','reserve_bytes','observed_available_bytes']:assert type(h[k])is int and h[k]>0
    assert type(h['deferred_scratch_bytes'])is int and h['deferred_scratch_bytes']>=0
    saved=read(root/'reference-frontiers.json');assert [x['context']for x in saved['points']]==p['depths']
    return dict(passed=True,case=spec['name'],candidate=spec['candidate'],points=points,
        loaded_images=proof,original_storage_unchanged=True,HC_preparation=h,
        historical_output_ID_equality_diagnostic=[x['native_output_ids']==y['native_output_ids']for x,y in zip(points,saved['points'],strict=True)],
        performance_assessed=spec['measured'],predeclared_process_warmup=spec['warmup'],quality_assessed=False)


def rates(runs,p):
    measured=[x for x in runs if x['performance_assessed']]
    assert [x['case']for x in measured]==['control-a','candidate-a','candidate-b','control-b']
    results=[]
    for i,depth in enumerate(p['depths']):
        arms={v:[x['points'][i]for x in measured if x['candidate']is v]for v in [False,True]}
        row=dict(context=depth,control={},candidate={},pairs={},all_output_IDs_equal=True)
        for v,points in arms.items():
            assert len(points)==2
            for label,key,n in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
                row['candidate'if v else'control'][label]=2*n*1e9/sum(x[key]for x in points)
        reference=arms[False][0]['native_output_ids']
        row['all_output_IDs_equal']=all(x['native_output_ids']==reference for points in arms.values()for x in points)
        for label,key in [('PP','prefill_ns'),('AR','decode_ns')]:
            pairs=[]
            for suffix in ['a','b']:
                a=next(x for x in measured if x['case']=='control-'+suffix)['points'][i][key]
                b=next(x for x in measured if x['case']=='candidate-'+suffix)['points'][i][key]
                pairs.append(dict(pair=suffix,control_ns=a,candidate_ns=b,throughput_delta_percent=(a/b-1)*100))
            row['pairs'][label]=pairs
            row[label+'_delta_percent']=(row['candidate'][label]/row['control'][label]-1)*100
            row[label+'_positive_pairs']=sum(x['candidate_ns']<x['control_ns']for x in pairs)
        results.append(row)
    return results


def check(root,want):
    assert sha(root/'plan.json')==want;p=read(root/'plan.json')
    assert p['schema']=='synapse-lie.q8-weight-hint-model256k.v1'and p['model_inference']is True
    assert p['normal_default_changed']is False and p['profiler_used']is False
    runs=[case(root,i,p)for i in range(6)];points=rates(runs,p)
    return dict(passed=True,plan_sha256=want,runs=runs,points=points,
        same_binary=True,actual_original_model_frontiers=768,measured_frontiers=512,
        warmup_frontiers=256,all_physical_inputs_and_checkpoint_scopes_verified=True,
        all_actual_loaded_target_images_verified=True,all_original_weight_storage_unchanged=True,
        all_measured_output_IDs_equal=all(x['all_output_IDs_equal']for x in points),output_ID_gate=False,
        all_samples_retained=True,excluded_samples=0,ABBA=True,performance_assessed=True,
        quality_assessed=False,normal_default_changed=False,normal_selected='R790 matched private leaf-only composition',MTP_optimization_paused=True,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2]
    try:out=check(root,want);code=0
    except BaseException as exc:
        out=dict(passed=False,plan_sha256=want,error=repr(exc),traceback=traceback.format_exc(),future_grant=False);code=1
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in ['runs','points']}));raise SystemExit(code)
