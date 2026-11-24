# SPDX-License-Identifier: MIT
"""Exact model inputs/protocol,actual trace and full loaded-module identities."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def case(root,index,p):
    spec=p['case_specs'][index];stem=str(index)+'-'+spec['name'];depth=spec['maximum'];tg=spec['tg']
    for name,pin in p['staged_sha256'].items():assert sha(root/name)==pin,name
    command=read(root/(stem+'-command.json'));argv=command['argv']
    assert command['same_binary']and command['profiled']and command['candidate']is spec['candidate']
    assert not command['performance_assessed']and not command['quality_assessed']and command['MTP_optimization_paused']
    assert argv[:8]==[p['profiler_path'],'--kernel-trace','--hip-trace','--output-format','csv',
        '--output-directory',str(root/(stem+'-profile')),'--']
    argv=argv[8:];assert argv[0]==str(root/'fixture-model')and '--mtp'not in argv
    flags={'--model':p['model_path'],'--output':str(root/(stem+'.jsonl')),
        '--rope-scaling':'yarn2','--prefill-chunk':'2048','--users':'1','--warmups':'0',
        '--kv-live-session-cache':'off','--suite':'corpus-walk-core','--tokens-file':str(root/'tokens.json'),
        '--ctx-alloc':'262273','--ctx-start':str(depth),'--ctx-max':str(depth),'--step-incr':'2048',
        '--gen-tokens':str(tg),'--repetitions':'1','--kv-cache-ram-mb':'0','--restore':'auto'}
    assert len(argv)==2*len(flags)+2 and argv.count('--ignore-eos')==1
    for flag,value in flags.items():assert argv.count(flag)==1 and argv[argv.index(flag)+1]==value,flag
    expected_env=dict(p['fixed_environment'],LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        LIE_DIAG_SSM_Q8_BUFFER='0',LIE_DIAG_SSM_LDS_COLOUR='0',LIE_QWEN_GDN_WINDOW8='0',
        LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',
        LIE_DIAG_IQ2_NARROW_COMMIT='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')),
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT='1'if spec['candidate']else'0',
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS='1')
    assert command['env_delta']==expected_env
    assert 'LIE_DIAG_INDEXER_FLOAT_CARRY'not in command['env_delta']
    ex=read(root/(stem+'-exit.json'))
    assert ex['actual_exit_code']==ex['model_exit_code']==0 and not ex['model_timed_out']and ex['error']is None
    rows=[json.loads(line)for line in(root/(stem+'.jsonl')).read_text().splitlines()]
    assert rows[-1]==dict(event='complete',exit_code=0)and rows[0]==p['expected_identity'][str(depth)]
    one=lambda name:[x for x in rows if x['event']==name]
    jobs,points,inputs=one('job'),one('walk_point'),one('input')
    assert len(jobs)==len(points)==len(inputs)==1
    tokens=read(root/'tokens.json');assert len(tokens)==262144 and inputs[0]['physical_ids']==tokens[:depth]
    assert inputs[0]['physical_ids_sha256']==p['input_prefix_sha256'][str(depth)]
    j=jobs[0];assert j['prompt_tokens']==j['prefill_tokens']==depth and j['output_tokens']==tg
    assert len(j['output_ids'])==tg and all(type(x)is int and 0<=x<248320 for x in j['output_ids'])
    assert j['finish']=='length'and j['prefill_calls']==depth//2048 and j['decode_calls']==tg
    for key in ('cached_tokens','live_cached_tokens','ssd_cached_tokens','checkpoint_replayed_tokens',
                'mtp_drafted_tokens','mtp_accepted_tokens'):
        assert j[key]==0,key
    for key in ('prefill_ns','decode_ns'):assert type(j[key])is int and j[key]>0
    image=root/(stem+'-images');loaded=read(image/'loaded-codeobjects.json')
    assert loaded['passed']and loaded['memory_objects_observed']>0
    assert [x['name']for x in loaded['targets']]==['parent','candidate']
    loaded_proof={}
    for role,source in spec['loaded_roles'].items():
        expected=root/('expected-'+source+'.hsaco');actual=image/('loaded-'+role+'-storage.hsaco')
        assert sha(expected)==p['expected_images'][source]['sha256']
        assert (image/('expected-'+role+'.hsaco')).read_bytes()==expected.read_bytes()
        assert actual.read_bytes()==expected.read_bytes()
        item=next(x for x in loaded['targets']if x['name']==role)
        assert item['expected_prefix_bytes']==item['loaded_storage_bytes']==expected.stat().st_size
        loaded_proof[source]=dict(sha256=sha(actual),bytes=actual.stat().st_size)
    inspected=read(root/(stem+'-storage.json'))
    assert inspected['passed']and inspected['path']==p['model_path']and not inspected['persistent_copy_created']
    assert inspected['source_stat']==p['model_assets']['qwen']['stat']
    assert inspected['unencoded_coverage_bytes']==inspected['source_bytes']==102400491520
    assert inspected['source_offset']==44806635520
    assert inspected['cache_inventory']==p['normal_cache']['inventory_before']
    backing=[]
    for line in(root/(stem+'.log')).read_text(errors='replace').splitlines():
        if line.startswith('LIE_QWEN_ROW_STORAGE '):
            backing.append({k:int(v)for k,v in(x.split('=')for x in line.split()[1:])})
        assert not line.startswith(('LIE_ROW_BACKING_CREATE ','LIE_ROW_BACKING_REJECT '))
    assert backing==[dict(status=2,selected=0,reused=0,bytes=0,copy_ns=0,verify_ns=0,
        scratch_bytes=0,reader_status=0,close_status=0)]
    traces=list((root/(stem+'-profile')).rglob('*_kernel_trace.csv'));assert len(traces)==1
    oracle=load('q8_hint_model_trace',root/'q8-weight-hint-model-trace.py')
    raw_rows=oracle.shared.load(traces[0])
    proof=oracle.check(raw_rows,spec['candidate'])
    assert oracle.normalized(proof)==read(root/'reference-census.json')
    apis=list((root/(stem+'-profile')).rglob('*_hip_api_trace.csv'));assert len(apis)==1
    graph=oracle.graph_api(apis[0],raw_rows,spec['candidate'])
    submissions=[json.loads(line)for line in(root/(stem+'.log')).read_text(errors='replace').splitlines()
        if line.startswith('{"event":"q8_weight_cache_hint_model"')]
    assert len(submissions)==1
    submission=submissions[0];assert submission['selected']is spec['candidate'] and submission['failed_submissions']==0
    assert submission['hint_submissions']>0 if spec['candidate']else submission['hint_submissions']==0
    assert submission['native_submissions']==0 if spec['candidate']else submission['native_submissions']>0
    return dict(passed=True,case=spec['name'],depth=depth,tg=tg,candidate=spec['candidate'],
        physical_input_verified=True,output_ids=j['output_ids'],loaded_images=loaded_proof,
        trace=proof,graph_API=graph,host_submissions=submission,
        host_submission_counts_are_not_GPU_replay_counts=True,
        original_weight_storage_unchanged=True,performance_assessed=False,quality_assessed=False)


def check(root,want):
    assert sha(root/'plan.json')==want;p=read(root/'plan.json')
    assert p['schema']=='synapse-lie.q8-weight-hint-model-route.v1'and p['model_inference']is True
    assert p['performance_assessed']is False and p['normal_default_changed']is False
    results=[case(root,i,p)for i in range(2)]
    oracle=load('q8_hint_model_trace',root/'q8-weight-hint-model-trace.py')
    pair=oracle.compare(results[0]['trace'],results[1]['trace'])
    return dict(passed=True,plan_sha256=want,case_results=results,profile_pair=pair,
        actual_model_hint_launch_verified=True,exact_hint_calls=192,
        actual_prefill_native_fallback_verified=True,
        exact_target_loaded_images_verified=True,all_other_kernel_counts_geometry_unchanged=True,
        actual_capture_replay_API_verified=all(x['graph_API']['passed']for x in results),
        actual_eager_Q8_observed=all(x['graph_API']['actual_eager_Q8_observed']for x in results),
        Q8_after_graph_replay_API_observed=all(x['graph_API']['actual_graph_replay_and_Q8_observed']for x in results),
        exact_graph_node_membership_verified=False,
        physical_original_inputs_verified=True,
        output_ID_equality_diagnostic=results[0]['output_ids']==results[1]['output_ids'],
        output_ID_gate=False,quality_assessed=False,model_inference=True,
        performance_assessed=False,normal_default_changed=False,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2]
    try:out=check(root,want);code=0
    except BaseException as exc:
        out=dict(passed=False,plan_sha256=want,error=repr(exc),traceback=traceback.format_exc(),
            performance_assessed=False,future_grant=False);code=1
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in('case_results','profile_pairs')}));raise SystemExit(code)
